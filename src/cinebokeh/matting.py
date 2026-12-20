"""Pluggable hair-safe foreground matting backend + MatAnyone-E zero-disk VRAM streamer
and Depth-Pro-2-seeded Frame-0 mask generator (captures subject + entire chair automatically).
"""

from __future__ import annotations

from importlib import resources
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np
import torch
import torch.nn.functional as F

MATANYONE_E_CKPT_URL = (
    "https://github.com/Shuyun-Wang/MatAnyone-E/releases/download/v1.0.0/matanyone_e.pth"
)


class MatteBackend(Protocol):
    def reset_cut(self) -> None: ...

    def seed_first_frame(
        self, rgb_srgb_0: torch.Tensor, mask_m0_255: torch.Tensor, n_warmup: int = 10
    ) -> torch.Tensor: ...

    def step(self, rgb_srgb_t: torch.Tensor) -> torch.Tensor: ...


def seed_m0_from_depth(
    depth_m: torch.Tensor,
    target_hw: tuple[int, int],
    *,
    z_far_m: float = 1.65,
    z_near_m: float = 0.20,
    auto_valley: bool = False,
    min_component_frac: float = 0.015,
    erode_dilate_base: int = 10,
    hair_margin_px: int = 4,
) -> torch.Tensor:
    """Convert Frame-0 metric depth (Depth Pro 2) into a clean binary {0.0, 255.0} float32 GPU mask.

    Automatically captures both the talking head AND the full gaming chair sitting in front
    of the studio wall, with zero extra segmentation models needed.
    """
    H, W = target_hw
    if tuple(depth_m.shape) != (H, W):
        depth_rs = F.interpolate(
            depth_m[None, None].float(), size=(H, W), mode="bilinear", align_corners=False
        )[0, 0]
    else:
        depth_rs = depth_m.float()

    z_np = depth_rs.detach().cpu().numpy()

    thresh = z_far_m
    if auto_valley:
        valid = z_np[(z_np > z_near_m) & (z_np < 8.0)]
        if valid.size > 1000:
            hist, edges = np.histogram(valid, bins=100, range=(0.5, 4.5))
            centers = 0.5 * (edges[:-1] + edges[1:])
            band = (centers >= 1.35) & (centers <= 2.35)
            if band.any():
                thresh = float(centers[band][np.argmin(hist[band])])

    mask = ((z_np > z_near_m) & (z_np < thresh)).astype(np.uint8) * 255

    # Retain largest component + any large foreground component (e.g. chair bolster touching border)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    min_area = int(H * W * min_component_frac)
    clean = np.zeros_like(mask)
    if num_labels > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        largest_id = 1 + int(np.argmax(areas))
        for cid in range(1, num_labels):
            if cid == largest_id or stats[cid, cv2.CC_STAT_AREA] >= min_area:
                clean[labels == cid] = 255

    # Fill interior holes (e.g., dark headrest seam)
    contours, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(clean)
    cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)

    # Resolution-scaled closing with slight net dilation for flyaway hair envelope
    scale = H / 1080.0
    r_dilate = max(3, int(round((erode_dilate_base + hair_margin_px) * scale)))
    r_erode = max(3, int(round(erode_dilate_base * scale)))
    k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r_dilate, r_dilate))
    k_ero = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r_erode, r_erode))
    m0 = cv2.dilate(filled, k_dil, iterations=1)
    m0 = cv2.erode(m0, k_ero, iterations=1)

    # CRITICAL: MatAnyone-E divides mask by 255.0 internally -> must be {0.0, 255.0}!
    return torch.from_numpy(m0).to(device=depth_m.device, dtype=torch.float32)


def _load_matanyone_e_config(
    max_internal_size: int = -1,
    mem_every: int = 5,
    max_mem_frames: int = 5,
    smp_tau: float = 0.15,
    smp_rho: float = 0.15,
):
    from omegaconf import OmegaConf

    cfg_root = resources.files("matanyone_e").joinpath("config")
    eval_cfg = OmegaConf.load(str(cfg_root.joinpath("eval_matanyone_config.yaml")))
    model_cfg = OmegaConf.load(str(cfg_root.joinpath("model/base.yaml")))
    if "defaults" in eval_cfg:
        del eval_cfg["defaults"]
    if "hydra" in eval_cfg:
        del eval_cfg["hydra"]
    eval_cfg.model = model_cfg
    OmegaConf.resolve(eval_cfg)

    eval_cfg.max_internal_size = int(max_internal_size)
    eval_cfg.mem_every = int(mem_every)
    eval_cfg.max_mem_frames = int(max_mem_frames)
    if "sparse_memory_propagation" in eval_cfg:
        eval_cfg.sparse_memory_propagation.enabled = True
        eval_cfg.sparse_memory_propagation.uncertainty_threshold = float(smp_tau)
        eval_cfg.sparse_memory_propagation.memory_keep_ratio = float(smp_rho)
    return eval_cfg


class MatAnyoneEStreamer:
    """Zero-disk, pure-VRAM streaming wrapper around MatAnyone-E.

    - Windows RTX 3080 Ti safe (eager mode, zero MSVC / zero torch.compile).
    - Fresh InferenceCore per jump cut (<0.5 ms, avoids stale clear_memory() state).
    - Input:  rgb_srgb (3, H, W) float32 in [0.0, 1.0] on CUDA
    - Output: alpha    (H, W)    float32 in [0.0, 1.0] on CUDA
    """

    def __init__(
        self,
        ckpt_path: str | Path | None = None,
        ckpt_dir: str | Path | None = None,
        device: str | torch.device = "cuda",
        max_internal_size: int = -1,
        amp_dtype: torch.dtype = torch.float16,
    ):
        try:
            from matanyone_e.inference.inference_core import InferenceCore
            from matanyone_e.model.matanyone_e import MatAnyoneE
            from matanyone_e.utils.download_util import load_file_from_url
        except ImportError as exc:
            raise ImportError(
                "MatAnyone-E is not installed. Install safely (zero MSVC) via:\n"
                "  pip install hydra-core omegaconf tqdm requests\n"
                "  pip install --no-deps git+https://github.com/Shuyun-Wang/MatAnyone-E.git"
            ) from exc

        self._InferenceCore = InferenceCore
        self.device = torch.device(device)
        self.amp_dtype = amp_dtype

        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = True

        if ckpt_dir is None:
            ckpt_dir = Path.home() / ".cache" / "cinebokeh" / "matanyone_e"
        Path(ckpt_dir).mkdir(parents=True, exist_ok=True)
        if ckpt_path is None or not Path(ckpt_path).exists():
            ckpt_path = load_file_from_url(MATANYONE_E_CKPT_URL, str(ckpt_dir))
        self.ckpt_path = str(ckpt_path)

        self.cfg = _load_matanyone_e_config(max_internal_size=max_internal_size)
        self.model = MatAnyoneE(self.cfg, single_object=True).to(self.device).eval()
        state = torch.load(self.ckpt_path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(state, strict=True)
        self.processor = None

    def reset_cut(self) -> None:
        """Full clean reset between jump cuts (<0.5 ms, reuses VRAM weights)."""
        self.processor = self._InferenceCore(self.model, cfg=self.cfg, device=self.device)

    @torch.inference_mode()
    def seed_first_frame(
        self,
        rgb_srgb_0: torch.Tensor,
        mask_m0_255: torch.Tensor,
        n_warmup: int = 10,
    ) -> torch.Tensor:
        self.reset_cut()
        img = rgb_srgb_0.to(device=self.device, dtype=torch.float32, non_blocking=True)
        m0 = mask_m0_255.to(device=self.device, dtype=torch.float32, non_blocking=True)

        with torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype):
            prob = self.processor.step(img, m0, objects=[1])
            for _ in range(n_warmup):
                prob = self.processor.step(img, first_frame_pred=True)

        alpha = self.processor.output_prob_to_mask(prob).float().clamp_(0.0, 1.0)
        return alpha.contiguous()

    @torch.inference_mode()
    def step(self, rgb_srgb_t: torch.Tensor) -> torch.Tensor:
        if self.processor is None:
            raise RuntimeError("Call seed_first_frame() before step().")
        img = rgb_srgb_t.to(device=self.device, dtype=torch.float32, non_blocking=True)
        with torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype):
            prob = self.processor.step(img)
        alpha = self.processor.output_prob_to_mask(prob).float().clamp_(0.0, 1.0)
        return alpha.contiguous()


class DepthThresholdFallbackMatte:
    """Zero-dependency depth-only matte fallback (for unit tests or when MatAnyone-E is absent)."""

    def __init__(self, z_far_m: float = 1.65, soft_band_m: float = 0.08):
        self.z_far_m = z_far_m
        self.soft_band_m = soft_band_m

    def reset_cut(self) -> None:
        pass

    def from_depth(self, depth_m: torch.Tensor, target_hw: tuple[int, int]) -> torch.Tensor:
        d = F.interpolate(
            depth_m[None, None].float(), size=target_hw, mode="bilinear", align_corners=False
        )[0, 0]
        lo = self.z_far_m - self.soft_band_m
        hi = self.z_far_m + self.soft_band_m
        alpha = ((hi - d) / max(hi - lo, 1e-4)).clamp(0.0, 1.0)
        return alpha.contiguous()

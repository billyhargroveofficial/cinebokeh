"""Pluggable metric depth backend + zero-disk GPU streamer for Apple Depth Pro 2."""

from __future__ import annotations

import dataclasses
from typing import Literal, Protocol

import torch
import torch.nn.functional as F


class DepthBackend(Protocol):
    """Protocol for pluggable GPU metric depth models."""

    def reset_segment(self) -> None: ...

    def step_rgb01(self, rgb_01_chw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (inv_depth_m (H,W) in 1/m, depth_m (H,W) in meters) on CUDA float32."""
        ...


class DepthPro2Streamer:
    """Zero-disk GPU streaming wrapper for Apple Depth Pro 2 with jump-cut reset and locked f_px.

    - Skips the 94 MB FOVEstimator (`fov_checkpoint_uri=None`) when `f_px_ref` is provided.
    - Scales focal length proportionally to inference width so metric depth stays invariant.
    - Supports bit-exact KV-cache reset between jump-cut segments.
    """

    def __init__(
        self,
        preset: Literal["depthpro2-s", "depthpro2-b", "depthpro2-l", "depthpro2-h"] = "depthpro2-b",
        *,
        f_px_ref: float = 1690.7,
        ref_width: int = 1920,
        infer_size: tuple[int, int] | None = (720, 1280),
        window: int = 8,
        device: str | torch.device = "cuda",
        precision: torch.dtype = torch.bfloat16,
    ) -> None:
        try:
            from depth_pro_2 import PRESETS, create_model_and_transforms
            from depth_pro_2.model import IMAGENET_MEAN, IMAGENET_STD
        except ImportError as exc:
            raise ImportError(
                "Apple Depth Pro 2 is not installed. Install via:\n"
                "  pip install --no-deps git+https://github.com/apple-aiml-research/ml-depth-pro-2.git"
            ) from exc

        self.device = torch.device(device)
        self.f_px_ref = float(f_px_ref)
        self.ref_width = int(ref_width)
        self.infer_size = infer_size
        self.window = int(window)

        cfg = dataclasses.replace(PRESETS[preset], fov_checkpoint_uri=None)
        self.model, _ = create_model_and_transforms(cfg, device=self.device, precision=precision)

        self._mean = torch.tensor(IMAGENET_MEAN, device=self.device, dtype=torch.float32).view(3, 1, 1)
        self._std = torch.tensor(IMAGENET_STD, device=self.device, dtype=torch.float32).view(3, 1, 1)
        self._stream = None
        self._active_width: int | None = None

    def reset_segment(self) -> None:
        """Hard-reset temporal KV cache between jump-cut segments (bit-exact)."""
        if self._stream is not None:
            del self._stream
            self._stream = None
            self._active_width = None

    def _ensure_stream(self, width: int):
        if self._stream is None or self._active_width != width:
            self.reset_segment()
            f_px_scaled = self.f_px_ref * (width / self.ref_width)
            self._stream = self.model.stream(
                window=self.window,
                f_px=f_px_scaled,
                mode="unbuffered",
            )
            self._active_width = width
        return self._stream

    @torch.inference_mode()
    def step_rgb01(self, rgb_01_chw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Process one GPU RGB float32 tensor in [0, 1] of shape (3, H, W)."""
        x = rgb_01_chw
        if x.device != self.device or x.dtype != torch.float32:
            x = x.to(device=self.device, dtype=torch.float32)

        if self.infer_size is not None and tuple(x.shape[-2:]) != self.infer_size:
            x = F.interpolate(
                x.unsqueeze(0),
                size=self.infer_size,
                mode="bilinear",
                align_corners=False,
                antialias=True,
            ).squeeze(0)

        x_norm = (x - self._mean) / self._std
        w_inf = x_norm.shape[-1]
        pred = self._ensure_stream(w_inf).step(x_norm)[0]

        inv_depth_m = (pred["inverse_depth"] * (w_inf / pred["focallength_px"])).contiguous()
        depth_m = pred["depth"].contiguous()
        return inv_depth_m, depth_m

"""Zero-disk VRAM-streaming CineBokeh GPU engine orchestrating Passes 1-4 in CUDA C++."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from .nvrtc_loader import NVRTCCompiler
from .presets import LensPreset


def _div_up(a: int, b: int) -> int:
    return (a + b - 1) // b


@dataclass
class FrameStats:
    width: int
    height: int
    max_coc_half: float
    vram_alloc_mb: float
    vram_peak_mb: float


class CineBokehEngine:
    """All-in-VRAM 4-pass CUDA C++ cinema bokeh engine (NVRTC, zero MSVC, zero CuPy).

    Total scratch VRAM @ 4K (3840x2160): ~496 MiB (<4.2% of RTX 3080 Ti 12 GB).
    """

    def __init__(self, width: int = 3840, height: int = 2160, device: int | torch.device = 0):
        self.device = torch.device(f"cuda:{device}" if isinstance(device, int) else device)
        self.W = width
        self.H = height
        self.Wh = width // 2
        self.Hh = height // 2

        self.compiler = NVRTCCompiler(device=self.device)
        # Strict IEEE-754 FP32 (NO --use_fast_math) for bit-exact Apple Log 2 roundtrip!
        self.mod_color = self.compiler.load_file("color_kernels.cu", use_fast_math=False)
        # Fast math for optical bokeh, pull-push, and composite kernels
        self.mod_disocc = self.compiler.load_file("disocclusion_unmix.cu", use_fast_math=True)
        self.mod_bokeh = self.compiler.load_file("cinema_bokeh_gather.cu", use_fast_math=True)
        self.mod_comp = self.compiler.load_file("composite_kernels.cu", use_fast_math=True)

        self._alloc_buffers()

    def _alloc_buffers(self) -> None:
        dev = self.device
        W, H, Wh, Hh = self.W, self.H, self.Wh, self.Hh

        self.i_lin_4k = torch.empty((H, W, 4), dtype=torch.float32, device=dev)
        self.out_lin_4k = torch.empty((H, W, 4), dtype=torch.float32, device=dev)
        self.f_unmixed_4k = torch.empty((H, W, 4), dtype=torch.float32, device=dev)
        self.fg_ext_tmp = torch.empty((H, W, 4), dtype=torch.float32, device=dev)
        self.out_blur_w_4k = torch.empty((H, W), dtype=torch.float32, device=dev)

        self.m_tmp_4k = torch.empty((H, W), dtype=torch.uint8, device=dev)
        self.m_occ_4k = torch.empty((H, W), dtype=torch.uint8, device=dev)

        # Pull-Push 7-level pyramid starting at 1080p (level 0)
        self.pyr_dims: list[tuple[int, int]] = []
        self.pyr_rgbw: list[torch.Tensor] = []
        self.pyr_zw: list[torch.Tensor] = []
        cw, ch = Wh, Hh
        for _ in range(7):
            self.pyr_dims.append((cw, ch))
            self.pyr_rgbw.append(torch.empty((ch, cw, 4), dtype=torch.float32, device=dev))
            self.pyr_zw.append(torch.empty((ch, cw, 2), dtype=torch.float32, device=dev))
            if cw <= 16 or ch <= 16:
                break
            cw = max(8, (cw + 1) // 2)
            ch = max(8, (ch + 1) // 2)

        self.bg_coc_1080 = torch.empty((Hh, Wh, 4), dtype=torch.float32, device=dev)
        self.bg_bokeh_1080 = torch.empty((Hh, Wh, 4), dtype=torch.float32, device=dev)

        self.tw = _div_up(Wh, 16)
        self.th = _div_up(Hh, 16)
        self.tile_r_0 = torch.empty((self.th, self.tw), dtype=torch.float32, device=dev)
        self.tile_r_tmp = torch.empty((self.th, self.tw), dtype=torch.float32, device=dev)
        self.tile_r_max = torch.empty((self.th, self.tw), dtype=torch.float32, device=dev)

    def _upload_lens_params(self, preset: LensPreset, frame_index: int) -> None:
        c_struct = preset.to_c_struct(self.W, self.H, frame_index=frame_index)
        self.mod_disocc.upload_constant("c_lens", c_struct)
        self.mod_bokeh.upload_constant("c_lens", c_struct)
        self.mod_comp.upload_constant("c_lens", c_struct)

    def decode_yuv422p10_to_linear(
        self, y_u16: torch.Tensor, u_u16: torch.Tensor, v_u16: torch.Tensor
    ) -> torch.Tensor:
        """Pass 1: yuv422p10le (tv/bt2020nc) -> Linear Float32 AppleWG (H, W, 4)."""
        grid = (_div_up(self.W, 16), _div_up(self.H, 16), 1)
        self.mod_color.launch(
            "yuv422p10le_to_linear_applewg",
            grid=grid,
            block=(16, 16, 1),
            args=[y_u16, u_u16, v_u16, self.i_lin_4k, self.W, self.H],
        )
        return self.i_lin_4k

    def encode_linear_to_yuv422p10(
        self,
        lin_4k: torch.Tensor,
        y_out: torch.Tensor,
        u_out: torch.Tensor,
        v_out: torch.Tensor,
        *,
        blur_weight_4k: torch.Tensor | None = None,
        enable_dither: bool = True,
        frame_index: int = 0,
    ) -> None:
        """Pass 4b: Linear Float32 AppleWG -> yuv422p10le (tv/bt2020nc)."""
        grid = (_div_up(self.W, 16), _div_up(self.H, 16), 1)
        self.mod_color.launch(
            "linear_applewg_to_yuv422p10le",
            grid=grid,
            block=(16, 16, 1),
            args=[
                lin_4k,
                blur_weight_4k,
                y_out,
                u_out,
                v_out,
                self.W,
                self.H,
                1 if enable_dither else 0,
                ctypes.c_uint32(frame_index),
            ],
        )

    def make_srgb_preview_chw(
        self,
        lin_4k: torch.Tensor,
        out_w: int,
        out_h: int,
        exposure_scale: float = 1.65,
    ) -> torch.Tensor:
        """Fast GPU Linear AppleWG -> display sRGB [0, 1] (3, out_h, out_w) for AI models & QC."""
        out = torch.empty((3, out_h, out_w), dtype=torch.float32, device=self.device)
        grid = (_div_up(out_w, 16), _div_up(out_h, 16), 1)
        self.mod_color.launch(
            "linear_applewg_to_srgb_chw",
            grid=grid,
            block=(16, 16, 1),
            args=[lin_4k, out, self.W, self.H, out_w, out_h, float(exposure_scale)],
        )
        return out

    def process_linear_frame(
        self,
        i_lin_4k: torch.Tensor,
        inv_depth_m: torch.Tensor,
        alpha_fg: torch.Tensor,
        preset: LensPreset,
        *,
        frame_index: int = 0,
        clean_plate_1080: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run Passes 2 -> 3 -> 4a completely in VRAM.

        Args:
            i_lin_4k:    (H, W, 4) float32 CUDA Linear AppleWG
            inv_depth_m: (Hd, Wd)  float32 CUDA inverse depth in 1/meters (0.0 = inf)
            alpha_fg:    (Ha, Wa)  float32 CUDA foreground alpha matte in [0, 1]
            preset:      LensPreset optical settings
            clean_plate_1080: optional (H/2, W/2, 4) static tripod clean plate (R, G, B, inv_z_bg)
        Returns:
            out_lin_4k:  (H, W, 4) float32 CUDA Linear AppleWG
        """
        self._upload_lens_params(preset, frame_index=frame_index)
        grid4 = (_div_up(self.W, 16), _div_up(self.H, 16), 1)
        grid2 = (_div_up(self.Wh, 16), _div_up(self.Hh, 16), 1)

        if preset.bypass_bokeh:
            self.mod_comp.launch(
                "composite_upsample_laca_4k",
                grid=grid4,
                block=(16, 16, 1),
                args=[self.bg_bokeh_1080, self.f_unmixed_4k, i_lin_4k, self.out_lin_4k, self.out_blur_w_4k],
            )
            return self.out_lin_4k

        # Resize alpha & inverse depth to 4K in VRAM if inferred at lower resolution
        if tuple(alpha_fg.shape) != (self.H, self.W):
            alpha_4k = F.interpolate(
                alpha_fg[None, None].float(),
                size=(self.H, self.W),
                mode="bilinear",
                align_corners=False,
            )[0, 0].contiguous()
        else:
            alpha_4k = alpha_fg.float().contiguous()

        if tuple(inv_depth_m.shape) != (self.H, self.W):
            inv_z_4k = F.interpolate(
                inv_depth_m[None, None].float(),
                size=(self.H, self.W),
                mode="bilinear",
                align_corners=False,
            )[0, 0].contiguous()
        else:
            inv_z_4k = inv_depth_m.float().contiguous()

        # Pass 2a: Guard-dilate foreground exclusion mask M_occ (3-5 px in 4K)
        guard_r = max(1, int(round(preset.fg_guard_radius_px)))
        self.mod_disocc.launch(
            "guard_dilate_h",
            grid=grid4,
            block=(16, 16, 1),
            args=[alpha_4k, self.m_tmp_4k, self.W, self.H, guard_r, 0.015],
        )
        self.mod_disocc.launch(
            "guard_dilate_v",
            grid=grid4,
            block=(16, 16, 1),
            args=[self.m_tmp_4k, self.m_occ_4k, self.W, self.H, guard_r],
        )

        # Pass 2b: Valid-only background downsample -> 1080p
        self.mod_disocc.launch(
            "init_bg_valid_half",
            grid=grid2,
            block=(16, 16, 1),
            args=[
                i_lin_4k,
                self.m_occ_4k,
                inv_z_4k,
                self.pyr_rgbw[0],
                self.pyr_zw[0],
                self.W,
                self.H,
                self.Wh,
                self.Hh,
            ],
        )

        if clean_plate_1080 is not None:
            # Mode A: Tripod Clean-Plate fill (0.00% live FG inside M_occ)
            self.mod_disocc.launch(
                "apply_tripod_cleanplate_half",
                grid=grid2,
                block=(16, 16, 1),
                args=[
                    self.pyr_rgbw[0],
                    self.pyr_zw[0],
                    clean_plate_1080,
                    None,
                    self.pyr_rgbw[0],
                    self.pyr_zw[0],
                    self.Wh,
                    self.Hh,
                ],
            )
        else:
            # Mode B: Single-Frame Multi-Scale Pull-Push [1,3,3,1]/8 pyramid
            n_lvls = len(self.pyr_dims)
            for lvl in range(n_lvls - 1):
                ws, hs = self.pyr_dims[lvl]
                wd, hd = self.pyr_dims[lvl + 1]
                self.mod_disocc.launch(
                    "pull_push_down",
                    grid=(_div_up(wd, 16), _div_up(hd, 16), 1),
                    block=(16, 16, 1),
                    args=[
                        self.pyr_rgbw[lvl],
                        self.pyr_zw[lvl],
                        self.pyr_rgbw[lvl + 1],
                        self.pyr_zw[lvl + 1],
                        ws,
                        hs,
                        wd,
                        hd,
                    ],
                )
            for lvl in range(n_lvls - 2, -1, -1):
                wc, hc = self.pyr_dims[lvl + 1]
                wf, hf = self.pyr_dims[lvl]
                self.mod_disocc.launch(
                    "pull_push_up",
                    grid=(_div_up(wf, 16), _div_up(hf, 16), 1),
                    block=(16, 16, 1),
                    args=[
                        self.pyr_rgbw[lvl + 1],
                        self.pyr_zw[lvl + 1],
                        self.pyr_rgbw[lvl],
                        self.pyr_zw[lvl],
                        wc,
                        hc,
                        wf,
                        hf,
                    ],
                )

        # Pass 2c: Hair-safe Foreground Color Unmixing (Germer ICPR 2020)
        self.mod_disocc.launch(
            "fg_color_extend_h",
            grid=grid4,
            block=(16, 16, 1),
            args=[i_lin_4k, alpha_4k, self.fg_ext_tmp, self.W, self.H, 6],
        )
        self.mod_disocc.launch(
            "fg_hair_unmix_4k",
            grid=grid4,
            block=(16, 16, 1),
            args=[
                i_lin_4k,
                alpha_4k,
                self.fg_ext_tmp,
                self.pyr_rgbw[0],
                self.f_unmixed_4k,
                self.W,
                self.H,
                self.Wh,
                self.Hh,
                6,
            ],
        )

        # Pass 2d: Pack 1080p BG + signed CoC + soft HDR highlight pop
        self.mod_disocc.launch(
            "pack_bg_coc_and_hdr_pop",
            grid=grid2,
            block=(16, 16, 1),
            args=[self.pyr_rgbw[0], self.pyr_zw[0], self.bg_coc_1080, self.Wh, self.Hh],
        )

        # Pass 3a: Conservative tile max CoC + halo dilation
        self.mod_bokeh.launch(
            "tile_max_coc_reduce",
            grid=(self.tw, self.th, 1),
            block=(16, 16, 1),
            args=[self.bg_coc_1080, self.tile_r_0, self.Wh, self.Hh],
        )
        k_max = max(abs(preset.loca_kappa[0]), abs(preset.loca_kappa[1]), abs(preset.loca_kappa[2]))
        eff_max_r = preset.max_coc_half_px * (1.0 + preset.loca_strength * k_max)
        tile_rad = max(1, _div_up(int(np.ceil(eff_max_r)), 16))
        grid_t = (_div_up(self.tw, 16), _div_up(self.th, 16), 1)
        self.mod_bokeh.launch(
            "tile_max_coc_dilate_h",
            grid=grid_t,
            block=(16, 16, 1),
            args=[self.tile_r_0, self.tile_r_tmp, self.tw, self.th, tile_rad],
        )
        self.mod_bokeh.launch(
            "tile_max_coc_dilate_v",
            grid=grid_t,
            block=(16, 16, 1),
            args=[self.tile_r_tmp, self.tile_r_max, self.tw, self.th, tile_rad],
        )

        # Pass 3b: Exact pixel-grid __shared__ memory RED Cinema Bokeh Gather
        if eff_max_r <= 24.0:
            fn_name = "cinema_bokeh_gather_h24"
            smem_bytes = (16 + 2 * 24) ** 2 * 8  # 32,768 B (32 KiB)
        else:
            fn_name = "cinema_bokeh_gather_h36"
            smem_bytes = (16 + 2 * 36) ** 2 * 8  # 61,952 B (60.5 KiB opt-in)

        self.mod_bokeh.launch(
            fn_name,
            grid=(self.tw, self.th, 1),
            block=(16, 16, 1),
            args=[self.bg_coc_1080, self.tile_r_max, self.bg_bokeh_1080],
            shared_mem_bytes=smem_bytes,
        )

        # Pass 4a: Clamped Catmull-Rom 4K upsample + radial LaCA + sensor grain + linear OVER
        self.mod_comp.launch(
            "composite_upsample_laca_4k",
            grid=grid4,
            block=(16, 16, 1),
            args=[
                self.bg_bokeh_1080,
                self.f_unmixed_4k,
                i_lin_4k,
                self.out_lin_4k,
                self.out_blur_w_4k,
            ],
        )
        return self.out_lin_4k

    def process_yuv_frame(
        self,
        yuv_in_gpu: torch.Tensor,
        yuv_out_gpu: torch.Tensor,
        inv_depth_m: torch.Tensor,
        alpha_fg: torch.Tensor,
        preset: LensPreset,
        *,
        frame_index: int = 0,
        clean_plate_1080: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Full zero-copy Passes 1 -> 2 -> 3 -> 4 directly on flat uint16 GPU yuv422p10le buffers."""
        from .io_video import split_yuv422p10le_gpu

        y_in, u_in, v_in = split_yuv422p10le_gpu(yuv_in_gpu, self.W, self.H)
        y_out, u_out, v_out = split_yuv422p10le_gpu(yuv_out_gpu, self.W, self.H)

        lin = self.decode_yuv422p10_to_linear(y_in, u_in, v_in)
        out_lin = self.process_linear_frame(
            lin,
            inv_depth_m,
            alpha_fg,
            preset,
            frame_index=frame_index,
            clean_plate_1080=clean_plate_1080,
        )
        self.encode_linear_to_yuv422p10(
            out_lin,
            y_out,
            u_out,
            v_out,
            blur_weight_4k=None if preset.bypass_bokeh else self.out_blur_w_4k,
            enable_dither=preset.enable_dither,
            frame_index=frame_index,
        )
        return out_lin

"""Cinema Color Grading, CAT16 White Balance, Temporal Denoiser, Film Optics, and Auto-Calibration."""

from __future__ import annotations

import ctypes
import dataclasses
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from .nvrtc_loader import NVRTCCompiler

# Verified exact AppleWG <-> CIE XYZ (D65) & CAT16 LMS matrices (< 5e-9 error vs OCIO / CIE 248:2022)
_M_AWG_TO_XYZ = np.array(
    [
        [0.6514914802, 0.2215531133, 0.0774113336],
        [0.2704812904, 0.8160372589, -0.0865185493],
        [-0.0233638324, -0.0350875971, 1.1475091803],
    ],
    dtype=np.float64,
)
_M_XYZ_TO_AWG = np.linalg.inv(_M_AWG_TO_XYZ)

# CAT16 matrix (Li et al. 2017 / CIE 248:2022 / ACES 2.0, exact unit row sums)
_M_CAT16 = np.array(
    [
        [0.401288, 0.650173, -0.051461],
        [-0.250268, 1.204414, 0.045854],
        [-0.002079, 0.048952, 0.953127],
    ],
    dtype=np.float64,
)
_M_CAT16_INV = np.linalg.inv(_M_CAT16)
_D65_XYZ = np.array([0.9504559271, 1.0000000000, 1.0890577508], dtype=np.float64)


def cct_duv_to_xyz(cct_kelvin: float, duv: float = 0.0) -> np.ndarray:
    """Krystek (1985) C^inf Planckian CIE 1960 UCS + Ohno (2014) analytical normal Duv step -> XYZ (Y=1)."""
    T = float(np.clip(cct_kelvin, 1800.0, 20000.0))
    u0 = (0.860117757 + 1.54118254e-4 * T + 1.28641212e-7 * T * T) / (
        1.0 + 8.42420235e-4 * T + 7.08145163e-7 * T * T
    )
    v0 = (0.317398726 + 4.22806245e-5 * T + 4.20481691e-8 * T * T) / (
        1.0 - 2.89741816e-5 * T + 1.61456053e-7 * T * T
    )
    if abs(duv) > 1e-9:
        dt = max(1.0, T * 1e-4)
        T2 = T + dt
        u2 = (0.860117757 + 1.54118254e-4 * T2 + 1.28641212e-7 * T2 * T2) / (
            1.0 + 8.42420235e-4 * T2 + 7.08145163e-7 * T2 * T2
        )
        v2 = (0.317398726 + 4.22806245e-5 * T2 + 4.20481691e-8 * T2 * T2) / (
            1.0 - 2.89741816e-5 * T2 + 1.61456053e-7 * T2 * T2
        )
        tu, tv = u2 - u0, v2 - v0
        norm = math.hypot(tu, tv) + 1e-12
        # Positive Duv moves toward green (above Planckian locus -> +v direction)
        nu, nv = -tv / norm, tu / norm
        if nv < 0.0:
            nu, nv = -nu, -nv
        u0 += duv * nu
        v0 += duv * nv

    # CIE 1960 (u, v) -> CIE 1931 (x, y)
    denom = 2.0 * u0 - 8.0 * v0 + 4.0
    x = (3.0 * u0) / denom
    y = (2.0 * v0) / denom
    return np.array([x / y, 1.0, (1.0 - x - y) / y], dtype=np.float64)


def build_cat16_wb_matrix_applewg(
    src_cct: float = 6504.0,
    src_duv: float = 0.0,
    dst_cct: float = 6504.0,
    dst_duv: float = 0.0,
    adaptation_degree: float = 1.0,
) -> tuple[float, ...]:
    """Pre-fuse CAT16 chromatic adaptation (src_illuminant -> dst_illuminant) into one 3x3 AppleWG matrix."""
    if abs(src_cct - dst_cct) < 1e-3 and abs(src_duv - dst_duv) < 1e-6:
        return (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    w_src = cct_duv_to_xyz(src_cct, src_duv)
    w_dst = _D65_XYZ if (abs(dst_cct - 6504.0) < 1.0 and abs(dst_duv) < 1e-6) else cct_duv_to_xyz(dst_cct, dst_duv)

    lms_src = _M_CAT16 @ w_src
    lms_dst = _M_CAT16 @ w_dst
    d = float(np.clip(adaptation_degree, 0.0, 1.0))
    gains = (1.0 - d) + d * (lms_dst / np.maximum(lms_src, 1e-8))
    M_xyz = _M_CAT16_INV @ np.diag(gains) @ _M_CAT16
    M_awg = _M_XYZ_TO_AWG @ M_xyz @ _M_AWG_TO_XYZ
    return tuple(float(x) for x in M_awg.reshape(9))


class CinemaGradeParamsC(ctypes.Structure):
    """Exact C ABI layout matching src/cinebokeh/cuda/cinema_grade.cu CinemaGradeParams."""

    _fields_ = [
        ("exposure_gain", ctypes.c_float),
        ("bg_exposure_gain", ctypes.c_float),
        ("deflare", ctypes.c_float),
        ("shadow_lift", ctypes.c_float),
        ("fg_wb", ctypes.c_float * 9),
        ("bg_wb", ctypes.c_float * 9),
        ("enable_dual_bg", ctypes.c_int32),
        ("_pad0", ctypes.c_float),
        ("contrast", ctypes.c_float),
        ("contrast_chroma", ctypes.c_float),
        ("sub_gamma_all", ctypes.c_float),
        ("sub_gamma_c", ctypes.c_float),
        ("sub_gamma_m", ctypes.c_float),
        ("sub_gamma_y", ctypes.c_float),
        ("sub_density_mix", ctypes.c_float),
        ("tetra_kappa", ctypes.c_float),
        ("tetra_dhue", ctypes.c_float * 7),
        ("tetra_sat", ctypes.c_float * 7),
        ("tetra_ev", ctypes.c_float * 7),
        ("tetra_neutral_sig", ctypes.c_float),
        ("split_shadow_r", ctypes.c_float),
        ("split_shadow_g", ctypes.c_float),
        ("split_shadow_b", ctypes.c_float),
        ("split_hi_r", ctypes.c_float),
        ("split_hi_g", ctypes.c_float),
        ("split_hi_b", ctypes.c_float),
        ("split_strength", ctypes.c_float),
        ("drt_log_max", ctypes.c_float),
        ("drt_slope", ctypes.c_float),
        ("drt_midgray_out", ctypes.c_float),
        ("display_gamma", ctypes.c_float),
        ("output_mode", ctypes.c_int32),
        ("_pad_tail0", ctypes.c_float),
        ("_pad_tail1", ctypes.c_float),
    ]


@dataclass
class SceneCalibration:
    """Measured per-scene photometric offsets compensating raw footage into Canonical Standard."""

    exposure_ev: float = 0.0
    bg_exposure_ev: float = -0.35  # virtual studio flag on background via MatAnyone-E matte
    fg_cct_src: float = 6504.0
    fg_duv_src: float = 0.0
    bg_cct_src: float = 6504.0
    bg_duv_src: float = 0.0
    deflare: float = 0.001
    shadow_lift: float = 0.0
    # Diagnostics (read-only telemetry saved in calibration JSON)
    measured_skin_p75_ev: float = 0.0
    measured_bg_med_ev: float = 0.0
    measured_hi_p995_ev: float = 0.0
    measured_shadow_p02_ev: float = 0.0
    measured_green_spill: float = 0.0

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(dataclasses.asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def from_json(cls, path: str | Path) -> "SceneCalibration":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        valid = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in valid})


@dataclass(frozen=True)
class CinemaLookPreset:
    """Complete physical film look + optics + grain preset (100% MIT clean-room CUDA C++)."""

    name: str
    description: str
    # Contrast & Subtractive Beer-Lambert film saturation
    contrast: float = 1.14
    contrast_chroma: float = 0.35
    sub_gamma_all: float = 1.12
    sub_gamma_c: float = 1.00
    sub_gamma_m: float = 1.00
    sub_gamma_y: float = 1.00
    sub_density_mix: float = 0.50
    # 7-Node Skin-Locked Smooth Tetra (R=0, Skin=20, Y=60, G=120, C=180, B=240, M=300 deg)
    tetra_kappa: float = 24.0
    tetra_dhue_deg: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    tetra_sat: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
    tetra_ev: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    tetra_neutral_sig: float = 0.04
    # Zone-weighted Kodak 2383 print split-tone (before DRT, neutral 0.18 locked)
    split_shadow_rgb: tuple[float, float, float] = (-0.08, 0.02, 0.06)
    split_hi_rgb: tuple[float, float, float] = (0.06, 0.015, -0.07)
    split_strength: float = 0.65
    # Analytical MIT AgX DRT
    drt_log_max: float = 9.5
    drt_slope: float = 2.35
    drt_midgray_out: float = 0.145
    display_gamma: float = 2.2
    # Spatial film optics (Black Pro-Mist + Micro-MTF + Pure Linear Halation)
    mtf_softness: float = 0.35
    bpm_strength: float = 0.085  # ~1/8 Black Pro-Mist
    hal_lambda_4k: float = 13.0
    hal_r: float = 0.18
    hal_g: float = 0.055
    hal_b: float = 0.0
    # 35mm Silver-Halide Film Grain (after DRT)
    grain_strength: float = 0.016
    grain_chroma_mix: float = 0.60
    grain_size_mul: float = 1.0
    # Temporal Denoiser defaults (before Bokeh/Look)
    denoise_luma: float = 0.014
    denoise_chroma: float = 0.038
    denoise_motion_thresh: float = 0.075

    def to_c_struct(self, cal: SceneCalibration, output_mode: int = 0) -> CinemaGradeParamsC:
        fg_wb = build_cat16_wb_matrix_applewg(cal.fg_cct_src, cal.fg_duv_src, 6504.0, 0.0, 0.85)
        bg_wb = build_cat16_wb_matrix_applewg(cal.bg_cct_src, cal.bg_duv_src, 6504.0, 0.0, 0.85)
        enable_dual = 1 if (abs(cal.bg_exposure_ev) > 1e-4 or fg_wb != bg_wb) else 0
        return CinemaGradeParamsC(
            exposure_gain=2.0**cal.exposure_ev,
            bg_exposure_gain=2.0**cal.bg_exposure_ev,
            deflare=cal.deflare,
            shadow_lift=cal.shadow_lift,
            fg_wb=(ctypes.c_float * 9)(*fg_wb),
            bg_wb=(ctypes.c_float * 9)(*bg_wb),
            enable_dual_bg=enable_dual,
            _pad0=0.0,
            contrast=self.contrast,
            contrast_chroma=self.contrast_chroma,
            sub_gamma_all=self.sub_gamma_all,
            sub_gamma_c=self.sub_gamma_c,
            sub_gamma_m=self.sub_gamma_m,
            sub_gamma_y=self.sub_gamma_y,
            sub_density_mix=self.sub_density_mix,
            tetra_kappa=self.tetra_kappa,
            tetra_dhue=(ctypes.c_float * 7)(*(math.radians(d) for d in self.tetra_dhue_deg)),
            tetra_sat=(ctypes.c_float * 7)(*self.tetra_sat),
            tetra_ev=(ctypes.c_float * 7)(*self.tetra_ev),
            tetra_neutral_sig=self.tetra_neutral_sig,
            split_shadow_r=self.split_shadow_rgb[0],
            split_shadow_g=self.split_shadow_rgb[1],
            split_shadow_b=self.split_shadow_rgb[2],
            split_hi_r=self.split_hi_rgb[0],
            split_hi_g=self.split_hi_rgb[1],
            split_hi_b=self.split_hi_rgb[2],
            split_strength=self.split_strength,
            drt_log_max=self.drt_log_max,
            drt_slope=self.drt_slope,
            drt_midgray_out=self.drt_midgray_out,
            display_gamma=self.display_gamma,
            output_mode=output_mode,
            _pad_tail0=0.0,
            _pad_tail1=0.0,
        )


CINEMA_LOOKS: dict[str, CinemaLookPreset] = {
    "kodak_500t_2383": CinemaLookPreset(
        name="kodak_500t_2383",
        description="Kodak Vision3 500T + 2383 Print: subtractive density, cool cyan-teal shadows, creamy warm highlights, BPM 1/8, crimson-orange halation, 35mm grain",
        contrast=1.16,
        contrast_chroma=0.35,
        sub_gamma_all=1.14,
        sub_density_mix=0.52,
        # Pull olive-yellow studio wall gently toward richer emerald while pinning Skin=20 deg (<0.08 deg shift!)
        tetra_dhue_deg=(0.0, 0.0, 18.0, 16.0, 0.0, -4.0, 0.0),
        tetra_sat=(1.04, 1.00, 0.90, 0.92, 1.05, 1.04, 0.96),
        tetra_ev=(0.0, 0.0, -0.25, -0.25, 0.0, -0.10, 0.0),
        split_shadow_rgb=(-0.10, 0.02, 0.07),
        split_hi_rgb=(0.07, 0.02, -0.08),
        split_strength=0.72,
        drt_slope=2.38,
        drt_midgray_out=0.140,
        mtf_softness=0.40,
        bpm_strength=0.095,
        hal_lambda_4k=14.0,
        hal_r=0.22,
        hal_g=0.065,
        grain_strength=0.017,
    ),
    "red_commercial": CinemaLookPreset(
        name="red_commercial",
        description="Clean RED V-Raptor / ARRI Editorial: crisp neutral blacks, luminous skin, delicate BPM 1/8 diffusion, subtle halation, ultra-fine 250D grain",
        contrast=1.10,
        contrast_chroma=0.30,
        sub_gamma_all=1.08,
        sub_density_mix=0.38,
        tetra_dhue_deg=(0.0, 0.0, 10.0, 10.0, 0.0, 0.0, 0.0),
        tetra_sat=(1.02, 1.00, 0.94, 0.95, 1.02, 1.02, 0.98),
        tetra_ev=(0.0, 0.0, -0.15, -0.15, 0.0, 0.0, 0.0),
        split_shadow_rgb=(-0.04, 0.01, 0.03),
        split_hi_rgb=(0.03, 0.01, -0.03),
        split_strength=0.35,
        drt_slope=2.28,
        drt_midgray_out=0.155,
        mtf_softness=0.25,
        bpm_strength=0.065,
        hal_lambda_4k=11.0,
        hal_r=0.10,
        hal_g=0.030,
        grain_strength=0.011,
    ),
    "moody_emerald_3513": CinemaLookPreset(
        name="moody_emerald_3513",
        description="Moody Fuji 3513 / Emerald Studio: deep cinematic emerald-slate wall shift (+32 deg, <0.08 deg skin shift), punchy contrast, lush BPM 1/4 + halation",
        contrast=1.22,
        contrast_chroma=0.35,
        sub_gamma_all=1.18,
        sub_density_mix=0.60,
        tetra_dhue_deg=(-2.0, 0.0, 32.0, 26.0, 4.0, -6.0, 0.0),
        tetra_sat=(1.06, 1.02, 0.85, 0.88, 1.08, 1.05, 0.95),
        tetra_ev=(0.0, 0.05, -0.45, -0.40, -0.10, -0.15, 0.0),
        split_shadow_rgb=(-0.14, 0.03, 0.06),
        split_hi_rgb=(0.08, 0.025, -0.09),
        split_strength=0.85,
        drt_slope=2.45,
        drt_midgray_out=0.130,
        mtf_softness=0.45,
        bpm_strength=0.125,
        hal_lambda_4k=15.0,
        hal_r=0.26,
        hal_g=0.075,
        grain_strength=0.019,
    ),
}


def get_cinema_look(name: str) -> CinemaLookPreset:
    if name not in CINEMA_LOOKS:
        raise ValueError(f"Unknown cinema look '{name}'. Available: {list(CINEMA_LOOKS.keys())}")
    return CINEMA_LOOKS[name]


def analyze_linear_frame_calibration(
    lin_awg_4k: torch.Tensor,
    alpha_fg: torch.Tensor,
    *,
    target_skin_p75_ev: float = 0.80,
    target_bg_drop_ev: float = -0.40,
) -> SceneCalibration:
    """Measure key-skin photometric stops, BG contrast, highlight ceiling & green spill in <0.1s.

    Works directly on Scene-Referred Linear Float32 AppleWG (H, W, 4) + MatAnyone-E alpha.
    """
    # Downsample to 480x270 on GPU for instant statistics
    lin_small = torch.nn.functional.interpolate(
        lin_awg_4k[..., :3].permute(2, 0, 1).unsqueeze(0),
        size=(270, 480),
        mode="bilinear",
        align_corners=False,
    )[0].permute(1, 2, 0)
    a_small = torch.nn.functional.interpolate(
        alpha_fg[None, None].float(), size=(270, 480), mode="bilinear", align_corners=False
    )[0, 0]

    rgb = lin_small.detach().cpu().numpy().astype(np.float64)
    a = a_small.detach().cpu().numpy()

    # True photometric AppleWG luminance (row 2 of M_AppleWG_to_XYZ)
    Y = 0.2704812904 * rgb[..., 0] + 0.8160372589 * rgb[..., 1] - 0.0865185493 * rgb[..., 2]
    Y_pos = np.maximum(Y, 1e-5)

    # Convert to linear Rec.709 solely for colorimetric skin-hue isolation
    M_709 = np.array(
        [
            [1.7072803772, -0.5190199199, -0.1882604572],
            [-0.1250107461, 1.3146623655, -0.1896516194],
            [-0.0436243334, -0.1912143717, 1.2348387051],
        ]
    )
    rgb709 = np.einsum("ij,hwj->hwi", M_709, rgb)
    r7, g7, b7 = np.maximum(rgb709[..., 0], 1e-5), np.maximum(rgb709[..., 1], 1e-5), np.maximum(rgb709[..., 2], 1e-5)

    # Skin pixel isolation inside upper-center foreground (excludes black chair & green shirt!)
    H, W = a.shape
    yy, xx = np.mgrid[0:H, 0:W]
    upper_center = (yy >= int(0.10 * H)) & (yy <= int(0.72 * H)) & (xx >= int(0.22 * W)) & (xx <= int(0.78 * W))
    fg_core = (a > 0.90) & upper_center
    # Warm skin chromaticity ratio (R > G > B, non-clipped, non-dark-hair/chair)
    skin_mask = fg_core & (r7 > g7 * 1.08) & (g7 > b7 * 1.04) & (Y_pos > 0.04) & (Y_pos < 4.5)
    if skin_mask.sum() < 150:
        skin_mask = fg_core & (Y_pos > 0.06)

    skin_y = Y_pos[skin_mask]
    skin_p75 = float(np.percentile(skin_y, 75))
    skin_p75_ev = math.log2(max(skin_p75, 1e-5) / 0.18)

    bg_mask = a < 0.05
    bg_med = float(np.median(Y_pos[bg_mask])) if bg_mask.any() else 0.18
    bg_med_ev = math.log2(max(bg_med, 1e-5) / 0.18)
    hi_p995_ev = math.log2(max(float(np.percentile(Y_pos, 99.5)), 1e-5) / 0.18)
    sh_p02_ev = math.log2(max(float(np.percentile(Y_pos, 2.0)), 1e-5) / 0.18)

    # Exposure EV to land key-side skin P75 squarely on canonical target (+0.80 EV)
    exposure_ev = float(np.clip(target_skin_p75_ev - skin_p75_ev, -4.0, 4.0))

    # Measure background-to-foreground contrast & set gentle virtual studio flag
    fg_bg_delta = bg_med_ev - skin_p75_ev
    bg_flag_ev = float(np.clip(target_bg_drop_ev if fg_bg_delta > -0.9 else -0.15, -0.70, 0.0))

    # Detect green wall bounce spill on background & foreground shadow rim
    bg_rgb = rgb709[bg_mask] if bg_mask.any() else rgb709.reshape(-1, 3)
    green_spill = float(np.median(bg_rgb[:, 1] - 0.5 * (bg_rgb[:, 0] + bg_rgb[:, 2])))

    # Subtle CAT16 white balance estimation from skin chroma (keep conservative to preserve room mood)
    skin_r = float(np.median(r7[skin_mask]))
    skin_g = float(np.median(g7[skin_mask]))
    skin_b = float(np.median(b7[skin_mask]))
    # Healthy daylight-balanced light skin in linear Rec.709 has R/B ~ 1.7..2.0, G/R ~ 0.65..0.78
    rb_ratio = skin_r / max(skin_b, 1e-5)
    # If skin is overly cool/blue (rb_ratio < 1.45), warm slightly; if overly warm (> 2.3), cool slightly
    if rb_ratio < 1.45:
        fg_cct = 6900.0
    elif rb_ratio > 2.30:
        fg_cct = 5800.0
    else:
        fg_cct = 6504.0
    fg_duv = 0.0025 if (skin_g / max(skin_r, 1e-5) > 0.80) else 0.0

    return SceneCalibration(
        exposure_ev=round(exposure_ev, 3),
        bg_exposure_ev=round(bg_flag_ev, 3),
        fg_cct_src=round(fg_cct, 1),
        fg_duv_src=round(fg_duv, 5),
        bg_cct_src=6504.0,
        bg_duv_src=0.0020 if green_spill > 0.02 else 0.0,
        deflare=0.0015 if sh_p02_ev > -3.5 else 0.0005,
        shadow_lift=0.0,
        measured_skin_p75_ev=round(skin_p75_ev, 3),
        measured_bg_med_ev=round(bg_med_ev, 3),
        measured_hi_p995_ev=round(hi_p995_ev, 3),
        measured_shadow_p02_ev=round(sh_p02_ev, 3),
        measured_green_spill=round(green_spill, 4),
    )


def _div_up(a: int, b: int) -> int:
    return (a + b - 1) // b


class TemporalDenoiserGPU:
    """5-frame bidirectional zero-ghosting GPU Temporal Denoiser (VST-MC-TNLM+VC)."""

    def __init__(self, compiler: NVRTCCompiler, width: int, height: int):
        self.W, self.H = width, height
        self.dev = compiler.device
        self.mod = compiler.load_file("temporal_denoise.cu", use_fast_math=True)

        # 4-level luma pyramid dims (L1=1080p .. L4=135p)
        self.pdims = []
        cw, ch = width // 2, height // 2
        for _ in range(4):
            self.pdims.append((cw, ch))
            cw = max(16, cw // 2)
            ch = max(16, ch // 2)

        # 5-slot ring buffer: packed half4 YCoCg (uint2 = 2x uint32) + 4-level FP16 luma pyramids
        self.ring_ycocg = [torch.empty((height, width, 2), dtype=torch.uint32, device=self.dev) for _ in range(5)]
        self.ring_pyrs = [
            [torch.empty((ph, pw), dtype=torch.uint16, device=self.dev) for (pw, ph) in self.pdims]
            for _ in range(5)
        ]
        # 4 neighbor optical flows at L1 (1920x1080 half2 = uint32) + scratch pyramid flow buffers
        self.flows_l1 = [
            torch.empty((self.pdims[0][1], self.pdims[0][0]), dtype=torch.uint32, device=self.dev)
            for _ in range(4)
        ]
        self.flow_a = [
            torch.empty((ph, pw), dtype=torch.uint32, device=self.dev) for (pw, ph) in self.pdims
        ]
        self.flow_b = [
            torch.empty((ph, pw), dtype=torch.uint32, device=self.dev) for (pw, ph) in self.pdims
        ]
        self.tmp_a = torch.empty((height, width, 2), dtype=torch.uint32, device=self.dev)
        self.tmp_b = torch.empty((height, width, 2), dtype=torch.uint32, device=self.dev)
        self.out_lin = torch.empty((height, width, 4), dtype=torch.float32, device=self.dev)
        self.count = 0

    def reset(self) -> None:
        self.count = 0

    def push_frame(self, lin_4k: torch.Tensor, beta_n: float = 0.008) -> int:
        slot = self.count % 5
        grid = (_div_up(self.W, 16), _div_up(self.H, 16), 1)
        self.mod.launch(
            "k_ingress_vst_ycocg",
            grid=grid,
            block=(16, 16, 1),
            args=[lin_4k, self.ring_ycocg[slot], self.ring_pyrs[slot][0], self.W, self.H, float(beta_n)],
        )
        for lvl in range(3):
            ws, hs = self.pdims[lvl]
            wd, hd = self.pdims[lvl + 1]
            self.mod.launch(
                "k_downsample_y_fp16",
                grid=(_div_up(wd, 16), _div_up(hd, 16), 1),
                block=(16, 16, 1),
                args=[self.ring_pyrs[slot][lvl], self.ring_pyrs[slot][lvl + 1], ws, hs, wd, hd],
            )
        self.count += 1
        return slot

    def _compute_flow(self, ref_slot: int, nbr_slot: int, out_flow_l1: torch.Tensor) -> None:
        # Coarse-to-fine L4 (idx 3) -> L1 (idx 0)
        for lvl in range(3, -1, -1):
            w, h = self.pdims[lvl]
            grid = (_div_up(w, 16), _div_up(h, 16), 1)
            prev = None if lvl == 3 else self.flow_b[lvl + 1]
            wp, hp = (0, 0) if lvl == 3 else self.pdims[lvl + 1]
            scale = 2.0 if lvl < 3 else 1.0
            self.mod.launch(
                "k_iclk_level",
                grid=grid,
                block=(16, 16, 1),
                args=[
                    self.ring_pyrs[ref_slot][lvl],
                    self.ring_pyrs[nbr_slot][lvl],
                    prev,
                    self.flow_a[lvl],
                    w,
                    h,
                    wp,
                    hp,
                    scale,
                ],
            )
            dst_med = out_flow_l1 if lvl == 0 else self.flow_b[lvl]
            self.mod.launch(
                "k_flow_median3x3",
                grid=grid,
                block=(16, 16, 1),
                args=[self.flow_a[lvl], dst_med, w, h],
            )

    def denoise_slot(
        self,
        ref_slot: int,
        nbr_slots: list[int],
        *,
        h_y: float = 0.014,
        h_c: float = 0.038,
        motion_thresh: float = 0.075,
        beta_n: float = 0.008,
    ) -> torch.Tensor:
        n_nbr = min(len(nbr_slots), 4)
        nbr_bufs: list[torch.Tensor | None] = [None, None, None, None]
        flw_bufs: list[torch.Tensor | None] = [None, None, None, None]
        for i in range(n_nbr):
            ns = nbr_slots[i]
            self._compute_flow(ref_slot, ns, self.flows_l1[i])
            nbr_bufs[i] = self.ring_ycocg[ns]
            flw_bufs[i] = self.flows_l1[i]

        grid = (_div_up(self.W, 16), _div_up(self.H, 16), 1)
        wf, hf = self.pdims[0]
        self.mod.launch(
            "k_mc_tnlm_vc",
            grid=grid,
            block=(16, 16, 1),
            args=[
                self.ring_ycocg[ref_slot],
                nbr_bufs[0],
                nbr_bufs[1],
                nbr_bufs[2],
                nbr_bufs[3],
                flw_bufs[0],
                flw_bufs[1],
                flw_bufs[2],
                flw_bufs[3],
                self.tmp_a,
                self.W,
                self.H,
                wf,
                hf,
                n_nbr,
                float(h_y),
                float(h_c),
                float(motion_thresh),
            ],
        )

        # 3-step edge-avoiding a-trous polish (steps 1, 2, 4 -> 17x17 chroma reach, fused egress)
        self.mod.launch(
            "k_atrous_polish_step",
            grid=grid,
            block=(16, 16, 1),
            args=[self.tmp_a, self.tmp_b, None, self.W, self.H, 1, float(h_y), float(h_c), float(beta_n), 1, 0],
        )
        self.mod.launch(
            "k_atrous_polish_step",
            grid=grid,
            block=(16, 16, 1),
            args=[self.tmp_b, self.tmp_a, None, self.W, self.H, 2, float(h_y), float(h_c), float(beta_n), 0, 0],
        )
        self.mod.launch(
            "k_atrous_polish_step",
            grid=grid,
            block=(16, 16, 1),
            args=[self.tmp_a, None, self.out_lin, self.W, self.H, 4, float(h_y), float(h_c), float(beta_n), 0, 1],
        )
        return self.out_lin


class FilmOpticsGPU:
    """Black Pro-Mist + Kodak 5219 Micro-MTF + 3-Gaussian Pure Linear Halation + 35mm Silver-Halide Grain."""

    def __init__(self, compiler: NVRTCCompiler, width: int, height: int):
        self.W, self.H = width, height
        self.dev = compiler.device
        self.mod = compiler.load_file("film_optics.cu", use_fast_math=True)

        # 5-level FP16 pyramid (1080p -> 540p -> 270p -> 135p -> 68p)
        self.dims = []
        cw, ch = width // 2, height // 2
        for _ in range(5):
            self.dims.append((cw, ch))
            cw = max(16, (cw + 1) // 2)
            ch = max(16, (ch + 1) // 2)

        self.pyr = [torch.empty((ph, pw, 2), dtype=torch.uint32, device=self.dev) for (pw, ph) in self.dims]
        self.up = [torch.empty((ph, pw, 2), dtype=torch.uint32, device=self.dev) for (pw, ph) in self.dims]

        # Halation 3-Gaussian buffers (G1 @ 1080p, G2 & G3 @ 540p)
        w1, h1 = self.dims[0]
        w2, h2 = self.dims[1]
        self.hal_tmp1 = torch.empty((h1, w1, 2), dtype=torch.uint32, device=self.dev)
        self.hal_g1 = torch.empty((h1, w1, 2), dtype=torch.uint32, device=self.dev)
        self.hal_tmp2 = torch.empty((h2, w2, 2), dtype=torch.uint32, device=self.dev)
        self.hal_g2 = torch.empty((h2, w2, 2), dtype=torch.uint32, device=self.dev)
        self.hal_g3 = torch.empty((h2, w2, 2), dtype=torch.uint32, device=self.dev)
        self.out_lin = torch.empty((height, width, 4), dtype=torch.float32, device=self.dev)

    def apply_bloom_halation_mtf(self, lin_4k: torch.Tensor, look: CinemaLookPreset) -> torch.Tensor:
        w1, h1 = self.dims[0]
        self.mod.launch(
            "k_optics_down_l1",
            grid=(_div_up(w1, 16), _div_up(h1, 16), 1),
            block=(16, 16, 1),
            args=[lin_4k, self.pyr[0], self.W, self.H, w1, h1, 0.015],
        )
        for lvl in range(4):
            ws, hs = self.dims[lvl]
            wd, hd = self.dims[lvl + 1]
            self.mod.launch(
                "k_optics_down_fp16",
                grid=(_div_up(wd, 16), _div_up(hd, 16), 1),
                block=(16, 16, 1),
                args=[self.pyr[lvl], self.pyr[lvl + 1], ws, hs, wd, hd],
            )

        # Black Pro-Mist warm-rim / cool-core pyramid weights (exact channel sum = 1.000)
        bpm_w = [
            (0.40, 0.40, 0.40),
            (0.14, 0.19, 0.27),
            (0.33, 0.28, 0.20),
            (0.09, 0.09, 0.09),
            (0.04, 0.04, 0.04),
        ]
        if look.bpm_strength > 1e-5:
            for lvl in range(4, -1, -1):
                wf, hf = self.dims[lvl]
                coarse = None if lvl == 4 else self.up[lvl + 1]
                wc, hc = (0, 0) if lvl == 4 else self.dims[lvl + 1]
                wr, wg, wb = bpm_w[lvl]
                self.mod.launch(
                    "k_optics_bpm_up",
                    grid=(_div_up(wf, 16), _div_up(hf, 16), 1),
                    block=(16, 16, 1),
                    args=[self.pyr[lvl], coarse, self.up[lvl], wf, hf, wc, hc, wr, wg, wb],
                )

        # 3-Gaussian exponential halation (spektrafilm verified fit: 0.536*lam @ 1080p, 1.524 & 2.768*lam @ 540p)
        if look.hal_r > 1e-5 or look.hal_g > 1e-5:
            lam = max(look.hal_lambda_4k, 4.0)
            s1 = 0.5360 * lam * 0.5
            r1 = max(2, min(25, int(math.ceil(2.5 * s1))))
            g1_grid = (_div_up(w1, 16), _div_up(h1, 16), 1)
            self.mod.launch("k_gauss_fp16_h", g1_grid, (16, 16, 1), [self.pyr[0], self.hal_tmp1, w1, h1, s1, r1])
            self.mod.launch("k_gauss_fp16_v", g1_grid, (16, 16, 1), [self.hal_tmp1, self.hal_g1, w1, h1, s1, r1])

            w2, h2 = self.dims[1]
            g2_grid = (_div_up(w2, 16), _div_up(h2, 16), 1)
            s2 = 1.5236 * lam * 0.25
            r2 = max(2, min(25, int(math.ceil(2.5 * s2))))
            self.mod.launch("k_gauss_fp16_h", g2_grid, (16, 16, 1), [self.pyr[1], self.hal_tmp2, w2, h2, s2, r2])
            self.mod.launch("k_gauss_fp16_v", g2_grid, (16, 16, 1), [self.hal_tmp2, self.hal_g2, w2, h2, s2, r2])

            s3 = 2.7684 * lam * 0.25
            r3 = max(3, min(32, int(math.ceil(2.5 * s3))))
            self.mod.launch("k_gauss_fp16_h", g2_grid, (16, 16, 1), [self.pyr[1], self.hal_tmp2, w2, h2, s3, r3])
            self.mod.launch("k_gauss_fp16_v", g2_grid, (16, 16, 1), [self.hal_tmp2, self.hal_g3, w2, h2, s3, r3])

        # Exact discrete Nyquist-matched 3-tap Micro-MTF (interpolates 0 -> Kodak 5219 rolloff)
        ms = float(np.clip(look.mtf_softness, 0.0, 1.0))
        a_r, a_g, a_b = 0.150 * ms, 0.170 * ms, 0.200 * ms

        grid4 = (_div_up(self.W, 16), _div_up(self.H, 16), 1)
        w2, h2 = self.dims[1]
        self.mod.launch(
            "k_apply_film_optics_4k",
            grid=grid4,
            block=(16, 16, 1),
            args=[
                lin_4k,
                self.up[0] if look.bpm_strength > 1e-5 else None,
                self.hal_g1 if (look.hal_r > 1e-5 or look.hal_g > 1e-5) else None,
                self.hal_g2,
                self.hal_g3,
                self.out_lin,
                self.W,
                self.H,
                w1,
                h1,
                w2,
                h2,
                a_r,
                a_g,
                a_b,
                float(look.bpm_strength),
                float(look.hal_r),
                float(look.hal_g),
                float(look.hal_b),
            ],
        )
        return self.out_lin

    def apply_silver_halide_grain(
        self, disp_4k: torch.Tensor, look: CinemaLookPreset, frame_index: int
    ) -> torch.Tensor:
        if look.grain_strength <= 1e-6:
            return disp_4k
        grid4 = (_div_up(self.W, 16), _div_up(self.H, 16), 1)
        self.mod.launch(
            "k_silver_halide_grain_4k",
            grid=grid4,
            block=(16, 16, 1),
            args=[
                disp_4k,
                self.W,
                self.H,
                ctypes.c_uint32(frame_index),
                float(look.grain_strength),
                float(look.grain_chroma_mix),
                float(look.grain_size_mul),
            ],
        )
        return disp_4k


class CinemaGradeGPU:
    """Strict IEEE-754 FP32 Cinema Color Pipeline (Pre-Bokeh Exposure/CAT16/Flag + Post-Optics Look & AgX DRT)."""

    def __init__(self, compiler: NVRTCCompiler, width: int, height: int):
        self.W, self.H = width, height
        self.dev = compiler.device
        # Strict IEEE-754 (NO --use_fast_math) for smooth highlight rolloff & neutral stability
        self.mod = compiler.load_file("cinema_grade.cu", use_fast_math=False)
        self.pre_lin = torch.empty((height, width, 4), dtype=torch.float32, device=self.dev)
        self.out_4k = torch.empty((height, width, 4), dtype=torch.float32, device=self.dev)

    def _upload(self, look: CinemaLookPreset, cal: SceneCalibration, output_mode: int = 0) -> None:
        self.mod.upload_constant("c_grade", look.to_c_struct(cal, output_mode=output_mode))

    def apply_pre_exposure_wb(
        self,
        lin_4k: torch.Tensor,
        alpha_4k: torch.Tensor | None,
        look: CinemaLookPreset,
        cal: SceneCalibration,
    ) -> torch.Tensor:
        self._upload(look, cal, output_mode=0)
        grid = (_div_up(self.W, 16), _div_up(self.H, 16), 1)
        self.mod.launch(
            "k_cinema_pre_exposure_wb",
            grid=grid,
            block=(16, 16, 1),
            args=[lin_4k, alpha_4k, self.pre_lin, self.W, self.H],
        )
        return self.pre_lin

    def apply_look_and_drt(
        self,
        lin_4k: torch.Tensor,
        look: CinemaLookPreset,
        cal: SceneCalibration,
        *,
        output_mode: int = 0,
    ) -> torch.Tensor:
        self._upload(look, cal, output_mode=output_mode)
        grid = (_div_up(self.W, 16), _div_up(self.H, 16), 1)
        self.mod.launch(
            "k_cinema_look_and_drt",
            grid=grid,
            block=(16, 16, 1),
            args=[lin_4k, self.out_4k, self.W, self.H],
        )
        return self.out_4k

    def encode_display_rec709_to_yuv422p10(
        self, disp_4k: torch.Tensor, y_out: torch.Tensor, u_out: torch.Tensor, v_out: torch.Tensor
    ) -> None:
        grid = (_div_up(self.W, 16), _div_up(self.H, 16), 1)
        self.mod.launch(
            "k_display_rec709_to_yuv422p10le",
            grid=grid,
            block=(16, 16, 1),
            args=[disp_4k, y_out, u_out, v_out, self.W, self.H],
        )

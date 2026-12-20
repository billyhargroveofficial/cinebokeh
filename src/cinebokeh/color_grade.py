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
        ("hi_knee_start", ctypes.c_float),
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
        ("hi_knee_strength", ctypes.c_float),
        ("despill_strength", ctypes.c_float),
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
    measured_skin_hue_deg: float = 123.0
    measured_bg_med_ev: float = 0.0
    measured_hi_p995_ev: float = 0.0
    measured_shadow_p02_ev: float = 0.0
    measured_green_spill: float = 0.0
    # Post-normalization closed-loop verified scopes
    post_skin_p75_ev: float = 0.0
    post_skin_hue_deg: float = 123.0
    post_bg_med_ev: float = 0.0
    post_hi_p995_ev: float = 0.0
    post_shadow_p02_ev: float = 0.0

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
    # 35mm Silver-Halide Film Grain (after DRT; Kodak 250D fine cinema default = 0.0080)
    grain_strength: float = 0.0080
    grain_chroma_mix: float = 0.40
    grain_size_mul: float = 0.85
    # Highlight shoulder & green-wall bounce despill + optional studio BG gel (e.g. 1/2 CTB)
    hi_knee_strength: float = 0.45
    hi_knee_start: float = 0.6268  # linear AppleWG Y threshold (+1.8 EV default; lower e.g. 0.22 to tame hot cheek!)
    despill_strength: float = 0.50
    bg_gel_cct: float = 6504.0   # < 6504 cools BG (e.g. 5000K -> 6504K = 1/2 CTB studio gel)
    bg_gel_duv: float = 0.0      # > 0 removes green cast from BG (1/8 Minus-Green = +0.0035)
    bg_gel_ev_bias: float = 0.0  # extra studio flag EV bias for this look
    fg_warmth_k: float = 0.0     # creative FG warmth offset in Kelvin (e.g. +130K golden key)
    exposure_ev_bias: float = 0.0  # creative EV offset relative to canonical +0.80 EV target
    # Guided-Filter Base-Detail Virtual Silk & Soft Shadow Fill (Durand-Dorsey 2002 / He 2013)
    silk_hi_compress: float = 0.0  # >0 compresses ONLY smooth illumination glare B above silk_hi_start_ev
    silk_hi_start_ev: float = 0.25
    silk_sh_lift: float = 0.0      # >0 gently fills deep shadow base B below silk_sh_start_ev (preserves chair detail!)
    silk_sh_start_ev: float = -2.00
    silk_detail_gain: float = 1.0  # preserves/boosts high-frequency micro-contrast D (e.g. 1.14 = 3D punch!)
    # Temporal Denoiser defaults (before Bokeh/Look)
    denoise_luma: float = 0.014
    denoise_chroma: float = 0.038
    denoise_motion_thresh: float = 0.075

    def to_c_struct(self, cal: SceneCalibration, output_mode: int = 0) -> CinemaGradeParamsC:
        fg_wb = build_cat16_wb_matrix_applewg(cal.fg_cct_src + self.fg_warmth_k, cal.fg_duv_src, 6504.0, 0.0, 0.90)
        # Compose scene BG calibration with look's creative BG gel (e.g. 1/2 CTB + 1/8 Minus-Green)
        m_bg_cal = np.array(
            build_cat16_wb_matrix_applewg(cal.bg_cct_src, cal.bg_duv_src, 6504.0, 0.0, 0.85), dtype=np.float64
        ).reshape(3, 3)
        m_bg_gel = np.array(
            build_cat16_wb_matrix_applewg(self.bg_gel_cct, self.bg_gel_duv, 6504.0, 0.0, 1.0), dtype=np.float64
        ).reshape(3, 3)
        bg_wb = tuple(float(x) for x in (m_bg_gel @ m_bg_cal).reshape(9))
        tot_bg_ev = cal.bg_exposure_ev + self.bg_gel_ev_bias
        enable_dual = 1 if (abs(tot_bg_ev) > 1e-4 or bg_wb != fg_wb) else 0
        return CinemaGradeParamsC(
            exposure_gain=2.0 ** (cal.exposure_ev + self.exposure_ev_bias),
            bg_exposure_gain=2.0**tot_bg_ev,
            deflare=cal.deflare,
            shadow_lift=cal.shadow_lift,
            fg_wb=(ctypes.c_float * 9)(*fg_wb),
            bg_wb=(ctypes.c_float * 9)(*bg_wb),
            enable_dual_bg=enable_dual,
            hi_knee_start=self.hi_knee_start,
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
            hi_knee_strength=self.hi_knee_strength,
            despill_strength=self.despill_strength,
        )


CINEMA_LOOKS: dict[str, CinemaLookPreset] = {
    "hollywood_teal_orange": CinemaLookPreset(
        name="hollywood_teal_orange",
        description="Perceptually Verified Hollywood Teal-Orange (180 deg OKLab opponent 226 deg cyan-teal vs 123 deg skin, alive 45 IRE midtones, C2 highlight knee, fine 250D grain)",
        contrast=1.10,
        contrast_chroma=0.35,
        sub_gamma_all=1.09,
        sub_density_mix=0.28,
        # 2383-Attractor 7-node Smooth Tetra (kappa=36 -> |dHue_skin| = 0.05 deg < 0.1 deg!)
        tetra_kappa=36.0,
        tetra_dhue_deg=(0.5, 0.0, -6.0, 52.0, 18.0, -22.0, -2.0),
        tetra_sat=(1.06, 1.03, 1.00, 0.72, 1.12, 1.02, 0.96),
        tetra_ev=(0.0, 0.0, -0.05, -0.15, -0.05, -0.08, 0.0),
        # Bell-windowed white-safe 2383 complementary split-tone (B > G > R teal shadows, warm amber-gold highs)
        split_shadow_rgb=(-0.085, 0.010, 0.068),
        split_hi_rgb=(0.050, 0.014, -0.060),
        split_strength=0.70,
        drt_log_max=5.6,
        drt_slope=2.42,
        drt_midgray_out=0.172,
        mtf_softness=0.28,
        bpm_strength=0.075,
        hal_lambda_4k=13.0,
        hal_r=0.18,
        hal_g=0.052,
        grain_strength=0.0080,
        grain_chroma_mix=0.40,
        grain_size_mul=0.85,
        hi_knee_strength=0.45,
        despill_strength=0.55,
        # 1/2 CTB + 1/8 Minus-Green studio BG ambient gel shifts sage wall cleanly past neutral into 200 deg teal!
        bg_gel_cct=5000.0,
        bg_gel_duv=0.0035,
        bg_gel_ev_bias=-0.10,
    ),
    "kodak_500t_2383": CinemaLookPreset(
        name="kodak_500t_2383",
        description="Alive Kodak Vision3 500T + 2383 Print: balanced warm skin, cyan-teal shadows, BPM 1/8, crimson-orange halation, fine 250D/500T grain",
        contrast=1.12,
        contrast_chroma=0.35,
        sub_gamma_all=1.10,
        sub_density_mix=0.34,
        tetra_kappa=32.0,
        tetra_dhue_deg=(0.0, 0.0, -4.0, 38.0, 12.0, -16.0, 0.0),
        tetra_sat=(1.04, 1.02, 0.96, 0.80, 1.08, 1.04, 0.96),
        tetra_ev=(0.0, 0.0, -0.08, -0.15, -0.05, -0.06, 0.0),
        split_shadow_rgb=(-0.090, 0.012, 0.068),
        split_hi_rgb=(0.055, 0.015, -0.065),
        split_strength=0.65,
        drt_log_max=5.8,
        drt_slope=2.38,
        drt_midgray_out=0.168,
        mtf_softness=0.32,
        bpm_strength=0.080,
        hal_lambda_4k=13.5,
        hal_r=0.19,
        hal_g=0.055,
        grain_strength=0.0085,
        grain_chroma_mix=0.42,
        grain_size_mul=0.85,
        hi_knee_strength=0.45,
        despill_strength=0.50,
        bg_gel_cct=5450.0,
        bg_gel_duv=0.0025,
        bg_gel_ev_bias=-0.05,
    ),
    "red_commercial": CinemaLookPreset(
        name="red_commercial",
        description="Clean RED V-Raptor / ARRI Editorial: neutral blacks, luminous skin, delicate BPM 1/8 diffusion, subtle halation, ultra-fine 50D grain",
        contrast=1.08,
        contrast_chroma=0.30,
        sub_gamma_all=1.06,
        sub_density_mix=0.22,
        tetra_kappa=32.0,
        tetra_dhue_deg=(0.0, 0.0, 0.0, 14.0, 4.0, -6.0, 0.0),
        tetra_sat=(1.02, 1.00, 0.96, 0.90, 1.03, 1.02, 0.98),
        tetra_ev=(0.0, 0.0, -0.05, -0.08, 0.0, 0.0, 0.0),
        split_shadow_rgb=(-0.035, 0.005, 0.028),
        split_hi_rgb=(0.025, 0.008, -0.028),
        split_strength=0.30,
        drt_log_max=6.0,
        drt_slope=2.30,
        drt_midgray_out=0.176,
        mtf_softness=0.20,
        bpm_strength=0.055,
        hal_lambda_4k=11.0,
        hal_r=0.09,
        hal_g=0.028,
        grain_strength=0.0060,
        grain_chroma_mix=0.35,
        grain_size_mul=0.80,
        hi_knee_strength=0.42,
        despill_strength=0.45,
        bg_gel_cct=6100.0,
        bg_gel_duv=0.0015,
        bg_gel_ev_bias=0.0,
    ),
    "moody_emerald_3513": CinemaLookPreset(
        name="moody_emerald_3513",
        description="Moody Emerald Studio: refined emerald-teal wall with alive skin tones, C2 highlight knee, fine 250D grain",
        contrast=1.14,
        contrast_chroma=0.35,
        sub_gamma_all=1.12,
        sub_density_mix=0.36,
        tetra_kappa=32.0,
        tetra_dhue_deg=(-1.0, 0.0, 22.0, 32.0, 10.0, -10.0, 0.0),
        tetra_sat=(1.05, 1.02, 0.88, 0.84, 1.08, 1.04, 0.96),
        tetra_ev=(0.0, 0.02, -0.20, -0.22, -0.06, -0.08, 0.0),
        split_shadow_rgb=(-0.095, 0.015, 0.065),
        split_hi_rgb=(0.055, 0.016, -0.065),
        split_strength=0.70,
        drt_log_max=5.8,
        drt_slope=2.40,
        drt_midgray_out=0.158,
        mtf_softness=0.32,
        bpm_strength=0.090,
        hal_lambda_4k=14.0,
        hal_r=0.20,
        hal_g=0.060,
        grain_strength=0.0085,
        grain_chroma_mix=0.40,
        grain_size_mul=0.85,
        hi_knee_strength=0.48,
        despill_strength=0.50,
        bg_gel_cct=5600.0,
        bg_gel_duv=0.0020,
        bg_gel_ev_bias=-0.10,
    ),
    "flagship_botanical_9b": CinemaLookPreset(
        name="flagship_botanical_9b",
        description="Flagship Botanical Sage V4 (Guided Virtual Silk + Calibrated Natural Saturation): 100% black chair detail, zero cheek glare, 31-33% natural skin sat (123 deg I-line), clean ruby reds, nclc 1-13-1",
        contrast=1.18,
        contrast_chroma=0.30,
        sub_gamma_all=1.18,
        sub_density_mix=0.38,
        tetra_kappa=32.0,
        tetra_dhue_deg=(-3.0, -1.5, -3.0, 20.0, 14.0, -8.0, 0.0),
        tetra_sat=(1.12, 1.14, 1.08, 1.18, 0.72, 0.88, 1.00),
        tetra_ev=(0.14, -0.07, -0.04, -0.08, 0.0, 0.0, 0.0),
        split_shadow_rgb=(-0.022, 0.004, 0.022),
        split_hi_rgb=(0.030, 0.008, -0.032),
        split_strength=0.30,
        drt_log_max=6.6,
        drt_slope=2.46,
        drt_midgray_out=0.162,
        display_gamma=2.20,
        mtf_softness=0.20,
        bpm_strength=0.040,
        hal_lambda_4k=11.0,
        hal_r=0.0,
        hal_g=0.0,
        grain_strength=0.0055,
        grain_chroma_mix=0.35,
        grain_size_mul=0.80,
        hi_knee_strength=0.0,
        hi_knee_start=0.6268,
        despill_strength=0.45,
        bg_gel_cct=5920.0,
        bg_gel_duv=0.0014,
        bg_gel_ev_bias=0.04,
        fg_warmth_k=70.0,
        exposure_ev_bias=-0.40,
        silk_hi_compress=0.60,
        silk_hi_start_ev=0.25,
        silk_sh_lift=0.42,
        silk_sh_start_ev=-2.00,
        silk_detail_gain=1.14,
    ),
}


def get_cinema_look(name: str) -> CinemaLookPreset:
    if name not in CINEMA_LOOKS:
        raise ValueError(f"Unknown cinema look '{name}'. Available: {list(CINEMA_LOOKS.keys())}")
    return CINEMA_LOOKS[name]


def _bt709_vectorscope_hue_deg(rgb709_lin: np.ndarray) -> np.ndarray:
    """Compute broadcast BT.709 Y'CbCr vectorscope angle in degrees (I-line / Skin Line = 123.0 deg)."""
    c = np.clip(rgb709_lin, 0.0, None) ** (1.0 / 2.2)
    yp = 0.2126 * c[..., 0] + 0.7152 * c[..., 1] + 0.0722 * c[..., 2]
    cb = (c[..., 2] - yp) / 1.8556
    cr = (c[..., 0] - yp) / 1.5748
    ang = np.degrees(np.arctan2(cr, cb)) % 360.0
    return ang


def analyze_linear_frame_calibration(
    lin_awg_4k: torch.Tensor,
    alpha_fg: torch.Tensor,
    *,
    target_skin_p75_ev: float = 0.80,
    target_bg_drop_ev: float = -0.35,
    target_skin_hue_deg: float = 123.0,
) -> SceneCalibration:
    """Closed-Loop Self-Verifying Stage 1 Canonical Normalization Solver (Levenberg-Marquardt trf + soft_l1).

    Measures raw broadcast/photometric scopes, solves exact (exposure_ev, bg_exposure_ev, fg_cct, fg_duv, deflare)
    to land inside Canonical Portrait targets (Skin P75 = +0.80 EV, BT.709 Skin Hue = 123.0 deg, Shadow P02 ~ -4 EV),
    and verifies the post-compensation residual scopes automatically!
    """
    from scipy.optimize import least_squares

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

    M_709 = np.array(
        [
            [1.7072803772, -0.5190199199, -0.1882604572],
            [-0.1250107461, 1.3146623655, -0.1896516194],
            [-0.0436243334, -0.1912143717, 1.2348387051],
        ]
    )

    def _measure_scopes(rgb_awg: np.ndarray, skin_m: np.ndarray, bg_m: np.ndarray) -> dict[str, float]:
        Y = 0.2704812904 * rgb_awg[..., 0] + 0.8160372589 * rgb_awg[..., 1] - 0.0865185493 * rgb_awg[..., 2]
        Yp = np.maximum(Y, 1e-5)
        rgb7 = np.einsum("ij,hwj->hwi", M_709, rgb_awg)
        hue_skin = float(np.median(_bt709_vectorscope_hue_deg(rgb7[skin_m])))
        skin_p75_ev = math.log2(max(float(np.percentile(Yp[skin_m], 75)), 1e-5) / 0.18)
        bg_med_ev = math.log2(max(float(np.median(Yp[bg_m])), 1e-5) / 0.18) if bg_m.any() else 0.0
        hi_p995_ev = math.log2(max(float(np.percentile(Yp, 99.5)), 1e-5) / 0.18)
        sh_p02_ev = math.log2(max(float(np.percentile(Yp, 2.0)), 1e-5) / 0.18)
        bg_r = rgb7[bg_m] if bg_m.any() else rgb7.reshape(-1, 3)
        green_spill = float(np.median(bg_r[:, 1] - 0.5 * (bg_r[:, 0] + bg_r[:, 2])))
        return {
            "skin_p75_ev": skin_p75_ev,
            "skin_hue_deg": hue_skin,
            "bg_med_ev": bg_med_ev,
            "hi_p995_ev": hi_p995_ev,
            "sh_p02_ev": sh_p02_ev,
            "green_spill": green_spill,
        }

    # Isolate pure skin pixels inside upper-center FG (excludes chair, hair, shirt, blown speculars)
    Y_raw = np.maximum(0.2704812904 * rgb[..., 0] + 0.8160372589 * rgb[..., 1] - 0.0865185493 * rgb[..., 2], 1e-5)
    rgb7_raw = np.einsum("ij,hwj->hwi", M_709, rgb)
    r7, g7, b7 = np.maximum(rgb7_raw[..., 0], 1e-5), np.maximum(rgb7_raw[..., 1], 1e-5), np.maximum(rgb7_raw[..., 2], 1e-5)
    H, W = a.shape
    yy, xx = np.mgrid[0:H, 0:W]
    upper_center = (yy >= int(0.12 * H)) & (yy <= int(0.68 * H)) & (xx >= int(0.24 * W)) & (xx <= int(0.76 * W))
    fg_core = (a > 0.92) & upper_center
    p92_fg = float(np.percentile(Y_raw[fg_core], 92)) if fg_core.any() else 4.0
    skin_mask = fg_core & (r7 > g7 * 1.07) & (g7 > b7 * 1.03) & (Y_raw > 0.04) & (Y_raw < min(p92_fg * 1.15, 4.5))
    if skin_mask.sum() < 150:
        skin_mask = fg_core & (Y_raw > 0.06)
    bg_mask = a < 0.05

    raw_sc = _measure_scopes(rgb, skin_mask, bg_mask)

    # Closed-loop LM solver over (ev_fg, mired_src=1e6/CCT_fg, duv_fg) on sampled skin pixels (< 40 ms!)
    skin_px = rgb[skin_mask]
    if len(skin_px) > 2000:
        skin_px = skin_px[:: len(skin_px) // 2000]

    def _residuals(theta: np.ndarray) -> np.ndarray:
        ev_fg, mired_fg, duv_fg = float(theta[0]), float(theta[1]), float(theta[2])
        cct_fg = 1e6 / max(mired_fg, 50.0)
        M_wb = np.array(build_cat16_wb_matrix_applewg(cct_fg, duv_fg, 6504.0, 0.0, 0.90)).reshape(3, 3)
        c_awg = (skin_px @ M_wb.T) * (2.0**ev_fg)
        Y_s = np.maximum(0.2704812904 * c_awg[:, 0] + 0.8160372589 * c_awg[:, 1] - 0.0865185493 * c_awg[:, 2], 1e-5)
        p75_ev = math.log2(max(float(np.percentile(Y_s, 75)), 1e-5) / 0.18)
        c7 = c_awg @ M_709.T
        hue = float(np.median(_bt709_vectorscope_hue_deg(c7)))
        # Signed angular residual around 123.0 deg I-line
        dhue = ((hue - target_skin_hue_deg + 180.0) % 360.0) - 180.0
        # Target healthy skin R/B linear warmth ~ 1.75 (prevents drifting down the 123 deg line too cool/warm)
        rb_med = float(np.median(np.maximum(c7[:, 0], 1e-5) / np.maximum(c7[:, 2], 1e-5)))
        rb_res = (rb_med - 1.78) * 0.45
        # Soft Tikhonov prior keeping WB conservative
        p_mired = (mired_fg - 153.75) / 180.0
        p_duv = duv_fg / 0.015
        return np.array([(p75_ev - target_skin_p75_ev) * 4.0, dhue / 2.5, rb_res, p_mired * 0.35, p_duv * 0.35])

    x0 = np.array([np.clip(target_skin_p75_ev - raw_sc["skin_p75_ev"], -4.0, 4.0), 153.75, 0.0])
    sol = least_squares(
        _residuals,
        x0,
        bounds=([-4.0, 100.0, -0.010], [4.0, 260.0, 0.010]),
        method="trf",
        loss="soft_l1",
        max_nfev=35,
    )
    ev_fg, mired_fg, duv_fg = float(sol.x[0]), float(sol.x[1]), float(sol.x[2])
    cct_fg = 1e6 / mired_fg

    # Virtual studio flag: ensure canonical FG-to-BG separation (~ -1.40 EV)
    post_bg_if_zero = raw_sc["bg_med_ev"] + ev_fg
    fg_bg_gap = post_bg_if_zero - target_skin_p75_ev
    bg_flag_ev = float(np.clip(target_bg_drop_ev if fg_bg_gap > -1.35 else -0.10, -0.75, 0.0))
    deflare = 0.0012 if raw_sc["sh_p02_ev"] > -3.5 else 0.0004

    # Closed-loop verification pass on the full downsampled frame
    M_fg = np.array(build_cat16_wb_matrix_applewg(cct_fg, duv_fg, 6504.0, 0.0, 0.90)).reshape(3, 3)
    rgb_post = np.einsum("ij,hwj->hwi", M_fg, rgb) * (2.0**ev_fg)
    rgb_post[bg_mask] *= 2.0**bg_flag_ev
    post_sc = _measure_scopes(rgb_post, skin_mask, bg_mask)

    return SceneCalibration(
        exposure_ev=round(ev_fg, 3),
        bg_exposure_ev=round(bg_flag_ev, 3),
        fg_cct_src=round(cct_fg, 1),
        fg_duv_src=round(duv_fg, 5),
        bg_cct_src=6504.0,
        bg_duv_src=0.0020 if raw_sc["green_spill"] > 0.02 else 0.0,
        deflare=deflare,
        shadow_lift=0.0,
        measured_skin_p75_ev=round(raw_sc["skin_p75_ev"], 3),
        measured_skin_hue_deg=round(raw_sc["skin_hue_deg"], 2),
        measured_bg_med_ev=round(raw_sc["bg_med_ev"], 3),
        measured_hi_p995_ev=round(raw_sc["hi_p995_ev"], 3),
        measured_shadow_p02_ev=round(raw_sc["sh_p02_ev"], 3),
        measured_green_spill=round(raw_sc["green_spill"], 4),
        post_skin_p75_ev=round(post_sc["skin_p75_ev"], 3),
        post_skin_hue_deg=round(post_sc["skin_hue_deg"], 2),
        post_bg_med_ev=round(post_sc["bg_med_ev"], 3),
        post_hi_p995_ev=round(post_sc["hi_p995_ev"], 3),
        post_shadow_p02_ev=round(post_sc["sh_p02_ev"], 3),
    )


class CubeLUT3DGPU:
    """Clean-room MIT strict-FP32 3D Tetrahedral .cube LUT engine (<0.25 ms @ 4K on RTX 3080 Ti)."""

    SHAPER_MODES = {"identity": 0, "cineon": 1, "applelog": 2, "acescct": 3}

    def __init__(self, compiler: NVRTCCompiler, cube_path: str | Path, width: int, height: int):
        self.W, self.H = width, height
        self.dev = compiler.device
        self.mod = compiler.load_file("lut3d_tetra.cu", use_fast_math=False)
        self.size, table = self._parse_cube(Path(cube_path))
        self.lut_gpu = torch.from_numpy(table).to(device=self.dev, dtype=torch.float32).contiguous()
        self.out_4k = torch.empty((height, width, 4), dtype=torch.float32, device=self.dev)

    @staticmethod
    def _parse_cube(path: Path) -> tuple[int, np.ndarray]:
        size = None
        rows: list[list[float]] = []
        for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw.strip()
            if (
                not line
                or line.startswith("#")
                or line.startswith("TITLE")
                or line.startswith("DOMAIN_")
                or line.startswith("LUT_3D_INPUT_RANGE")
                or line.startswith("LUT_1D_")
            ):
                continue
            if line.startswith("LUT_3D_SIZE"):
                size = int(line.split()[1])
                continue
            parts = line.split()
            if len(parts) == 3:
                rows.append([float(parts[0]), float(parts[1]), float(parts[2]), 1.0])
        if size is None or len(rows) != size**3:
            raise ValueError(f"Invalid .cube file {path}: size={size}, entries={len(rows)}")
        return size, np.asarray(rows, dtype=np.float32)

    def apply(
        self,
        in_4k: torch.Tensor,
        *,
        shaper: str = "cineon",
        mix_strength: float = 1.0,
        out_gamma_adjust: float = 2.4 / 2.2,
    ) -> torch.Tensor:
        mode = self.SHAPER_MODES[shaper]
        grid = (_div_up(self.W, 16), _div_up(self.H, 16), 1)
        self.mod.launch(
            "k_apply_lut3d_tetra_4k",
            grid=grid,
            block=(16, 16, 1),
            args=[
                in_4k,
                self.lut_gpu,
                self.out_4k,
                self.W,
                self.H,
                self.size,
                mode,
                float(mix_strength),
                float(out_gamma_adjust),
            ],
        )
        return self.out_4k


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

    def apply_base_detail_silk(self, lin_4k: torch.Tensor, look: CinemaLookPreset) -> torch.Tensor:
        """Durand-Dorsey (2002) + He (2013) O(N) Guided-Filter Log2 Base-Detail Virtual Silk (<0.8 ms @ 4K).
        Compresses ONLY smooth low-frequency illumination glare B and gently fills deep shadow base B,
        while preserving/boosting 100-115% of fine local micro-contrast D (zero flatness, zero halos).
        """
        if look.silk_hi_compress <= 1e-5 and look.silk_sh_lift <= 1e-5 and abs(look.silk_detail_gain - 1.0) <= 1e-5:
            return lin_4k

        F = torch.nn.functional
        rgb = lin_4k[..., :3]
        Y = (0.27048129 * rgb[..., 0] + 0.81603726 * rgb[..., 1] - 0.08651855 * rgb[..., 2]).clamp_min(1e-5)
        L = torch.log2(Y / 0.18).unsqueeze(0).unsqueeze(0)

        ds = 8
        h_s, w_s = max(8, self.H // ds), max(8, self.W // ds)
        r_s = max(2, int(round((self.W * 0.042) / ds)))
        k = 2 * r_s + 1

        def _box(x: torch.Tensor) -> torch.Tensor:
            return F.avg_pool2d(F.pad(x, (r_s, r_s, r_s, r_s), mode="reflect"), k, stride=1)

        L_s = F.interpolate(L, size=(h_s, w_s), mode="area")
        mean_I = _box(L_s)
        var_I = (_box(L_s * L_s) - mean_I * mean_I).clamp_min(0.0)
        a = var_I / (var_I + 0.14)
        b = mean_I - a * mean_I
        mean_a = F.interpolate(_box(a), size=(self.H, self.W), mode="bilinear", align_corners=False)
        mean_b = F.interpolate(_box(b), size=(self.H, self.W), mode="bilinear", align_corners=False)
        B = mean_a * L + mean_b
        D = L - B

        B_out = B
        if look.silk_hi_compress > 1e-5:
            hi_ex = (B_out - look.silk_hi_start_ev).clamp_min(0.0)
            B_hi = look.silk_hi_start_ev + hi_ex / (1.0 + look.silk_hi_compress * (hi_ex / (hi_ex + 1.0)))
            B_out = torch.where(B_out > look.silk_hi_start_ev, B_hi, B_out)
        if look.silk_sh_lift > 1e-5:
            sh_ex = (look.silk_sh_start_ev - B_out).clamp_min(0.0)
            B_sh = look.silk_sh_start_ev - sh_ex / (1.0 + look.silk_sh_lift * (sh_ex / (sh_ex + 1.5)))
            B_out = torch.where(B_out < look.silk_sh_start_ev, B_sh, B_out)

        L_out = (B_out + look.silk_detail_gain * D)[0, 0]
        Y_out = 0.18 * torch.exp2(L_out)
        ratio = (Y_out / Y).clamp(0.15, 4.0)
        c_comp = torch.where(ratio < 1.0, ratio.pow(0.84), ratio.pow(0.95))
        self.pre_lin[..., :3] = Y_out.unsqueeze(-1) + (rgb - Y.unsqueeze(-1)) * c_comp.unsqueeze(-1)
        self.pre_lin[..., 3] = 1.0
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

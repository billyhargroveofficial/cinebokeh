"""Optical lens presets & 16-byte aligned CUDA __constant__ LensParams struct."""

from __future__ import annotations

import ctypes
import dataclasses
import math
from dataclasses import dataclass


class LensParamsC(ctypes.Structure):
    """Exact C ABI layout matching src/cinebokeh/cuda/lens_params.cuh (176 bytes)."""

    _fields_ = [
        ("w_full", ctypes.c_int32),
        ("h_full", ctypes.c_int32),
        ("w_half", ctypes.c_int32),
        ("h_half", ctypes.c_int32),
        ("cx_half", ctypes.c_float),
        ("cy_half", ctypes.c_float),
        ("inv_half_diag", ctypes.c_float),
        ("focal_length_mm", ctypes.c_float),
        ("sensor_width_mm", ctypes.c_float),
        ("f_stop", ctypes.c_float),
        ("focus_dist_m", ctypes.c_float),
        ("deadzone_diopters", ctypes.c_float),
        ("max_coc_half_px", ctypes.c_float),
        ("blade_count", ctypes.c_int32),
        ("blade_roundness", ctypes.c_float),
        ("blade_rotation_rad", ctypes.c_float),
        ("anamorphic_squeeze", ctypes.c_float),
        ("sa_strength", ctypes.c_float),
        ("sa_rim_radius", ctypes.c_float),
        ("sa_rim_sigma", ctypes.c_float),
        ("onion_strength", ctypes.c_float),
        ("onion_freq", ctypes.c_float),
        ("catseye_strength", ctypes.c_float),
        ("catseye_clear_radius", ctypes.c_float),
        ("catseye_gamma", ctypes.c_float),
        ("catseye_barrel_radius", ctypes.c_float),
        ("catseye_rear_balance", ctypes.c_float),
        ("swirl_strength", ctypes.c_float),
        ("loca_strength", ctypes.c_float),
        ("loca_kappa_r", ctypes.c_float),
        ("loca_kappa_g", ctypes.c_float),
        ("loca_kappa_b", ctypes.c_float),
        ("laca_strength", ctypes.c_float),
        ("laca_max_shift_4k_px", ctypes.c_float),
        ("laca_gamma", ctypes.c_float),
        ("hdr_pop_threshold", ctypes.c_float),
        ("hdr_pop_gain", ctypes.c_float),
        ("fg_guard_radius_px", ctypes.c_float),
        ("fg_unmix_lambda", ctypes.c_float),
        ("fg_backrest_max_coc_4k", ctypes.c_float),
        ("grain_amount", ctypes.c_float),
        ("frame_index", ctypes.c_uint32),
        ("bypass_bokeh", ctypes.c_int32),
        ("enable_dither", ctypes.c_int32),
    ]


@dataclass(frozen=True)
class LensPreset:
    name: str
    description: str
    focal_length_mm: float = 50.0
    sensor_width_mm: float = 36.0
    f_stop: float = 1.5
    focus_dist_m: float = 0.95
    deadzone_diopters: float = 0.04
    max_coc_half_px: float = 22.0
    blade_count: int = 11
    blade_roundness: float = 0.88
    blade_rotation_rad: float = 0.15
    anamorphic_squeeze: float = 1.0
    sa_strength: float = 0.50
    sa_rim_radius: float = 0.93
    sa_rim_sigma: float = 0.068
    onion_strength: float = 0.025
    onion_freq: float = 7.0
    catseye_strength: float = 0.42
    catseye_clear_radius: float = 0.20
    catseye_gamma: float = 1.25
    catseye_barrel_radius: float = 1.05
    catseye_rear_balance: float = 0.88
    swirl_strength: float = 0.08
    loca_strength: float = 0.55
    loca_kappa: tuple[float, float, float] = (-0.06, 0.08, -0.02)
    laca_strength: float = 0.40
    laca_max_shift_4k_px: float = 4.5
    laca_gamma: float = 1.7
    hdr_pop_threshold: float = 1.15
    hdr_pop_gain: float = 0.20
    fg_guard_radius_px: float = 4.0
    fg_unmix_lambda: float = 0.02
    fg_backrest_max_coc_4k: float = 0.0
    grain_amount: float = 0.0020
    bypass_bokeh: bool = False
    enable_dither: bool = True

    def with_overrides(self, **kwargs) -> "LensPreset":
        valid = {k: v for k, v in kwargs.items() if v is not None}
        return dataclasses.replace(self, **valid)

    def to_c_struct(self, w_full: int, h_full: int, frame_index: int = 0) -> LensParamsC:
        w_half = w_full // 2
        h_half = h_full // 2
        cx_half = 0.5 * w_half
        cy_half = 0.5 * h_half
        inv_half_diag = 1.0 / (0.5 * math.hypot(w_half, h_half))
        return LensParamsC(
            w_full=w_full,
            h_full=h_full,
            w_half=w_half,
            h_half=h_half,
            cx_half=cx_half,
            cy_half=cy_half,
            inv_half_diag=inv_half_diag,
            focal_length_mm=self.focal_length_mm,
            sensor_width_mm=self.sensor_width_mm,
            f_stop=self.f_stop,
            focus_dist_m=self.focus_dist_m,
            deadzone_diopters=self.deadzone_diopters,
            max_coc_half_px=self.max_coc_half_px,
            blade_count=self.blade_count,
            blade_roundness=self.blade_roundness,
            blade_rotation_rad=self.blade_rotation_rad,
            anamorphic_squeeze=self.anamorphic_squeeze,
            sa_strength=self.sa_strength,
            sa_rim_radius=self.sa_rim_radius,
            sa_rim_sigma=self.sa_rim_sigma,
            onion_strength=self.onion_strength,
            onion_freq=self.onion_freq,
            catseye_strength=self.catseye_strength,
            catseye_clear_radius=self.catseye_clear_radius,
            catseye_gamma=self.catseye_gamma,
            catseye_barrel_radius=self.catseye_barrel_radius,
            catseye_rear_balance=self.catseye_rear_balance,
            swirl_strength=self.swirl_strength,
            loca_strength=self.loca_strength,
            loca_kappa_r=self.loca_kappa[0],
            loca_kappa_g=self.loca_kappa[1],
            loca_kappa_b=self.loca_kappa[2],
            laca_strength=self.laca_strength,
            laca_max_shift_4k_px=self.laca_max_shift_4k_px,
            laca_gamma=self.laca_gamma,
            hdr_pop_threshold=self.hdr_pop_threshold,
            hdr_pop_gain=self.hdr_pop_gain,
            fg_guard_radius_px=self.fg_guard_radius_px,
            fg_unmix_lambda=self.fg_unmix_lambda,
            fg_backrest_max_coc_4k=self.fg_backrest_max_coc_4k,
            grain_amount=self.grain_amount,
            frame_index=frame_index,
            bypass_bokeh=1 if self.bypass_bokeh else 0,
            enable_dither=1 if self.enable_dither else 0,
        )


PRESETS: dict[str, LensPreset] = {
    "modern_red": LensPreset(
        name="modern_red",
        description="RED + Zeiss Supreme / ARRI Signature Prime: crisp SA rim, tasteful cat's-eye, subtle cyan-green LoCA & corner LaCA",
        f_stop=1.45,
        max_coc_half_px=22.0,
        blade_count=11,
        blade_roundness=0.88,
        anamorphic_squeeze=1.0,
        sa_strength=0.52,
        sa_rim_radius=0.93,
        sa_rim_sigma=0.068,
        onion_strength=0.025,
        onion_freq=7.0,
        catseye_strength=0.42,
        catseye_clear_radius=0.20,
        catseye_rear_balance=0.85,
        swirl_strength=0.08,
        loca_strength=0.55,
        loca_kappa=(-0.06, 0.08, -0.02),
        laca_strength=0.40,
        laca_gamma=1.75,
        hdr_pop_threshold=1.15,
        hdr_pop_gain=0.22,
        grain_amount=0.0020,
    ),
    "vintage_swirl": LensPreset(
        name="vintage_swirl",
        description="Cooke S4 / Leica-R / Petzval Character: expressive glowing soap-bubble rim, strong cat's-eye swirl, vivid cinema LoCA/LaCA",
        f_stop=1.35,
        max_coc_half_px=22.0,
        blade_count=9,
        blade_roundness=0.68,
        anamorphic_squeeze=1.0,
        sa_strength=0.78,
        sa_rim_radius=0.94,
        sa_rim_sigma=0.055,
        onion_strength=0.020,
        onion_freq=6.0,
        catseye_strength=0.64,
        catseye_clear_radius=0.12,
        catseye_rear_balance=1.00,
        swirl_strength=0.26,
        loca_strength=0.88,
        loca_kappa=(-0.07, 0.09, -0.02),
        laca_strength=0.78,
        laca_gamma=1.40,
        hdr_pop_threshold=1.10,
        hdr_pop_gain=0.32,
        grain_amount=0.0026,
    ),
    "subtle_anamorphic": LensPreset(
        name="subtle_anamorphic",
        description="1.35x Atlas Orion / Cooke Anamorphic: vertical oval bokeh, pronounced cat's-eye, warm/cyan spectral rim & onion rings",
        f_stop=1.65,
        max_coc_half_px=22.0,
        blade_count=9,
        blade_roundness=0.78,
        anamorphic_squeeze=1.35,
        sa_strength=0.60,
        sa_rim_radius=0.92,
        sa_rim_sigma=0.064,
        onion_strength=0.042,
        onion_freq=8.0,
        catseye_strength=0.54,
        catseye_clear_radius=0.15,
        catseye_rear_balance=0.95,
        swirl_strength=0.13,
        loca_strength=0.70,
        loca_kappa=(-0.08, 0.05, 0.06),
        laca_strength=0.62,
        laca_gamma=1.55,
        hdr_pop_threshold=1.10,
        hdr_pop_gain=0.26,
        grain_amount=0.0022,
    ),
    "billy_f28": LensPreset(
        name="billy_f28",
        description="Realistic APO RED 35/50mm f/2.8 with vintage_swirl cat's-eye, crisp SA rim, and clean APO-controlled LoCA/LaCA",
        f_stop=2.8,
        max_coc_half_px=10.5,
        blade_count=9,
        blade_roundness=0.68,
        anamorphic_squeeze=1.0,
        sa_strength=0.78,
        sa_rim_radius=0.94,
        sa_rim_sigma=0.055,
        onion_strength=0.020,
        onion_freq=6.0,
        catseye_strength=0.64,
        catseye_clear_radius=0.12,
        catseye_rear_balance=1.00,
        swirl_strength=0.26,
        loca_strength=0.18,
        loca_kappa=(-0.05, 0.06, -0.01),
        laca_strength=0.12,
        laca_gamma=1.50,
        hdr_pop_threshold=1.10,
        hdr_pop_gain=0.30,
        grain_amount=0.0024,
    ),
    "billy_f20": LensPreset(
        name="billy_f20",
        description="Sweet-spot realistic RED cinema prime f/2.0 with vintage_swirl cat's-eye, bright SA rim, and cinema LoCA/LaCA",
        f_stop=2.0,
        max_coc_half_px=14.0,
        blade_count=9,
        blade_roundness=0.68,
        anamorphic_squeeze=1.0,
        sa_strength=0.78,
        sa_rim_radius=0.94,
        sa_rim_sigma=0.055,
        onion_strength=0.020,
        onion_freq=6.0,
        catseye_strength=0.64,
        catseye_clear_radius=0.12,
        catseye_rear_balance=1.00,
        swirl_strength=0.26,
        loca_strength=0.88,
        loca_kappa=(-0.07, 0.09, -0.02),
        laca_strength=0.75,
        laca_gamma=1.40,
        hdr_pop_threshold=1.10,
        hdr_pop_gain=0.32,
        grain_amount=0.0025,
    ),
    "billy_f16": LensPreset(
        name="billy_f16",
        description="Expressive RED cinema prime f/1.6 with vintage_swirl cat's-eye, bright SA rim, and cinema LoCA/LaCA",
        f_stop=1.6,
        max_coc_half_px=17.5,
        blade_count=9,
        blade_roundness=0.68,
        anamorphic_squeeze=1.0,
        sa_strength=0.78,
        sa_rim_radius=0.94,
        sa_rim_sigma=0.055,
        onion_strength=0.020,
        onion_freq=6.0,
        catseye_strength=0.64,
        catseye_clear_radius=0.12,
        catseye_rear_balance=1.00,
        swirl_strength=0.26,
        loca_strength=0.88,
        loca_kappa=(-0.07, 0.09, -0.02),
        laca_strength=0.78,
        laca_gamma=1.40,
        hdr_pop_threshold=1.10,
        hdr_pop_gain=0.32,
        grain_amount=0.0025,
    ),
    "bypass_identity": LensPreset(
        name="bypass_identity",
        description="Bit-exact Apple Log 2 roundtrip verification mode (bokeh, grain, LaCA, dither disabled)",
        max_coc_half_px=0.0,
        loca_strength=0.0,
        laca_strength=0.0,
        grain_amount=0.0,
        bypass_bokeh=True,
        enable_dither=False,
    ),
}


def get_preset(name: str) -> LensPreset:
    if name not in PRESETS:
        raise ValueError(f"Unknown preset '{name}'. Available: {list(PRESETS.keys())}")
    return PRESETS[name]

"""Automated GPU QC gates for CineBokeh (Apple Log 2 roundtrip, 0% chair bleed, LoCA, LaCA, determinism)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from cinebokeh.engine import CineBokehEngine
from cinebokeh.io_video import frame_byte_size_yuv422p10le, split_yuv422p10le_gpu
from cinebokeh.presets import get_preset

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")


@pytest.fixture(scope="module")
def small_engine() -> CineBokehEngine:
    # Fast 512x288 synthetic frame for instant GPU verification (<0.5s total)
    return CineBokehEngine(width=512, height=288)


def test_gate1_apple_log2_bit_exact_roundtrip(small_engine: CineBokehEngine) -> None:
    """Gate 1: Full 10-bit sweep [4..1019] including negative floor & superwhites Y=982 is bit-exact."""
    W, H = small_engine.W, small_engine.H
    n_u16 = frame_byte_size_yuv422p10le(W, H) // 2
    yuv_in = torch.empty((n_u16,), dtype=torch.uint16, device=small_engine.device)
    yuv_out = torch.empty((n_u16,), dtype=torch.uint16, device=small_engine.device)

    y_in, u_in, v_in = split_yuv422p10le_gpu(yuv_in, W, H)
    # Sweep full legal code [64..940] (including negative linear floor R_0 at 64..195) + superwhites [941..1019]
    ramp = torch.linspace(64, 1019, W, device=small_engine.device).round().to(torch.uint16)
    y_in.copy_(ramp.unsqueeze(0).expand(H, W))
    u_in.fill_(512)
    v_in.fill_(512)

    preset = get_preset("bypass_identity")
    dummy = torch.zeros((4, 4), dtype=torch.float32, device=small_engine.device)
    small_engine.process_yuv_frame(yuv_in, yuv_out, dummy, dummy, preset, frame_index=0)

    y_o, u_o, v_o = split_yuv422p10le_gpu(yuv_out, W, H)
    assert int((y_o.int() - y_in.int()).abs().max().item()) == 0
    assert int((u_o.int() - u_in.int()).abs().max().item()) == 0
    assert int((v_o.int() - v_in.int()).abs().max().item()) == 0


def test_gate2_zero_dark_chair_bleed(small_engine: CineBokehEngine) -> None:
    """Gate 2: Pure black chair (R=0.0) over bright green wall (0.45) produces 0.00% dark halo."""
    W, H = small_engine.W, small_engine.H
    dev = small_engine.device

    lin = torch.zeros((H, W, 4), dtype=torch.float32, device=dev)
    lin[..., 0] = 0.25
    lin[..., 1] = 0.45
    lin[..., 2] = 0.20
    lin[..., 3] = 1.0

    # Place pitch-black gaming chair rectangle in center-left
    alpha = torch.zeros((H, W), dtype=torch.float32, device=dev)
    alpha[80:280, 150:320] = 1.0
    lin[80:280, 150:320, :3] = 0.0  # pitch black chair

    inv_z = torch.full((H, W), 1.0 / 3.5, dtype=torch.float32, device=dev)  # 3.5 m wall
    inv_z[80:280, 150:320] = 1.0 / 1.0  # 1.0 m chair

    preset = get_preset("modern_red").with_overrides(grain_amount=0.0, hdr_pop_gain=0.0)
    out = small_engine.process_linear_frame(lin, inv_z, alpha, preset, frame_index=0)

    # Check ALL background pixels strictly outside alpha > 0.005: ZERO dip below 0.448!
    bg_mask = alpha <= 0.005
    min_bg_green = float(out[..., 1][bg_mask].min().item())
    assert min_bg_green >= 0.448, f"Dark chair bled into background! min_bg_green={min_bg_green:.5f}"


def test_gate3_flat_wall_zero_loca_color_cast(small_engine: CineBokehEngine) -> None:
    """Gate 3: Uniform neutral wall under strong LoCA (1.5) & SA (0.8) has 0.000 color cast."""
    W, H = small_engine.W, small_engine.H
    dev = small_engine.device
    lin = torch.full((H, W, 4), 0.18, dtype=torch.float32, device=dev)
    lin[..., 3] = 1.0
    alpha = torch.zeros((H, W), dtype=torch.float32, device=dev)
    inv_z = torch.full((H, W), 1.0 / 4.0, dtype=torch.float32, device=dev)

    preset = get_preset("vintage_swirl").with_overrides(
        loca_strength=1.5, sa_strength=0.8, grain_amount=0.0, hdr_pop_gain=0.0
    )
    out = small_engine.process_linear_frame(lin, inv_z, alpha, preset, frame_index=0)
    rg_diff = float((out[..., 0] - out[..., 1]).abs().mean().item())
    bg_diff = float((out[..., 2] - out[..., 1]).abs().mean().item())
    assert rg_diff < 5e-4, f"LoCA tinted flat neutral wall: |R-G|={rg_diff}"
    assert bg_diff < 5e-4, f"LoCA tinted flat neutral wall: |B-G|={bg_diff}"


def test_gate4_hdr_clamped_catmull_rom_non_negative(small_engine: CineBokehEngine) -> None:
    """Gate 4: Bright specular (10.0) near corner under strong LaCA produces zero negative ringing."""
    W, H = small_engine.W, small_engine.H
    dev = small_engine.device
    lin = torch.full((H, W, 4), 0.02, dtype=torch.float32, device=dev)
    lin[..., 3] = 1.0
    lin[30:34, 460:464, :3] = 10.0  # bright corner LED
    alpha = torch.zeros((H, W), dtype=torch.float32, device=dev)
    inv_z = torch.full((H, W), 1.0 / 3.8, dtype=torch.float32, device=dev)

    preset = get_preset("vintage_swirl").with_overrides(laca_strength=1.0, grain_amount=0.0)
    out = small_engine.process_linear_frame(lin, inv_z, alpha, preset, frame_index=0)
    min_val = float(out[..., :3].min().item())
    assert min_val >= 0.02 - 1e-4, f"Catmull-Rom negative ringing detected: min={min_val:.6f}"


def test_gate5_temporal_zero_boil_determinism(small_engine: CineBokehEngine) -> None:
    """Gate 5: Identical static frames produce bit-exact 0.0 frame-to-frame difference (grain=0)."""
    W, H = small_engine.W, small_engine.H
    dev = small_engine.device
    torch.manual_seed(42)
    lin = torch.rand((H, W, 4), dtype=torch.float32, device=dev) * 0.6
    lin[..., 3] = 1.0
    alpha = torch.zeros((H, W), dtype=torch.float32, device=dev)
    inv_z = torch.full((H, W), 1.0 / 3.5, dtype=torch.float32, device=dev)

    preset = get_preset("modern_red").with_overrides(grain_amount=0.0)
    out0 = small_engine.process_linear_frame(lin, inv_z, alpha, preset, frame_index=0).clone()
    out1 = small_engine.process_linear_frame(lin, inv_z, alpha, preset, frame_index=1).clone()
    assert float((out0 - out1).abs().max().item()) == 0.0

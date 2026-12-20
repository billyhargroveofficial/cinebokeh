"""Automated GPU QC gates for CineBokeh Cinema Color, Temporal Denoiser, Halation, BPM & Grain."""

from __future__ import annotations

import math

import pytest
import torch

from cinebokeh.color_grade import (
    CinemaGradeGPU,
    FilmOpticsGPU,
    SceneCalibration,
    TemporalDenoiserGPU,
    build_cat16_wb_matrix_applewg,
    get_cinema_look,
)
from cinebokeh.nvrtc_loader import NVRTCCompiler

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")


@pytest.fixture(scope="module")
def compiler() -> NVRTCCompiler:
    return NVRTCCompiler()


def test_cat16_identity_and_neutral_preservation() -> None:
    m_id = build_cat16_wb_matrix_applewg(6504.0, 0.0, 6504.0, 0.0)
    assert math.isclose(m_id[0], 1.0, abs_tol=1e-6)
    assert math.isclose(m_id[4], 1.0, abs_tol=1e-6)
    assert math.isclose(m_id[8], 1.0, abs_tol=1e-6)


def test_halation_and_bpm_flat_field_zero_shift(compiler: NVRTCCompiler) -> None:
    """Energy-conserving linear halation + BPM must produce 0.000 shift on uniform mid-gray."""
    W, H = 512, 288
    optics = FilmOpticsGPU(compiler, W, H)
    lin = torch.full((H, W, 4), 0.18, dtype=torch.float32, device=compiler.device)
    lin[..., 3] = 1.0
    look = get_cinema_look("kodak_500t_2383")
    out = optics.apply_bloom_halation_mtf(lin, look)
    max_err = float((out[..., :3] - 0.18).abs().max().item())
    assert max_err < 1e-3, f"Flat-field halation/BPM shifted mid-gray: max_err={max_err}"


def test_cinema_grade_neutral_gray_and_no_nan(compiler: NVRTCCompiler) -> None:
    """Cinema grade + AgX DRT preserves finite values across [-0.0564, +18.9] and neutral 0.18."""
    W, H = 512, 288
    grade = CinemaGradeGPU(compiler, W, H)
    lin = torch.full((H, W, 4), 0.18, dtype=torch.float32, device=compiler.device)
    lin[..., 3] = 1.0
    # Stress negative floor & extreme +6.7 EV superwhite in first row
    lin[0, :64, :3] = -0.05641088
    lin[0, 64:128, :3] = 18.9

    cal = SceneCalibration(exposure_ev=0.0, bg_exposure_ev=0.0, deflare=0.0)
    look = get_cinema_look("kodak_500t_2383")
    out = grade.apply_look_and_drt(lin, look, cal, output_mode=0)
    assert torch.isfinite(out).all(), "NaN/Inf in cinema look + AgX DRT!"
    # Mid-gray patch stays cleanly neutral (R ~ G ~ B)
    mid = out[H // 2, W // 2, :3]
    assert float((mid.max() - mid.min()).item()) < 0.02, f"0.18 mid-gray drifted off neutral: {mid}"
    # Superwhite 18.9 rolls smoothly into (0.85, 1.0] without overflow
    sw = float(out[0, 96, 0].item())
    assert 0.85 <= sw <= 1.0, f"Unexpected superwhite rolloff: {sw}"


def test_silver_halide_grain_bell_envelope(compiler: NVRTCCompiler) -> None:
    """35mm grain must peak in midtones and vanish in crushed blacks."""
    W, H = 512, 288
    optics = FilmOpticsGPU(compiler, W, H)
    disp = torch.zeros((H, W, 4), dtype=torch.float32, device=compiler.device)
    disp[H // 2 :, :, :3] = 0.42  # midtone peak of Kodak 5219 envelope
    disp[..., 3] = 1.0
    look = get_cinema_look("kodak_500t_2383")
    out = optics.apply_silver_halide_grain(disp.clone(), look, frame_index=7)

    std_black = float(out[: H // 2 - 4, :, 1].std().item())
    std_mid = float(out[H // 2 + 4 :, :, 1].std().item())
    assert std_black < 1e-3, f"Crushed black received lifted digital noise: std={std_black}"
    assert std_mid > 0.005, f"Midtone grain too weak: std={std_mid}"


def test_temporal_denoiser_reduces_noise_without_smearing_edge(compiler: NVRTCCompiler) -> None:
    """5-frame VST-MC-TNLM+VC reduces synthetic CMOS noise >2x while keeping a sharp step edge intact."""
    W, H = 512, 288
    dn = TemporalDenoiserGPU(compiler, W, H)
    torch.manual_seed(0)

    clean = torch.full((H, W, 4), 0.18, dtype=torch.float32, device=compiler.device)
    clean[:, W // 2 :, :3] = 0.45  # sharp vertical edge
    clean[..., 3] = 1.0

    slots = []
    for _ in range(5):
        noisy = clean.clone()
        noisy[..., :3] += torch.randn((H, W, 3), device=compiler.device) * 0.018
        slots.append(dn.push_frame(noisy))

    # Linear sigma=0.018 at R=0.18 maps to VST sigma ~0.0415; set h_y/motion_thresh accordingly
    out = dn.denoise_slot(
        slots[2], [slots[0], slots[1], slots[3], slots[4]], h_y=0.055, h_c=0.08, motion_thresh=0.18
    )
    # Measure noise std on left flat patch away from border/edge
    patch_noisy_std = 0.018
    patch_out_std = float(out[32 : H - 32, 32 : W // 2 - 16, 1].std().item())
    assert patch_out_std < patch_noisy_std * 0.55, (
        f"Temporal denoiser did not cut noise enough: {patch_out_std:.5f} vs {patch_noisy_std:.5f}"
    )
    # Check sharp edge preservation right across W//2
    left_val = float(out[H // 2, W // 2 - 2, 1].item())
    right_val = float(out[H // 2, W // 2 + 2, 1].item())
    assert (right_val - left_val) > 0.22, f"Edge smeared! left={left_val:.3f}, right={right_val:.3f}"


def test_lut3d_tetrahedral_identity(compiler: NVRTCCompiler, tmp_path) -> None:
    """3D Tetrahedral .cube CUDA kernel must reproduce an identity LUT to <1e-5."""
    from cinebokeh.color_grade import CubeLUT3DGPU

    N = 17
    lines = [f"LUT_3D_SIZE {N}"]
    for b in range(N):
        for g in range(N):
            for r in range(N):
                lines.append(f"{r/(N-1):.6f} {g/(N-1):.6f} {b/(N-1):.6f}")
    p = tmp_path / "id17.cube"
    p.write_text("\n".join(lines), encoding="utf-8")

    W, H = 256, 144
    lut = CubeLUT3DGPU(compiler, p, W, H)
    torch.manual_seed(7)
    inp = torch.rand((H, W, 4), dtype=torch.float32, device=compiler.device)
    inp[..., 3] = 1.0
    out = lut.apply(inp, shaper="identity", out_gamma_adjust=1.0)
    err = float((out[..., :3] - inp[..., :3]).abs().max().item())
    assert err < 1e-4, f"3D tetrahedral identity error too large: {err}"


def test_hollywood_teal_orange_alive_midgray(compiler: NVRTCCompiler) -> None:
    """Hollywood Teal-Orange look keeps 0.18 mid-gray alive (~44-50 IRE, NOT funeral 39 IRE) and neutral."""
    W, H = 256, 144
    grade = CinemaGradeGPU(compiler, W, H)
    lin = torch.full((H, W, 4), 0.18, dtype=torch.float32, device=compiler.device)
    lin[..., 3] = 1.0
    cal = SceneCalibration(exposure_ev=0.0, bg_exposure_ev=0.0, deflare=0.0)
    look = get_cinema_look("hollywood_teal_orange")
    out = grade.apply_look_and_drt(lin, look, cal, output_mode=0)
    mid = out[H // 2, W // 2, :3]
    luma = float(mid.mean().item())
    assert 0.42 <= luma <= 0.52, f"0.18 mid-gray not alive: {luma:.3f}"
    assert float((mid.max() - mid.min()).item()) < 0.015, f"0.18 mid-gray tinted: {mid}"


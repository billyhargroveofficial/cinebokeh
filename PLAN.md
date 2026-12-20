# CineBokeh Engineering Plan & Verification Gates

## Goal
Replace slow, halo-prone, flat-looking post-production depth blur in NLEs with a **zero-disk, VRAM-streaming 4K 10-bit Apple Log 2 physically-based cinema bokeh engine** running natively on NVIDIA GPUs (tested on RTX 3080 Ti 12 GB, Windows, zero MSVC / zero `nvcc` required).

## Architecture Overview
```
4K 10-bit yuv422p10le (Apple Log 2, tv, bt2020nc)
  │  [FFmpeg raw pipe — zero swscale, preserves Y superwhites up to 1019]
  ▼
Pass 1 (CUDA strict FP32): yuv422p10le → Linear Float32 AppleWG (R_0 = -0.05641088 preserved)
  │                                    └─► GPU sRGB proxy (720p/1080p) → Depth Pro 2-B + MatAnyone-E
  ▼
Pass 2 (CUDA): Ironclad 0.00% FG/BG Separation
  ├─ Separable guard dilation M_occ (3–5 px) → live FG weight = 0.0 in BG buffer
  ├─ Dual-mode disocclusion fill: Tripod Clean-Plate OR Single-Frame 7-level Pull-Push
  ├─ Hair Color Unmixing (Germer ICPR 2020) on 0.005 < α < 0.995
  └─ [1,3,3,1]/8 tent downsample → 1080p BG + signed thin-lens CoC + soft HDR pop
  ▼
Pass 3 (CUDA __shared__ memory half4): Exact Pixel-Grid Physical RED Cinema Bokeh @ 1080p
  ├─ Curved N-blade iris + two-circle cat's-eye optical vignetting
  ├─ Source-anchored Petzval corner swirl (non-folding)
  ├─ Overcorrected spherical aberration rim + subtle onion rings
  ├─ Independent per-channel Longitudinal CA (LoCA, zero flat-wall color cast)
  └─ C1-continuous BG-internal depth occlusion gate
  ▼
Pass 4 (CUDA strict FP32): Native 4K Composite & Re-Encode
  ├─ Clamped 16-tap Catmull-Rom 4K upsample + radial Lateral CA (LaCA)
  ├─ CoC-proportional PCG32 linear sensor grain restoration
  ├─ Linear OVER composite with razor-sharp unmixed 4K foreground
  └─ Exact Apple Log 2 OETF + TPDF dither → yuv422p10le → ProRes 422 HQ + QuickTime `logs` atom
```

## Progressive Verification & Testing Cadence
1. **Stage 0 — Automated GPU Unit Gates (`pytest`):**
   - Bit-exact Apple Log 2 roundtrip (`max_err == 0` codes on Y/U/V, superwhite `Y=982` preserved, negative floor `R_0` preserved).
   - 0.00% Dark-Chair Bleed Stress Test (pure black FG against `0.45` green wall → zero dark halo pixels).
   - Flat-Wall 0.000 LoCA Color-Cast Gate (`|R - G| < 1e-5` under `loca_strength = 1.5`).
   - HDR Clamped-Catmull-Rom Non-Negativity Gate (zero black ringing around `10.0` specular impulse).
   - Temporal Zero-Boil Determinism Gate (`max_diff == 0.0` across identical static frames).
2. **Stage 1 — Single Native 4K 10-bit Frame (`Clip #07`, Frame `#100`):**
   - Render 3 lens presets (`modern_red`, `vintage_swirl`, `subtle_anamorphic`).
   - Inspect 200% QC crops: black gaming chair edge (0% dark halo), hair strands (0% green fringe, 0% clipped wisps), Christmas tree fairy-light bokeh discs (glowing rim, cat's-eye, subtle LoCA/LaCA).
3. **Stage 2 — 25-Frame Sequence (1 Second @ 25 fps, `Clip #07` F#90..114):**
   - Measure live streaming FPS, peak VRAM (`<= 10.5 GB`), temporal stability, zero edge chatter.
4. **Stage 3 — 5-Second 4K Clip (125 Frames, `Clip #07` F#50..174):**
   - Full streaming ProRes 422 HQ (`apch`, `colr` 2/2/9, `logs` Apple Log 2 atom) + Telegram H.264 split preview for DaVinci Resolve CST & Dehancer Pro verification.
5. **Stage 4 — Full Edited Timeline (`batch-edl`, 66 Segments / 15,589 Frames):**
   - Resumable segment-by-segment streaming with bit-exact temporal resets at every jump cut.

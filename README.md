# CineBokeh

**Zero-disk, VRAM-streaming 4K 10-bit Apple Log 2 physically-based cinema bokeh engine in clean-room CUDA C++ (NVRTC) + PyTorch.**

`cinebokeh` replaces slow, flat, halo-prone NLE depth-blur effects with a deterministic, physically-based optical bokeh renderer executed directly inside GPU VRAM on NVIDIA GPUs (no `nvcc`, no Visual Studio / MSVC, and no intermediate PNG sequences required).

## Key Features
- **Zero-MSVC / Zero-`nvcc` Native CUDA C++ Kernels:** Compiles `.cu` shaders directly to native GPU CUBIN at runtime using PyTorch's bundled NVRTC + CUDA Driver API (`ctypes`), executing **zero-copy** directly on `torch.Tensor.data_ptr()`.
- **Scene-Referred Linear Float32 `Apple Wide Gamut` (`Apple Log 2`):** Bit-exact `yuv422p10le` (`tv`, `bt2020nc`) pipeline preserving negative shadow floor ($R_0 = -0.05641088$) and superwhite speculars (`Y > 940`), outputting ProRes 422 HQ (`apch`) with exact QuickTime `colr` (`2/2/9`) and `logs` (`com.apple.apple-wide-gamut.apple-log`) atoms for 0.00% color-shift grading in DaVinci Resolve.
- **Ironclad 0.00% Foreground/Background Separation:** Guard-dilated foreground exclusion (`3–5 px`), dual-mode disocclusion fill (static-camera gain-matched Clean-Plate OR single-frame 7-level `[1,3,3,1]/8` Pull-Push pyramid), and Germer (ICPR 2020) hair color unmixing eliminate dark boundary halos completely.
- **Authentic Cinema Lens Optics:**
  - Curved $N$-blade iris (`7–11` blades) with physical near/far $180^\circ$ inversion
  - Two-circle **cat's-eye** optical vignetting toward frame corners
  - Source-anchored **Petzval corner swirl** (bounded, non-folding)
  - Overcorrected **spherical aberration bright rim** + subtle aspheric **onion rings**
  - Tunable **Longitudinal Chromatic Aberration (LoCA)** with independent per-channel weight normalization (zero flat-wall tint) and **Lateral Chromatic Aberration (LaCA)** fused into clamped 16-tap Catmull-Rom 4K upsampling
  - CoC-proportional **sensor grain restoration** on blurred background
- **Built-in Lens Presets:** `modern_red`, `vintage_swirl`, `subtle_anamorphic`.

## Installation

```bash
pip install -e .
```

Optional neural backends (installed separately — see `THIRD_PARTY_NOTICES.md` for upstream non-commercial research licenses):

```bash
# Apple Depth Pro 2 (metric video depth)
pip install --no-deps git+https://github.com/apple-aiml-research/ml-depth-pro-2.git@aa389cbb0b74341664ed663a0966c859905cd6c0

# MatAnyone-E (hair-safe streaming foreground matting, pure Python — zero MSVC)
pip install hydra-core omegaconf tqdm requests
git clone https://github.com/Shuyun-Wang/MatAnyone-E.git
# Add MatAnyone-E to site-packages via a .pth file (avoids upstream hatchling duplicate force-include bug)
```

## Quickstart

```bash
# 1. Verify bit-exact 10-bit Apple Log 2 roundtrip & optical QC gates
pytest -v

# 2. Single 4K frame test across presets + 200% QC crops
cinebokeh frame input.mov --start 49.96 --preset modern_red --out frame_red.mov --qc-dir qc_out

# 3. Video clip streaming (zero intermediate disk frames)
cinebokeh video input.mov --start 47.96 --frames 125 --preset modern_red --out clip_5s.mov

# 4. Batch process edited jump-cut timeline (resumable, per-cut cache resets)
cinebokeh batch-edl input.mov edit_plan_tight.json --preset modern_red --out-dir rendered_cuts
```

## License
`cinebokeh` is released under the [MIT License](LICENSE). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for optional third-party backend licenses.

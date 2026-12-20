# Third-Party Notices & License Boundary

`cinebokeh` itself (all Python code, CUDA C++ `.cu` kernels, color transforms, and tests in this repository) is licensed under the **MIT License** (`LICENSE`).

No third-party model weights or non-MIT source files are vendored in this repository. External neural backends are installed optionally by the end user and remain subject to their respective upstream licenses:

## Optional External Backends (User-Installed)

1. **Apple Depth Pro 2 (`ml-depth-pro-2`)**
   - Repository: `https://github.com/apple-aiml-research/ml-depth-pro-2`
   - Code License: Apple Sample Code License (`LICENSE`)
   - Model Weights License: **Apple Machine Learning Research Model License Agreement (`LICENSE_MODEL`) — Non-Commercial Research Purposes Only**, with upstream `DINOv3` (Meta) and `timm` (Apache-2.0) dependencies.
   - Notice: *"Apple Machine Learning Research Model is licensed under the Apple Machine Learning Research Model License Agreement."*
   - Commercial users should substitute a commercially licensed `DepthBackend` (e.g., Apache-2.0 depth models) via `cinebokeh.depth.DepthBackend`.

2. **MatAnyone-E (`Shuyun-Wang/MatAnyone-E`)**
   - Repository: `https://github.com/Shuyun-Wang/MatAnyone-E`
   - License: **NTU S-Lab License 1.0 (Non-Commercial Research Use)**.
   - Commercial users should substitute an MIT/Apache-2.0 `MatteBackend` (e.g., `BiRefNet_HR-matting`, MIT) via `cinebokeh.matting.MatteBackend`.

## Published Standards & Clean-Room Optical Physics Grounding

All CUDA C++ kernels in `src/cinebokeh/cuda/` are clean-room implementations derived from published academic literature and public color-science standards:
- **Apple Log / Apple Log 2 OETF/EOTF Constants:** Apple Log Profile Specification / ASWF OpenColorIO (`Apache-2.0`).
- **Optical Bokeh Physics:** Potmesil & Chakravarty (SIGGRAPH 1981), H. H. Nasse (*Depth of Field and Bokeh*, Carl Zeiss AG, 2010), Wadhwa et al. (SIGGRAPH 2018), Abadie (*A Life of a Bokeh*, SIGGRAPH 2018), Peng et al. (*BokehMe*, CVPR 2022), Sheng et al. (*Dr.Bokeh*, CVPR 2024).
- **Disocclusion & Hair Color Unmixing:** Gortler et al. (SIGGRAPH 1996, Pull-Push), Germer et al. (*Fast Multi-Level Foreground Estimation*, ICPR 2020).

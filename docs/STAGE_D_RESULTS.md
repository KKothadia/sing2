# Stage D — Results & Honest Research Assessment

All quantitative results below are from [stage_d_audit_results.json](file:///C:/Users/Khushi/Desktop/My%20Projects/sing2/results/stage_d_audit_results.json) (5 paired seeds, 95% Student's $t$ confidence intervals). All 18 validation tests (`tests/test_physics.py`, `tests/test_gradients.py`, `tests/test_stage_b_validation.py`, `tests/test_stage_d1_variational.py`) pass.

---

## 1. Task 2 Results: Independent `DOPRI5` GT & Model Mismatch (`28×28`, $M=0.5$)

### Forward GT Discrepancy (`Stage C RK4` vs. `DOPRI5`)
- `RK4` vs. `DOPRI5-point`: **31.716 dB PSNR** (`0.96540` SSIM)
- `RK4` vs. `DOPRI5-3x3SS` (finite pixel aperture): **28.726 dB PSNR**
- `RK4` vs. `DOPRI5-redshift` ($g^3$ physical mismatch): **18.813 dB PSNR**

### Inverse Reconstruction Quality (Mean ± Std [95% CI Half-Width])

| GT Regime | Variant | PSNR (dB) ↑ | SSIM ↑ | 3D MSE ↓ | 3D IoU ↑ | Time (s) | Paired $\Delta$PSNR / $\Delta$IoU vs. `erf` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`dopri5_point`** | `uncorrected_erf` | **36.54 ± 0.55** [0.68] | **0.9815 ± 0.0009** | **0.00046** | 0.9337 ± 0.0051 | 64.6 | Baseline |
| **`dopri5_point`** | `stage_c_full` | 36.25 ± 0.53 [0.66] | 0.9813 ± 0.0008 | 0.00047 | **0.9338 ± 0.0053** | 56.4 | `-0.29 ± 0.61` (n.s.) / `+0.0001 ± 0.0050` (n.s.) |
| **`dopri5_point`** | `sachs_ewa_jacobi` | 29.41 ± 0.24 [0.30] | 0.9499 ± 0.0014 | 0.00138 | 0.8688 ± 0.0067 | 127.6 | `-7.13 ± 0.56` (*) / `-0.0649 ± 0.0093` (*) |
| **`dopri5_3x3ss`** | `uncorrected_erf` | 30.27 ± 0.54 [0.67] | 0.9621 ± 0.0035 | 0.00160 | 0.8104 ± 0.0120 | 54.2 | Baseline |
| **`dopri5_3x3ss`** | `stage_c_full` | 30.32 ± 0.46 [0.58] | 0.9628 ± 0.0028 | 0.00164 | 0.8047 ± 0.0140 | 55.8 | `+0.05 ± 0.19` (n.s.) / `-0.0058 ± 0.0084` (n.s.) |
| **`dopri5_3x3ss`** | **`sachs_ewa_jacobi`** | **33.39 ± 0.24** [0.29] | **0.9770 ± 0.0014** | **0.00139** | **0.8797 ± 0.0042** | 129.0 | **`+3.12 ± 0.50`** ($t=17.2$*) / **`+0.0692 ± 0.0137`** ($t=14.0$*) |
| **`dopri5_redshift`** | `uncorrected_erf` | **39.48 ± 0.48** [0.60] | **0.9803 ± 0.0008** | **0.00098** | **0.9207 ± 0.0091** | 57.6 | Baseline |
| **`dopri5_redshift`** | `stage_c_full` | 39.10 ± 0.66 [0.81] | 0.9798 ± 0.0009 | 0.00100 | 0.9202 ± 0.0069 | 57.1 | `-0.38 ± 0.63` (n.s.) / `-0.0004 ± 0.0151` (n.s.) |
| **`dopri5_redshift`** | `sachs_ewa_jacobi` | 32.75 ± 0.14 [0.17] | 0.9500 ± 0.0010 | 0.00167 | 0.8548 ± 0.0047 | 129.5 | `-6.73 ± 0.50` (*) / `-0.0658 ± 0.0075` (*) |

*(\* = statistically significant at $p < 0.05$; n.s. = 95% CI spans zero.)*

---

## 2. Tasks 3 & 4 Results: Contribution Isolation (`36×36`, `thick_tilted_torus`, 5 Paired Seeds)

### Strong Curvature, Standard Step Budget (`M=0.85`, `step_coeff=0.065`)
| Variant | PSNR (dB) | SSIM | 3D MSE | 3D IoU | Time (s) | Paired $\Delta$PSNR [95% CI] | Paired $\Delta$IoU [95% CI] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `uncorrected_erf` | 31.91 ± 0.32 | 0.9707 | 0.00064 | 0.9096 ± 0.0079 | 56.5 | — | — |
| `uncorrected_gl2` | 31.91 ± 0.18 | 0.9707 | 0.00063 | 0.9109 ± 0.0106 | 51.3 | `+0.001 ± 0.201` (n.s.) | `+0.0013 ± 0.0071` (n.s.) |
| `osculating_gl2` | 31.90 ± 0.23 | 0.9707 | 0.00063 | **0.9112 ± 0.0113** | 51.3 | `-0.010 ± 0.269` (n.s.) | `+0.0016 ± 0.0085` (n.s.) |
| `osculating_gl3` | 31.90 ± 0.27 | 0.9707 | 0.00064 | 0.9091 ± 0.0145 | 75.9 | `-0.007 ± 0.187` (n.s.) | `-0.0005 ± 0.0089` (n.s.) |
| `stage_c_no_det` | 31.84 ± 0.24 | 0.9706 | **0.00062** | 0.9095 ± 0.0113 | 55.5 | `-0.066 ± 0.250` (n.s.) | `-0.0000 ± 0.0062` (n.s.) |
| `stage_c_full` | **31.91 ± 0.16** | **0.9709** | 0.00063 | 0.9077 ± 0.0085 | 55.7 | `+0.001 ± 0.217` (n.s.) | `-0.0019 ± 0.0082` (n.s.) |
| `sachs_ewa_jacobi` | 31.12 ± 0.17 | 0.9628 | 0.00085 | 0.8956 ± 0.0088 | 123.7 | `-0.790 ± 0.505` (*) | `-0.0140 ± 0.0051` (*) |

### Moderate Curvature, Coarse Step Budget (`M=0.50`, `step_coeff=0.14`)
| Variant | PSNR (dB) | SSIM | 3D MSE | 3D IoU | Time (s) | Paired $\Delta$PSNR [95% CI] | Paired $\Delta$IoU [95% CI] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `uncorrected_erf` | 28.19 ± 0.39 | 0.9348 | 0.00133 | 0.8735 ± 0.0201 | 26.2 | — | — |
| `uncorrected_gl2` | 28.23 ± 0.47 | 0.9349 | **0.00130** | 0.8717 ± 0.0233 | 25.0 | `+0.039 ± 0.101` (n.s.) | `-0.0018 ± 0.0077` (n.s.) |
| `osculating_gl2` | 28.25 ± 0.56 | 0.9350 | 0.00135 | 0.8694 ± 0.0267 | 25.9 | `+0.062 ± 0.222` (n.s.) | `-0.0041 ± 0.0132` (n.s.) |
| `osculating_gl3` | 28.22 ± 0.50 | 0.9347 | 0.00137 | 0.8727 ± 0.0276 | 37.8 | `+0.029 ± 0.165` (n.s.) | `-0.0008 ± 0.0113` (n.s.) |
| `stage_c_no_det` | **28.29 ± 0.60** | 0.9351 | 0.00139 | 0.8644 ± 0.0248 | 47.1 | `+0.099 ± 0.257` (n.s.) | `-0.0091 ± 0.0070` (*) |
| `stage_c_full` | 28.27 ± 0.51 | **0.9352** | 0.00138 | 0.8652 ± 0.0274 | 79.1 | `+0.081 ± 0.157` (n.s.) | `-0.0083 ± 0.0094` (n.s.) |
| `sachs_ewa_jacobi` | 27.68 ± 0.06 | 0.9252 | **0.00090** | **0.8902 ± 0.0144** | 111.0 | `-0.507 ± 0.475` (*) | `+0.0167 ± 0.0199` (n.s.) |

### Strong Curvature, Coarse Step Budget (`M=0.85`, `step_coeff=0.14`)
| Variant | PSNR (dB) | SSIM | 3D MSE | 3D IoU | Time (s) | Paired $\Delta$PSNR [95% CI] | Paired $\Delta$IoU [95% CI] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `uncorrected_erf` | 31.90 ± 0.15 | 0.9708 | 0.00066 | 0.9082 ± 0.0128 | 24.6 | — | — |
| `uncorrected_gl2` | 31.77 ± 0.23 | 0.9703 | 0.00067 | 0.9084 ± 0.0111 | 25.3 | `-0.133 ± 0.146` (n.s.) | `+0.0003 ± 0.0104` (n.s.) |
| `osculating_gl2` | 31.82 ± 0.25 | 0.9704 | 0.00064 | 0.9083 ± 0.0107 | 23.8 | `-0.086 ± 0.194` (n.s.) | `+0.0001 ± 0.0106` (n.s.) |
| `osculating_gl3` | 31.79 ± 0.20 | 0.9704 | 0.00065 | 0.9085 ± 0.0098 | 35.3 | `-0.118 ± 0.090` (*) | `+0.0004 ± 0.0095` (n.s.) |
| `stage_c_no_det` | **31.92 ± 0.19** | 0.9707 | 0.00059 | **0.9119 ± 0.0082** | 44.4 | `+0.013 ± 0.163` (n.s.) | `+0.0037 ± 0.0115` (n.s.) |
| `stage_c_full` | **31.92 ± 0.25** | **0.9709** | **0.00058** | 0.9097 ± 0.0050 | 40.6 | `+0.013 ± 0.242` (n.s.) | `+0.0015 ± 0.0108` (n.s.) |
| `sachs_ewa_jacobi` | 30.06 ± 0.17 | 0.9590 | 0.00088 | 0.8914 ± 0.0121 | 101.4 | `-1.849 ± 0.230` (*) | `-0.0168 ± 0.0092` (*) |

---

## 3. Honest Research Assessment (Task 5)

### 1. Which parts of the method are mathematically justified?
- **Validated & Sound:**
  - The Schwarzschild Cartesian null-geodesic solver, differentiable PyTorch RK4 integrator with smooth horizon absorption and event-based termination, and the full $6\times 6$ variational ODE + $2\times 2$ Sachs Jacobi map $\mathbf{D}(\lambda)$ (`src/audit/variational.py`).
  - The curved-ray 3D Gaussian representation (`GaussianScene`) with closed-form `erf` chord integration, which robustly recovers 3D geometry and mass $M$ under strong gravitational lensing.
  - The **2D Sachs-Jacobi EWA beam convolution** ($\boldsymbol{\Sigma}_{\text{eff}} = \boldsymbol{\Sigma}_k + \mathbf{E}(\mathbf{D}\boldsymbol{\Sigma}_{\text{pix}}\mathbf{D}^T)\mathbf{E}^T$), which correctly models finite-aperture ray-bundle shear and matches Monte Carlo pixel-cone integrals.
- **Not Mathematically Justified (in Stage C `main`):**
  - Stage C's single-step local `tidal_J` ($\mathbf{I} + \frac{1}{2} h^2 \mathbf{A}_{xv}$) resets every step (`1.010×` anisotropy vs. `7.969×` real accumulated anisotropy), omits $\mathbf{A}_{vv}$, warps 3D world-space offsets longitudinally, and applies an unphysical $|\det \mathbf{J}|^{-1/2}$ multiplier to 1D point-sampled density integration.

### 2. Which experimental claims are supported?
- **Strongly Supported:**
  - **Curved-ray 3DGS vs. Straight-ray 3DGS:** +10 to +18 dB PSNR and +0.40 to +0.70 3D IoU across all geometries, resolutions, view counts, curvature strengths, and noise levels.
  - **Curved-ray 3DGS vs. Curved NeuralField (`FourierMLP`):** +0.10 to +0.21 higher **3D volumetric IoU** (`0.80–0.92` vs. `0.59–0.75`) and up to 10× lower 3D Density MSE, even when 2D PSNR is comparable.
  - **Independent `DOPRI5` generalization:** Reconstruction holds up cleanly (`36.5 dB` PSNR / `0.934` IoU3D) when trained on observations generated by an independent 5th-order Dormand-Prince + cubic-Hermite 3-pt GL solver, and handles $g^3$ gravitational-redshift mismatch without losing 3D structure (`0.921` IoU3D).
  - **Accumulated Sachs-Jacobi EWA on finite-aperture observations (`dopri5_3x3ss`):** **`+3.12 ± 0.50 dB` PSNR ($t=17.18$)** and **`+0.0692 ± 0.0137` 3D IoU ($t=14.00$)** over `uncorrected_erf`.
- **NOT Supported:**
  - Any claim that **Stage C's local Jacobian / det weighting / osculating arc** improves reconstruction accuracy on point-sampled data (`stage_c_full` paired $\Delta$PSNR is `+0.001±0.217 dB` at `M=0.85, step=0.065` and `+0.081±0.157 dB` at `M=0.50, coarse=0.14`—statistically indistinguishable from noise).

### 3. Does the Jacobian correction constitute a meaningful contribution?
- **Stage C's local `tidal_J` + `|det J|^-1/2`:** **No.** It is both mathematically incomplete (resetting every step, omitting $\mathbf{A}_{vv}$) and empirically null across every paired-seed test.
- **The Stage D accumulated $2\times 2$ Sachs-Jacobi EWA formulation:** **Yes—conditionally.** When observations represent realistic finite-aperture pixels (`3×3` supersampled or radio-interferometric/telescope beams, where ray bundles shear by `~8×`), propagating the true $2\times 2$ Sachs Jacobi map $\mathbf{D}(\lambda)$ yields a statistically significant **+3.12 dB PSNR and +6.9% 3D IoU** improvement. Conversely, when training data consists of zero-width point-sampled rays, EWA beam convolution hurts (`-7.13 dB`) because the observations lack beam smoothing.

### 4. What must change before conference submission?
1. **Replace Stage C's local `tidal_J` in the main model** with the **accumulated $2\times 2$ Sachs-Jacobi EWA beam formulation** ($\mathbf{D}(\lambda)$ from the full $6\times 6$ variational ODE with $\mathbf{A}_{xv}, \mathbf{A}_{vv}$ and bounded near-critical singular values).
2. **Adopt realistic finite-aperture observations** (supersampled pinhole pixels or realistic telescope PSF/beam kernels, plus relativistic Doppler beaming & gravitational redshift) as the primary benchmark rather than point-sampled rays.
3. **Add adaptive Gaussian density control** (pruning, splitting, cloning) and test **real/realistic astrophysical datasets** (e.g., GRMHD snapshots / EHT-like interferometric visibilities) alongside synthetic scenes.
4. **GPU / CUDA or Warp/Custom-Kernel acceleration** for the $6\times 6$ variational propagation and $3\times 3$ closed-form EWA evaluation so training scales cleanly to $K \ge 10{,}000$ Gaussians at $256^2\text{--}512^2$ resolution.

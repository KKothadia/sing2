# Stage E — Results & Final Assessment

All numerical values below are generated directly from [stage_e_results.json](file:///C:/Users/Khushi/Desktop/My%20Projects/sing2/results/stage_e_results.json) and [stage_e3_e4_audit.json](file:///C:/Users/Khushi/Desktop/My%20Projects/sing2/results/stage_e3_e4_audit.json) on Windows (`Python 3.12.9`, `torch 2.13.0+cpu`, 12 CPU cores). Paired differences and 95% Student's $t$ confidence intervals ($\text{df}=n-1$) are computed against `central_ray` using identical paired seeds.

---

## 1. Core 6-Variant Isolation & Compute Comparison (`thick_tilted_torus`, `28×28`, `DOPRI5 3×3`, $n=5$ paired seeds)

| Variant | Geo/px | PSNR ± std [CI95] | SSIM | 3D MSE | 3D IoU ± std [CI95] | Train (s) | Render (ms/view) | Cache (MB) | Paired $\Delta$PSNR | Paired $\Delta$IoU3D |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A: Central-Ray** | 1 | 30.87 ± 0.53 [0.66] | 0.9652 | 0.00115 | 0.8668 ± 0.0157 [0.0195] | 38.9 | 279.3 | 21.68 | — | — |
| **B: Subray 3×3** | 9 | **35.77 ± 0.14** [0.18] | **0.9804** | **0.00061** | **0.9192 ± 0.0051** [0.0063] | 314.4 | 2518.3 | 195.14 | **+4.90±0.79** (sig) | **+0.0524±0.0149** (sig) |
| **C: Subray 5×5** | 25 | 34.99 ± 0.49 [0.61] | 0.9793 | **0.00061** | 0.9184 ± 0.0045 [0.0056] | 918.9 | 6943.5 | 542.07 | **+4.12±0.82** (sig) | **+0.0517±0.0145** (sig) |
| **D: Isotropic EWA** | 1 | 32.74 ± 0.22 [0.27] | 0.9738 | 0.00092 | 0.9002 ± 0.0108 [0.0134] | 92.4 | 676.2 | 93.46 | **+1.87±0.63** (sig) | **+0.0335±0.0145** (sig) |
| **E: Sachs-Jacobi EWA** | 1 | 32.44 ± 0.32 [0.39] | 0.9699 | 0.00109 | 0.8887 ± 0.0102 [0.0126] | 92.9 | 633.7 | 93.46 | **+1.57±0.77** (sig) | **+0.0219±0.0117** (sig) |
| **F: Stage C Local** | 1 | 30.93 ± 0.61 [0.76] | 0.9653 | 0.00118 | 0.8633 ± 0.0168 [0.0208] | 41.0 | 386.7 | 93.46 | +0.06±0.28 (n.s.) | -0.0035±0.0049 (n.s.) |

Precomputation times (10 train views, `28×28`): `central_1x1 = 1.03 s`, `variational_sachs = 5.12 s`, `subray_3x3 = 3.92 s`, `subray_5x5 = 8.90 s`.  
Visual comparison: [stage_e_quality_vs_compute.png](file:///C:/Users/Khushi/Desktop/My%20Projects/sing2/results/stage_e_quality_vs_compute.png).

---

## 2. Multi-Geometry Generalization (`28×28`, `DOPRI5 3×3`, $n=5$ paired seeds)

| Geometry | Central-Ray (PSNR / IoU3D) | Explicit 3×3 (PSNR / IoU3D) | Isotropic EWA (PSNR / IoU3D) | Sachs-Jacobi EWA (PSNR / IoU3D) |
| :--- | :---: | :---: | :---: | :---: |
| `warped_torus` | 33.34±0.50 / 0.7391 | — | 35.75±0.23 / **0.8709** | **35.90±0.24** / 0.8641 |
| `thick_tilted_torus` | 30.87±0.66 / 0.8668 | **35.77±0.18 / 0.9192** | 32.74±0.27 / 0.9002 | 32.44±0.39 / 0.8887 |
| `double_helix_spiral` | 31.33±1.08 / 0.7934 | **34.43±0.38 / 0.8670** | 32.38±0.34 / 0.8444 | 32.15±0.30 / 0.8410 |
| `binary_spiral` | 31.92±0.39 / 0.7618 | — | **33.52±0.68 / 0.8065** | **33.52±0.63** / 0.7965 |

---

## 3. Pixel-Sampling Regimes & Controlled Sweeps

### Pixel-Sampling Regimes (`thick_tilted_torus`, `28×28`, $n=5$ paired seeds)
| GT Sampling | Central-Ray (PSNR / IoU3D) | Isotropic EWA (PSNR / IoU3D) | Sachs-Jacobi EWA (PSNR / IoU3D) |
| :--- | :---: | :---: | :---: |
| **`point_1x1`** | **35.41±0.72 / 0.9253** | 29.87±0.09 / 0.8852 (`-5.54±0.64`) | 29.16±0.22 / 0.8768 (`-6.25±0.71`) |
| **`sub_3x3`** | 30.87±0.66 / 0.8668 | **32.74±0.27 / 0.9002** (`+1.87±0.63`) | 32.44±0.39 / 0.8887 (`+1.57±0.77`) |
| **`sub_5x5`** | 31.30±0.76 / 0.8583 | **33.17±0.29 / 0.9008** (`+1.87±0.61`) | 32.89±0.29 / 0.8945 (`+1.59±1.00`) |

### Resolution, Views, Curvature & Noise Sweeps (`DOPRI5 3×3`, $n=3$ paired seeds)
- **Resolution:** `36×36`: `sachs_ewa` **33.39±0.71** (`+2.81±0.52` over `central_ray`), `isotropic_ewa` 33.23±1.36; `64×64`: `sachs_ewa` **33.86±0.11** (`0.9194` IoU3D), `isotropic_ewa` 33.77±0.65, `central_ray` 32.03±0.74.
- **Views (`6, 10, 20, 40`):** Both EWA variants consistently beat `central_ray` by `+0.9` to `+2.1 dB` across all view counts.
- **Curvature ($M = 0.20, 0.50, 0.85$):** At weak curvature ($M=0.20$), `central_ray` (`33.92 dB`) matches/slightly beats EWA (`33.56–33.68 dB`) because bundle expansion is small; at moderate ($M=0.50$) and strong ($M=0.85$) curvature, `isotropic_ewa` (`32.73`, `32.77 dB`) and `sachs_ewa` (`32.46`, `31.78 dB`) improve 3D IoU (`0.878–0.900` vs. `0.863–0.870`).
- **Noise ($\sigma = 0.00, 0.02, 0.05$):** At $\sigma=0.05$, `sachs_ewa` retains **30.77±0.39 dB** (`+1.61±0.99` over `central_ray` `29.16 dB`, `0.8650` vs. `0.8274` IoU3D).

Visual summary: [stage_e_geometries_and_sweeps.png](file:///C:/Users/Khushi/Desktop/My%20Projects/sing2/results/stage_e_geometries_and_sweeps.png).

---

## 4. Final Stage E Research Assessment (Section 15)

1. **Is the Sachs-Jacobi-aware Gaussian formulation mathematically justified?**  
   **Yes.** Propagating the full $6\times 6$ variational ODE ($\mathbf{A}_{xv}, \mathbf{A}_{vv}$) and projecting onto a parallel-transported orthonormal Sachs basis yields the exact $2\times 2$ transverse Jacobi map $\mathbf{D}(\lambda)$ (verified against finite differences to `< 1e-4` and Monte Carlo ray bundles in Stage D/E).

2. **Does it outperform ordinary curved-ray Gaussian rendering?**  
   **Yes on finite-aperture observations (`3×3` and `5×5`), No on point-ray observations.** Across all 4 geometries on `DOPRI5 3×3`, `sachs_ewa` beats `central_ray` by `+0.82` to `+2.56 dB PSNR` and `+0.022` to `+0.125` 3D IoU. On `point_1x1`, it underperforms by `-6.25 dB` because point observations have zero beam width.

3. **Does it outperform isotropic EWA?**  
   **No — not consistently.** Trace-matched `isotropic_ewa` (`32.74 dB / 0.9002` IoU3D on `thick_tilted_torus`, `32.38 dB / 0.8444` on `double_helix_spiral`) matches or slightly outperforms anisotropic `sachs_ewa` (`32.44 dB / 0.8887`, `32.15 dB / 0.8410`) at identical runtime (`~92 s`), except at `warped_torus` (`35.90` vs. `35.75 dB`) and `64×64` (`33.86` vs. `33.77 dB`). **Crucial attribution:** the majority of the single-ray EWA gain over `central_ray` comes from **ray-bundle expansion** ($\frac{1}{2}\operatorname{tr}(\sigma_{\text{pix}}^2\mathbf{D}\mathbf{D}^T)$) rather than anisotropic shear alone.

4. **How close does it come to explicit 3×3 and 5×5 curved-subray integration?**  
   On `thick_tilted_torus`, `sachs_ewa` (`32.44 dB / 0.8887` IoU3D) and `isotropic_ewa` (`32.74 dB / 0.9002` IoU3D) bridge roughly **35%–50%** of the gap between `central_ray` (`30.87 dB / 0.8668`) and `explicit_subray_3x3` (`35.77 dB / 0.9192`), while `explicit_subray_3x3` remains **+3.0 to +3.3 dB** more accurate.

5. **Does it provide a measurable computational advantage?**  
   **Yes vs. explicit subrays; No vs. `central_ray`.** Compared to `explicit_subray_3x3` and `5×5`, EWA variants require **1 geodesic/pixel** (vs. 9 and 25), **3.4× faster training** (`92.9 s` vs. `314.4 s`, and **9.9× faster** than `5×5` `918.9 s`), **3.9× faster rendering** (`633.7 ms` vs. `2518.3 ms`), and **2.1×–5.8× less ray-cache memory** (`93.5 MB` vs. `195.1 MB` / `542.1 MB`).

6. **Under what physical and numerical conditions does it work?**  
   Finite-aperture observations (`3×3`/`5×5`), moderate-to-strong curvature ($M \ge 0.5$), and overflow-only Frobenius bounds ($r_{\max} \ge 25.0$).

7. **What are its failure cases?**  
   (a) Zero-width point-ray observations (`-6.25 dB` mismatch), (b) weak curvature $M=0.20$ (`-0.35 dB` vs. `central_ray`), (c) aggressive Frobenius clipping (`max_beam_radius=1.5` drops `-1.6 dB`), and (d) sub-pixel caustics where a linear tangent bundle cannot split across a shadow boundary like explicit subrays do.

8. **Does the evidence support a defensible contribution to a CVPR/ECCV/ICCV/NeurIPS paper?**  
   **Partially — as a compute-accuracy Pareto trade-off, not as an accuracy-beating replacement for explicit subrays.** A strong paper cannot claim that anisotropic Sachs-Jacobi EWA beats isotropic bundle-expansion EWA or `3×3` subrays in accuracy; instead, the defensible contribution is a **unified differentiable curved-ray 3DGS framework** with a principled variational ray-bundle EWA approximation that recovers significant finite-aperture accuracy over `central_ray` at **3.4×–9.9× lower cost** than explicit multi-ray integration.

9. **What should be the exact next step in Stage F?**  
   Implement **end-to-end differentiability of the full pipeline** (joint optimization of scene Gaussians, camera poses/inclination, and black-hole mass $M$ through both `explicit_subray_3x3` and variational `isotropic_ewa` / `sachs_ewa`, with GPU/CUDA acceleration and adaptive Gaussian densification/pruning).

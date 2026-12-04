# Complete Experimental Results

All numbers below come directly from saved JSON artifacts: [benchmark_summary.json](../results/benchmark_summary.json), [stage_c_results.json](../results/stage_c_results.json), [stage_d_audit_results.json](../results/stage_d_audit_results.json), [stage_e_results.json](../results/stage_e_results.json), and [stage_e3_e4_audit.json](../results/stage_e3_e4_audit.json).

---

## 1. Stage E Core 6-Variant Isolation (`thick_tilted_torus`, `28×28`, `DOPRI5 3×3`, $n=5$ Paired Seeds)

![Accuracy vs. Compute Pareto Frontier](../figures/accuracy_vs_compute.png)

| Variant | Geo / px | PSNR ± std [CI95] | SSIM | 3D MSE | 3D IoU ± std [CI95] | Train (s) | Render (ms/view) | Cache (MB) | Paired $\Delta$PSNR vs. Central | Paired $\Delta$IoU3D vs. Central |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`central_ray`** | 1 | 30.87 ± 0.53 [0.66] | 0.9652 | 0.00115 | 0.8668 ± 0.0157 [0.0195] | **38.9** | **279.3** | **21.68** | — | — |
| **`explicit_subray_3x3`** | 9 | **35.77 ± 0.14** [0.18] | **0.9804** | **0.00061** | **0.9192 ± 0.0051** [0.0063] | 314.4 | 2518.3 | 195.14 | **+4.90 ± 0.79** (sig) | **+0.0524 ± 0.0149** (sig) |
| **`explicit_subray_5x5`** | 25 | 34.99 ± 0.49 [0.61] | 0.9793 | **0.00061** | 0.9184 ± 0.0045 [0.0056] | 918.9 | 6943.5 | 542.07 | **+4.12 ± 0.82** (sig) | **+0.0517 ± 0.0145** (sig) |
| **`isotropic_ewa`** | 1 + var | 32.74 ± 0.22 [0.27] | 0.9738 | 0.00092 | 0.9002 ± 0.0108 [0.0134] | 92.4 | 676.2 | 93.46 | **+1.87 ± 0.63** (sig) | **+0.0335 ± 0.0145** (sig) |
| **`sachs_ewa`** | 1 + var | 32.44 ± 0.32 [0.39] | 0.9699 | 0.00109 | 0.8887 ± 0.0102 [0.0126] | 92.9 | 633.7 | 93.46 | **+1.57 ± 0.77** (sig) | **+0.0219 ± 0.0117** (sig) |
| **`stage_c_local`** | 1 + local | 30.93 ± 0.61 [0.76] | 0.9653 | 0.00118 | 0.8633 ± 0.0168 [0.0208] | 41.0 | 386.7 | 93.46 | +0.06 ± 0.28 (n.s.) | -0.0035 ± 0.0049 (n.s.) |

Precomputation wall-clock times (10 training views, `28×28`, [stage_e3_e4_audit.json](../results/stage_e3_e4_audit.json)): `central_1x1 = 1.03 s`, `variational_sachs = 5.12 s`, `subray_3x3 = 3.92 s`, `subray_5x5 = 8.90 s`.

![Held-Out Visual Reconstruction Comparison](../figures/reconstruction_comparison.png)

---

## 2. Multi-Geometry Generalization (`28×28`, `DOPRI5 3×3`, $n=5$ Paired Seeds)

![Multi-Geometry Generalization Results](../figures/multi_geometry_results.png)

| Geometry | Central-Ray (PSNR ± CI95 / IoU3D) | Explicit `3×3` (PSNR ± CI95 / IoU3D) | Isotropic EWA (PSNR ± CI95 / IoU3D) | Sachs-Jacobi EWA (PSNR ± CI95 / IoU3D) |
| :--- | :---: | :---: | :---: | :---: |
| **`warped_torus`** | 33.34 ± 0.50 / 0.7391 | — | 35.75 ± 0.23 / **0.8709** | **35.90 ± 0.24** / 0.8641 |
| **`thick_tilted_torus`** | 30.87 ± 0.66 / 0.8668 | **35.77 ± 0.18 / 0.9192** | 32.74 ± 0.27 / 0.9002 | 32.44 ± 0.39 / 0.8887 |
| **`double_helix_spiral`** | 31.33 ± 1.08 / 0.7934 | **34.43 ± 0.38 / 0.8670** | 32.38 ± 0.34 / 0.8444 | 32.15 ± 0.30 / 0.8410 |
| **`binary_spiral`** | 31.92 ± 0.39 / 0.7618 | — | **33.52 ± 0.68 / 0.8065** | **33.52 ± 0.63** / 0.7965 |

Both EWA variants beat `central_ray` significantly across all four geometries (`+0.82` to `+2.56 dB PSNR`, `+0.022` to `+0.132` 3D IoU). On `warped_torus`, `sachs_ewa` edges out `isotropic_ewa` (`35.90` vs. `35.75 dB`), while on `thick_tilted_torus` and `double_helix_spiral` trace-matched `isotropic_ewa` leads slightly (`32.74` vs. `32.44 dB`, `32.38` vs. `32.15 dB`).

---

## 3. Pixel-Sampling Regimes & Controlled Sweeps (`thick_tilted_torus`, `DOPRI5 3×3`)

### Pixel-Sampling Regimes (`28×28`, $n=5$ Paired Seeds)
| GT Sampling | Central-Ray (PSNR / IoU3D) | Isotropic EWA (PSNR / IoU3D / $\Delta$PSNR) | Sachs-Jacobi EWA (PSNR / IoU3D / $\Delta$PSNR) |
| :--- | :---: | :---: | :---: |
| **`point_1x1`** | **35.41 ± 0.72 / 0.9253** | 29.87 ± 0.09 / 0.8852 (`-5.54 ± 0.64`) | 29.16 ± 0.22 / 0.8768 (`-6.25 ± 0.71`) |
| **`sub_3x3`** | 30.87 ± 0.66 / 0.8668 | **32.74 ± 0.27 / 0.9002** (`+1.87 ± 0.63`) | 32.44 ± 0.39 / 0.8887 (`+1.57 ± 0.77`) |
| **`sub_5x5`** | 31.30 ± 0.76 / 0.8583 | **33.17 ± 0.29 / 0.9008** (`+1.87 ± 0.61`) | 32.89 ± 0.29 / 0.8945 (`+1.59 ± 1.00`) |

### Resolution, Views, Curvature & Noise Sweeps ($n=3$ Paired Seeds, `DOPRI5 3×3`)
| Sweep Condition | Central-Ray (PSNR / IoU3D) | Isotropic EWA (PSNR / IoU3D) | Sachs-Jacobi EWA (PSNR / IoU3D) |
| :--- | :---: | :---: | :---: |
| **Resolution `36×36`** | 30.58 ± 0.50 / 0.8874 | 33.23 ± 1.36 / 0.9051 | **33.39 ± 0.71 / 0.9097** |
| **Resolution `64×64`** | 32.03 ± 0.74 / 0.9093 | 33.77 ± 0.65 / 0.9121 | **33.86 ± 0.11 / 0.9194** |
| **`6` train views** | 30.56 ± 0.35 / 0.8621 | **31.92 ± 0.73 / 0.8920** | 31.47 ± 0.60 / 0.8791 |
| **`10` train views** | 30.63 ± 1.14 / 0.8704 | **32.73 ± 0.74 / 0.8999** | 32.46 ± 0.71 / 0.8917 |
| **`20` train views** | 31.00 ± 0.53 / 0.8718 | **32.78 ± 0.43 / 0.8972** | 32.68 ± 0.43 / 0.8952 |
| **`40` train views** | 30.90 ± 1.69 / 0.8663 | **32.60 ± 0.88 / 0.8955** | 32.23 ± 0.68 / 0.8878 |
| **Weak curvature ($M=0.20$)** | **33.92 ± 0.45 / 0.9019** | 33.68 ± 1.06 / 0.8756 | 33.56 ± 0.71 / 0.8802 |
| **Moderate curvature ($M=0.50$)** | 30.63 ± 1.14 / 0.8704 | **32.73 ± 0.74 / 0.8999** | 32.46 ± 0.71 / 0.8917 |
| **Strong curvature ($M=0.85$)** | 31.96 ± 0.42 / 0.8628 | **32.77 ± 1.02 / 0.8847** | 31.78 ± 0.08 / 0.8784 |
| **Clean ($\sigma_{\text{noise}}=0.00$)** | 30.63 ± 1.14 / 0.8704 | **32.73 ± 0.74 / 0.8999** | 32.46 ± 0.71 / 0.8917 |
| **Moderate noise ($\sigma=0.02$)** | 30.20 ± 1.26 / 0.8637 | 31.86 ± 1.14 / 0.8823 | **31.95 ± 0.70 / 0.8868** |
| **Higher noise ($\sigma=0.05$)** | 29.16 ± 1.19 / 0.8274 | 30.66 ± 0.17 / **0.8654** | **30.77 ± 0.39** / 0.8650 |

---

## 4. Stage C Baselines: Curved 3DGS vs. Straight 3DGS & Curved `FourierMLP`

From [stage_c_results.json](../results/stage_c_results.json) (`64×64`, 10 train views, point-ray RK4 GT, $n=5$ paired seeds):

| Scene | Straight 3DGS (PSNR / IoU3D / 3D MSE) | Curved `FourierMLP` (PSNR / IoU3D / 3D MSE) | Curved 3DGS No Corr (PSNR / IoU3D / 3D MSE) | Curved 3DGS Stage C (PSNR / IoU3D / 3D MSE) |
| :--- | :---: | :---: | :---: | :---: |
| **`thick_tilted_torus`** | 16.60±0.38 / 0.2119 / 0.04988 | **30.25±0.99** / 0.7515 / 0.01023 | 28.79±0.24 / 0.8987 / **0.00097** | 28.83±0.31 / **0.8991** / **0.00097** |
| **`double_helix_spiral`** | 19.17±0.18 / 0.3694 / 0.07774 | 28.12±0.26 / 0.6215 / 0.00969 | 30.63±1.36 / 0.8286 / 0.00305 | **30.69±1.40 / 0.8290 / 0.00299** |
| **`binary_spiral`** | 18.78±0.65 / 0.2157 / 0.04247 | 28.34±0.26 / 0.7167 / **0.00153** | **31.49±0.45 / 0.8000** / 0.00178 | 31.31±0.66 / 0.7943 / 0.00182 |

Notice the key Stage C insight: on `thick_tilted_torus`, `FourierMLP` reaches slightly higher 2D PSNR (`30.25` vs. `28.83 dB`) via smooth angular interpolation, yet **curved-ray 3DGS achieves `~10×` lower 3D Density MSE (`0.00097` vs. `0.01023`) and `+0.148` higher 3D IoU**. Meanwhile, Stage C's local Jacobian (`Ours`) differed by at most `±0.18 dB` from `No Corr`.

---

## 5. Stage D Independent GT Mismatch & Joint Black-Hole Mass Recovery

### Independent `DOPRI5` Forward Discrepancy & Redshift Mismatch ([stage_d_audit_results.json](../results/stage_d_audit_results.json), `28×28`, $n=5$ seeds)
- Forward image difference (`Stage C RK4` vs. `DOPRI5-point`): `31.72 dB`; vs. `DOPRI5-3x3`: `28.73 dB`; vs. `DOPRI5-redshift`: `18.81 dB`.
- Under `dopri5_3x3ss`, Stage D `sachs_ewa_jacobi` (`max_beam_radius=25.0`, `33.39 ± 0.24 dB`, `0.8797` IoU3D) outperformed `uncorrected_erf` (`30.27 ± 0.54 dB`, `0.8104` IoU3D) by **`+3.12 ± 0.50 dB` ($t = 17.2$)** and `+0.0692` 3D IoU.
- Under `dopri5_redshift` ($g^3$ attenuation omitted from the renderer), `uncorrected_erf` still recovered `0.9207` 3D IoU (`39.48 dB` normalized view fit) while EWA suffered a `-6.73 dB` blur mismatch because `dopri5_redshift` used `1×1` point rays.

### E3/E4 Audit ([stage_e3_e4_audit.json](../results/stage_e3_e4_audit.json))
- **Supersampling convergence vs. `7×7` reference:** `1×1 = 32.82 dB` (`0.57 s`), `3×3 = 42.20 dB` (`1.33 s`), `5×5 = 47.69 dB` (`2.90 s`), `7×7` (`5.38 s`).
- **Frobenius bound sensitivity (`max_beam_radius`):** `0.5` (`16.31%` clipped, `31.25 dB`), `1.0` (`5.57%`, `30.86 dB`), `1.5` (`3.43%`, `31.07 dB`), `3.0` (`1.57%`, `31.60 dB`), `50.0` (`0.00%` clipped, **`32.68 dB / 0.8964` IoU3D**).

### Joint Mass-$M$ Recovery & Stage B Coarse-Step Fix ([benchmark_summary.json](../results/benchmark_summary.json))
- **Joint Mass Recovery (`recover_mass_jointly`):** Starting from `M_init = 0.35` (`-30%` below `M_gt = 0.50`) on `warped_torus`, differentiable geodesic optimization recovered **`M = 0.5348` (`6.97%` relative error)** in `24.84 s` (40 iterations on CPU).
- **Stage B Event Termination Fix:** At coarse step budget (`step_coeff=0.095`), Stage A's fixed `26`-step truncation (`h_max=0.55`) collapsed to `20.28 dB`, whereas adding adaptive outer stepping (`h_max=1.4`) and event-based exit (`r_escape=14.0`) lifted reconstruction to **`35.22 dB`**.

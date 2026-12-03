# Benchmark Results & Observations

All results below were recorded on CPU (`torch 2.13.0+cpu`, Python 3.12.9, 12 CPU cores) via `python -u -m scripts.run_experiments` and stored in [benchmark_summary.json](file:///C:/Users/Khushi/Desktop/My%20Projects/sing2/results/benchmark_summary.json).

---

## 1. Primary Benchmark (`warped_torus`, 10 Train / 4 Held-Out Views)

| Method | Held-Out PSNR ↑ | SSIM ↑ | 3D Density MSE ↓ | 3D IoU ↑ | Render (ms/view) | Train Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Straight-Ray 3DGS** | 20.425 | 0.7182 | 0.03625 | 0.2433 | 428.4 | 102.64 |
| **Curved-Ray Neural Field** | 22.825 | 0.7808 | 0.00612 | 0.5133 | 143.6 | 9.39 |
| **Curved-Ray 3DGS (No Corr)** | 27.001 | **0.8696** | 0.00262 | 0.7288 | 837.1 | 145.79 |
| **Curvature-Aware 3DGS (Ours)** | **27.010** | 0.8693 | **0.00252** | **0.7331** | 941.5 | 135.21 |

Visual comparison: [warped_torus_comparison.png](file:///C:/Users/Khushi/Desktop/My%20Projects/sing2/results/warped_torus_comparison.png).

### Key Observations
1. **Curved Rays Are Essential:** Ignoring gravitational lensing (`Straight-Ray 3DGS`) causes a **−6.59 dB** drop in PSNR and collapses 3D IoU from **0.733** to **0.243**, as straight rays cannot explain the secondary lensed arch above/below the shadow.
2. **3D Gaussians Outperform the Neural Field:** Both curved-ray 3DGS variants outperform `Curved-Ray Neural Field` by **+4.18 dB PSNR** and **+0.220 3D IoU**, sharpening the lensed secondary disk image and off-plane plasma clumps.
3. **Curvature/Jacobian Correction Improves 3D Geometry:** At 56 steps, `Curvature-Aware 3DGS` achieves the lowest 3D Density MSE (**0.00252** vs. **0.00262**) and highest 3D IoU (**0.7331** vs. **0.7288**) while running slightly faster to train (135.2 s vs. 145.8 s) due to simpler `exp` evaluation vs. `erf`.

---

## 2. Coarse-Step Compute-Efficiency Ablation (`26` Steps vs. `56` Steps)

| Method (`num_steps=26, step_coeff=0.095`) | PSNR ↑ | SSIM ↑ | 3D Density MSE ↓ | 3D IoU ↑ | Train Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Coarse 26-step (No Corr)** | 20.272 | 0.7030 | **0.00956** | 0.4434 | 63.50 |
| **Coarse 26-step (Ours)** | **20.277** | **0.7031** | 0.00962 | **0.4444** | 57.94 |

**Diagnostic Finding:** Both models degrade sharply from `~27.0 dB` to `~20.3 dB` at `num_steps=26, step_coeff=0.095`. Because `integrate_geodesics` runs a fixed `num_steps` count, 26 steps from $R_{\text{cam}} = 13.0$ does not integrate far enough through the far side of the $r < 10.5$ emission volume for all rays. Fixing this requires either a larger `h_max` / `step_coeff` outer schedule or early-exit outer-radius termination rather than a fixed step count.

---

## 3. Joint Physical Parameter Recovery (Black-Hole Mass $M$)

| Ground Truth $M$ | Initial $M_0$ | Recovered $M$ | Relative Error | Elapsed Time |
| :---: | :---: | :---: | :---: | :---: |
| `0.5000` | `0.3500` | `0.5348` | **6.97%** | 24.84 s |

Starting from a **30% underestimate** of the black-hole mass ($M_0 = 0.35$), end-to-end differentiable curved-ray optimization recovers $M = 0.5348$ in 40 iterations on CPU.

---

## 4. Sparse-View Multi-Scene Stress Test (`binary_spiral`, 6 Train Views)

| Method | Held-Out PSNR ↑ | SSIM ↑ | 3D Density MSE ↓ | 3D IoU ↑ |
| :--- | :---: | :---: | :---: | :---: |
| **Straight-Ray 3DGS** | 17.116 | 0.5760 | 0.03706 | 0.2391 |
| **Curvature-Aware 3DGS (Ours)** | **21.562** | **0.8066** | **0.00983** | **0.5162** |

Visual comparison: [binary_spiral_sparse6.png](file:///C:/Users/Khushi/Desktop/My%20Projects/sing2/results/binary_spiral_sparse6.png). Even with only **6 training views**, Curvature-Aware 3DGS recovers the polar knots and spiral arms cleanly (+4.45 dB PSNR, >2× 3D IoU over Straight-Ray 3DGS).

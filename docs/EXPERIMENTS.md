# Experimental Setup

This document specifies the synthetic dataset generator, baselines, loss functions, optimizers, and evaluation metrics implemented in [synthetic.py](file:///C:/Users/Khushi/Desktop/My%20Projects/sing2/src/data/synthetic.py), [train.py](file:///C:/Users/Khushi/Desktop/My%20Projects/sing2/src/train.py), [metrics.py](file:///C:/Users/Khushi/Desktop/My%20Projects/sing2/src/metrics.py), and [run_experiments.py](file:///C:/Users/Khushi/Desktop/My%20Projects/sing2/scripts/run_experiments.py).

---

## 1. Synthetic Datasets & Ground Truth

All scenes use black-hole mass $M = 0.5$ ($r_s = 1.0$) at the origin, pinhole cameras on a sphere of radius $R_{\text{cam}} = 13.0$ ($\text{FOV} = 50^\circ$, resolution `36×36`), and fine-step ground-truth rendering (`num_steps=140`, `step_coeff=0.025`, `h_min=0.015`, `h_max=0.35`, `horizon_eps=0.015`) within active volume $r < 10.0$.

1. **`warped_torus` (Primary Benchmark — 10 train / 4 held-out views):**
   - Warped accretion torus ($r_{\text{major}} = 3.8$, $y_{\text{warp}} = 0.35\sin\phi$) with an azimuthal hotspot ($1 + 0.65\cos(\phi - 0.6)$) and blackbody-inspired radial coloring.
   - Three off-plane volumetric blue plasma clumps at $(2.6, 1.1, 2.2)$, $(-3.0, -0.9, 1.8)$, and $(0.5, 1.4, -3.3)$ to test true 3D depth recovery beyond a flat equatorial disk.
2. **`binary_spiral` (Sparse-View Stress Test — 6 train / 4 held-out views):**
   - Two-arm 3D logarithmic spiral ($\cos(2(\phi - 0.65 r_{xz}))$) plus two polar emission knots at $(0, \pm 2.6, 0)$.

For 3D volumetric evaluation, ground-truth density $\sigma_{\text{gt}}$ is sampled on a $28 \times 28 \times 28$ grid over $[-6, 6]^3$.

---

## 2. Models & Baselines Compared

| Model | Ray Model | Scene Representation | Purpose |
| :--- | :--- | :--- | :--- |
| **Straight-Ray 3DGS** (`straight`) | Straight lines ($M=0$, 32 steps, $t_{\max}=22.0$) | 128 anisotropic 3D Gaussians | Quantifies error from ignoring gravitational lensing |
| **Curved-Ray Neural Field** (`neural_field`) | Curved RK4 (`56` steps, `step_coeff=0.045`) | `FourierMLP` (6 freqs, 3×64 `SiLU` layers) | Isolates value of explicit 3D Gaussians vs. implicit MLP |
| **Curved-Ray 3DGS, No Correction** (`curved_no_corr`) | Curved RK4 (`56` steps, `step_coeff=0.045`) | 128 anisotropic 3D Gaussians (piecewise-linear `erf` integral) | Ablation A: isolates effect of curvature/Jacobian correction |
| **Curvature-Aware 3DGS (Ours)** (`curved_aware`) | Curved RK4 (`56` steps, `step_coeff=0.045`) | 128 anisotropic 3D Gaussians (osculating arc + tidal Jacobian $\mathbf{J}$) | Proposed model |

---

## 3. Losses & Optimization

- **3D Gaussian Models (`train_gaussian_model`):**
  - **Loss:** $\mathcal{L} = \operatorname{MSE}(\hat{\mathbf{I}}, \mathbf{I}) + 0.15\,\operatorname{L1}(\hat{\mathbf{I}}, \mathbf{I}) + 10^{-4}\,\bar{\sigma}$
  - **Optimizer:** `Adam` (`lr = 0.03`), `batch_rays = 512`, `iters = 160` (`150` on `binary_spiral`), `seed = 42`.
  - **Initialization:** 128 Gaussians in a shell $r \in [2.0, 6.5]$, $y \in [-1.5, 1.5]$, initial scale `0.45`.
- **Neural Field Baseline (`train_neural_field_baseline`):**
  - **Loss:** $\operatorname{MSE}(\hat{\mathbf{I}}, \mathbf{I}) + 0.15\,\operatorname{L1}(\hat{\mathbf{I}}, \mathbf{I})$
  - **Optimizer:** `Adam` (`lr = 4e-3`), `batch_rays = 512`, `iters = 200`, `seed = 42`.
- **Joint Mass-$M$ Recovery (`recover_mass_jointly`):**
  - Initialized from the trained `warped_torus` Gaussians with perturbed mass $M_{\text{init}} = 0.35$ (ground truth $0.50$).
  - **Optimizer:** `Adam` (`lr = 0.04` for $\log M$, `lr = 0.01` for Gaussian params), `batch_rays = 192`, `iters = 40`, `num_steps = 38`, `step_coeff = 0.06`, MSE loss.

---

## 4. Evaluation Metrics (`src/metrics.py`)

1. **2D Held-Out View Quality:**
   - **PSNR** (dB): $-10 \log_{10}(\operatorname{MSE})$
   - **SSIM**: $7 \times 7$ box-window structural similarity
2. **3D Ground-Truth Recovery:**
   - **3D Density MSE**: $\operatorname{MSE}(\hat{\sigma}, \sigma_{\text{gt}})$ on the $28^3$ grid
   - **3D Occupancy IoU**: Intersection-over-Union of $\{\sigma > 0.2\}$
3. **Efficiency:** Wall-clock training time (s) and per-view inference time (ms).

---

## 5. Stage C Protocol: Dev/Test Separation & Fair Tuning

To prevent overfitting hyperparameters to synthetic evaluation scenes, Stage C strictly separates **tuning** from **held-out testing**:

- **Dev / Tuning Scene:** `warped_torus` (`36×36`, `10` train views, `M=0.5`, clean).
  - **Gaussian Models (`GaussianScene`):** Tuned on `warped_torus` to `K=96` Gaussians, `batch_rays=256`, `iters=180`, `lr=0.035` (`38.62 dB PSNR`, `0.8917` 3D IoU in `45.3 s`).
  - **Neural Field (`FourierMLP`):** Tuned on `warped_torus` to `num_freqs=8`, `hidden_dim=96`, `batch_rays=512`, `iters=450`, `lr=4e-3`, matching the CPU wall-clock budget (`31.5 s`, achieving `33.78 dB PSNR`, `0.8069` 3D IoU vs. `32.67 dB` untuned).
  - **Ray Integrator:** Frozen at `num_steps=100` (`130` for strong curvature `M=0.85`), `step_coeff=0.065`, `h_max=1.4`, `r_escape=14.0`.
- **Held-Out Test Geometries (Zero Tuning Performed):**
  1. `thick_tilted_torus`: $25^\circ$ tilted double-ring torus + azimuthal modulation + polar halo knots.
  2. `double_helix_spiral`: 3D twin helical filaments spiraling vertically ($y \in [-1.45, 1.45]$) + asymmetric knot.
  3. `binary_spiral`: Two-arm spiral + polar knots.

### Stage C Experimental Axes (`scripts/run_stage_c_benchmarks.py`)
1. **Main Multi-Geometry Comparison:** 5 seeds (`0..4`) × 4 methods across all 3 held-out geometries (`64×64`, `10` train / `6` test views, `M=0.5`).
2. **Image Resolution Scaling:** `36×36` (5 seeds), `64×64` (5 seeds), `128×128` (3 seeds) on `thick_tilted_torus`.
3. **Training View Sparsity:** `6` (5 seeds), `10` (5 seeds), `20` (3 seeds), `40` (3 seeds) views on `double_helix_spiral` (`64×64`).
4. **Curvature Strength:** Weak ($M=0.20$), Moderate ($M=0.50$), Strong ($M=0.85$) on `thick_tilted_torus` (`64×64`).
5. **Observation Noise Robustness:** Clean ($\sigma=0.0$), Moderate ($\sigma=0.02$), Higher ($\sigma=0.05$) Gaussian RGB noise on `thick_tilted_torus` training views (`64×64`; test views kept clean).

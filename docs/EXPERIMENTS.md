# Experimental Protocol & Benchmark Suite

This document specifies all synthetic datasets, independent ground-truth generators, baselines, hyperparameter controls, statistical protocols, and benchmark scripts across Stages A–E.

---

## 1. Test Scenes & Analytical 3D Geometries (`src/data/synthetic.py`)

All scenes place a Schwarzschild black hole ($r_s = 2M$, $G=c=1$, default $M=0.5$) at the origin inside an emission volume $r < 10.0$. Pinhole cameras sit on a sphere of radius $R_{\text{cam}} = 13.0$ with vertical $\text{FOV} = 50^\circ$.

| Geometry Name | Structural Features | Purpose & Role |
| :--- | :--- | :--- |
| **`warped_torus`** | Warped accretion torus ($r_{\text{major}}=3.8$, $y_{\text{warp}}=0.35\sin\phi$), azimuthal hotspot, blackbody colors, 3 off-plane blue plasma clumps | **Dev / Tuning Scene** in Stage C; also evaluated in Stage E multi-geometry tests |
| **`thick_tilted_torus`** | $25^\circ$ tilted double-ring torus + azimuthal modulation + polar halo knots | **Primary Held-Out Test Scene** across Stage C, Stage D audit, and Stage E |
| **`double_helix_spiral`** | 3D twin helical filaments spiraling vertically ($y \in [-1.45, 1.45]$) + asymmetric knot | Tests intricate vertical + azimuthal 3D recovery and view sparsity |
| **`binary_spiral`** | Two-arm 3D logarithmic spiral + polar emission knots at $(0, \pm 2.6, 0)$ | Sparse-view stress test (`6` views) and branching topology |

To prevent overfitting hyperparameters to evaluation scenes, **hyperparameters were tuned solely on `warped_torus` in Stage C** and frozen across `thick_tilted_torus`, `double_helix_spiral`, and `binary_spiral`:
- **3D Gaussian Models (`GaussianScene`):** $K = 96$ Gaussians (Stages C–E), `Adam`, `lr = 0.035`, `iters = 180`, `batch_rays = 256` (Stage C/D) or `192` (Stage E), loss $\operatorname{MSE} + 0.15\,\operatorname{L1} + 10^{-4}\,\bar{\sigma}$. (Earlier Stage A–B pilot runs used $K=128$, `lr=0.03`, `iters=150`–`160`.)
- **Neural Field Baseline (`FourierMLP`):** Tuned on `warped_torus` to match CPU compute budget (`num_freqs=8`, `hidden_dim=96`, `batch_rays=512`, `iters=450`, `lr=4e-3`).
- **Inverse Geodesic Integrator:** Frozen at `num_steps=100` (`130` for $M=0.85$), `step_coeff=0.065`, `h_max=1.4`, `r_escape=14.0`, `max_beam_radius=25.0`.

---

## 2. Elimination of Inverse-Crime Circularity (`src/audit/independent_gt.py`)

An audit of Stage C's `render_ground_truth_view` revealed three shared approximations with the inverse solver: (1) identical RK4 integrator, (2) identical smooth sigmoid horizon mask, and (3) infinitesimal `1×1` point-ray pixel sampling.

All Stage D and Stage E primary experiments replace the Stage C generator with `build_independent_dopri5_dataset`:
- **Independent Solver:** Vectorized 5th-order error-controlled Dormand-Prince (`DOPRI5`, `rtol=1e-6`, `atol=1e-8`) with hard event termination ($r \le r_s$ capture and outward $r > 14.0$ escape).
- **Quadrature:** Cubic-Hermite 3-point Gauss-Legendre integration per adaptive step.
- **Pixel Sampling Regimes Tested:**
  - `dopri5_point` (`1×1` infinitesimal center ray),
  - `dopri5_3x3ss` / `sub_3x3` (cell-centered $3\times 3$ subpixel quadrature, **9 rays/px — primary Stage E benchmark**),
  - `sub_5x5` (25 rays/px) and `7×7` (convergence reference in E3 audit),
  - `dopri5_redshift` (adds physical $g^3 = (1 - r_s/r)^{3/2}$ gravitational redshift attenuation absent from the inverse renderer).

---

## 3. Experimental Suites & Statistical Protocol

### Statistical Protocol (Stages C–E)
Every multi-seed comparison uses **paired random seeds** (`[0..4]` for $n=5$ main comparisons; `[0..2]` for $n=3$ sweeps), sharing identical initial Gaussian configurations and stochastic batch indices. We report mean $\pm$ sample standard deviation (`ddof=1`), 95% Student's $t$ confidence interval half-widths, and **paired-difference 95% CIs + two-sided paired $t$-tests** against the reference method.

### Suite Summary
1. **Stage C Point-Ray & Baseline Benchmarks (`scripts/run_stage_c_benchmarks.py`):** Compares Straight-Ray 3DGS, Curved `FourierMLP`, Uncorrected Curved 3DGS, and Stage C Local-Jacobian 3DGS across 3 held-out geometries (`64×64`), resolution (`36²`, `64²`, `128²`), views (`6, 10, 20, 40`), curvature ($M \in \{0.20, 0.50, 0.85\}$), and Gaussian RGB noise ($\sigma \in \{0.00, 0.02, 0.05\}$).
2. **Stage D Audit (`scripts/run_stage_d_audit.py`):** Quantifies forward solver mismatch, 3 model-mismatch GT regimes (`28×28`, 5 seeds), and 7 isolated formulation ablations (`uncorrected_erf`, `uncorrected_gl2`, `osculating_gl2`, `osculating_gl3`, `stage_c_no_det`, `stage_c_full`, `sachs_ewa_jacobi`) across standard and coarse step budgets.
3. **Stage E Core & Controlled Benchmarks (`scripts/run_stage_e_benchmarks.py`):**
   - **Core 6-Variant Isolation** on `thick_tilted_torus` (`28×28`, `DOPRI5 3×3`, 5 seeds): `central_ray`, `explicit_subray_3x3`, `explicit_subray_5x5`, `isotropic_ewa`, `sachs_ewa`, `stage_c_local`.
   - **Multi-Geometry (`4` scenes, `28×28`, 5 seeds), Pixel-Sampling (`1×1`, `3×3`, `5×5`, 5 seeds), and Controlled Sweeps (`36×36`/`64×64`, `6/10/20/40` views, $M \in \{0.20, 0.50, 0.85\}$, $\sigma_{\text{noise}} \in \{0.00, 0.02, 0.05\}$, 3 seeds).**
4. **E3/E4 Diagnostic Audit (`scripts/audit_stage_e3_e4.py`):** `DOPRI5` solver tolerance (`1e-4`, `1e-6` vs `1e-8`) and supersampling (`1×1`..`5×5` vs `7×7`) convergence, exact precompute runtime, and Frobenius bound sensitivity ($r_{\max} \in \{0.5, 1.0, 1.5, 3.0, 50.0\}$).

### Evaluation Metrics (`src/metrics.py`)
- **2D Held-Out View Quality:** Peak Signal-to-Noise Ratio ($\text{PSNR} = -10\log_{10}(\text{MSE})$) and $7 \times 7$ box-window SSIM.
- **3D Ground-Truth Volumetric Quality:** Density MSE on a $28 \times 28 \times 28$ grid over $[-6, 6]^3$, and 3D Occupancy IoU thresholded at $\sigma(\mathbf{x}) > 0.2$.
- **Compute Cost:** Training wall-clock time (s), inference time per view (ms), and precomputed ray-cache tensor memory (MB).

### Scope Exclusions (Honest Compute Boundaries on 12-Core CPU)
- `explicit_subray_5x5` (~75 min/geometry on CPU) is run only on the primary `thick_tilted_torus` isolation test, and `explicit_subray_3x3` only on `thick_tilted_torus` and `double_helix_spiral`.
- `128×128` resolution under `DOPRI5 3×3` (~2M trajectories per dataset generation) is omitted in Stage E (`128×128` point-ray scaling was completed in Stage C).
- Learned perceptual similarity (LPIPS) is omitted because no pretrained VGG weights are bundled in the offline environment.

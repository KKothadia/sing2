# Implementation Details & Codebase Guide

This document maps every mathematical component to its source module in `src/` and explains the numerical engineering choices made for stability and CPU speed.

---

## 1. Module Map

| Module | Key Functions & Classes | Responsibility |
| :--- | :--- | :--- |
| [src/physics/schwarzschild.py](../src/physics/schwarzschild.py) | `TraceSummary`, `geodesic_acceleration`, `rk4_step`, `trace_rays_rk4`, `trace_ray_dop853`, `find_critical_impact_parameter` | NumPy/SciPy reference geodesic solver and analytical GR verification ($b_c$, 2PN deflection, angular momentum conservation) |
| [src/physics/diff_raytracer.py](../src/physics/diff_raytracer.py) | `geodesic_acceleration_torch`, `rk4_step_torch`, `_rk4_chunk`, `integrate_geodesics`, `compute_local_ray_transfer` | Batched differentiable PyTorch RK4 geodesic solver, event-based escape/capture termination, smooth horizon mask, and chunked checkpointing |
| [src/audit/variational.py](../src/audit/variational.py) | `geodesic_jacobians`, `_augmented_rhs`, `make_sachs_frame`, `integrate_variational_rk4`, `eval_ewa_jacobi_gaussian_beam` | Full $6 \times 6$ variational ODE solver ($\mathbf{A}_{xv}, \mathbf{A}_{vv}$), parallel-transported Sachs screen basis $\mathbf{E}(\lambda)$, and Sachs-Jacobi EWA beam kernel |
| [src/audit/independent_gt.py](../src/audit/independent_gt.py) | `_acc_np`, `render_independent_dopri5_view`, `build_independent_dopri5_dataset` | Independent SciPy `DOPRI5` (`RK45`) + cubic-Hermite 3-pt GL + $S\times S$ supersampled ground-truth generator |
| [src/audit/isolated_variants.py](../src/audit/isolated_variants.py) | `precompute_audit_cache`, `_eval_points_blended`, `_inv_det_3x3_sym`, `_eval_sachs_ewa_gl2`, `render_isolated_variant`, `train_and_eval_isolated` | Stage D controlled 7-variant ablation engine and analytical symmetric $3 \times 3$ cofactor inversion |
| [src/models/gaussian_field.py](../src/models/gaussian_field.py) | `quats_to_rotmats`, `GaussianScene`, `_analytic_segment_gaussian_integral`, `_curvature_aware_segment_eval`, `render_gaussians_straight`, `render_gaussians_curved` | Core 3D Gaussian representation and Stage A–C renderers (also supports live differentiable `mass` gradients) |
| [src/models/curved_ray_variants.py](../src/models/curved_ray_variants.py) | `generate_subpixel_rays`, `precompute_subray_cache`, `_eval_ewa_2d_beam`, `render_variant`, `train_and_eval_variant` | Unified Stage E runner supporting all 6 variants (`central_ray`, `explicit_subray_3x3`, `explicit_subray_5x5`, `isotropic_ewa`, `sachs_ewa`, `stage_c_local`) |
| [src/baselines/neural_field.py](../src/baselines/neural_field.py) | `FourierMLP`, `render_neural_field` | Random Fourier positional encoding (`num_freqs=6` or `8`) + `SiLU` MLP baseline queried densely at curved ray steps |
| [src/data/synthetic.py](../src/data/synthetic.py) | `Camera`, `make_lookat_camera`, `generate_camera_rays`, `eval_synthetic_field`, `render_ground_truth_view`, `build_synthetic_dataset` | Analytical 3D emission geometries (`warped_torus`, `thick_tilted_torus`, `double_helix_spiral`, `binary_spiral`) |
| [src/metrics.py](../src/metrics.py) | `compute_psnr`, `compute_ssim`, `compute_3d_metrics` | Held-out 2D view PSNR / $7\times 7$ SSIM and $28^3$ grid 3D Density MSE & Occupancy IoU ($\sigma > 0.2$) |
| [src/train.py](../src/train.py) | `_precompute_curved_rays`, `_precompute_straight_rays`, `_render_cached_gaussians`, `train_gaussian_model`, `train_neural_field_baseline`, `recover_mass_jointly` | Cached-ray optimization loops and joint scene + black-hole mass $M$ optimization |

---

## 2. Numerical Engineering Details

### Differentiable Adaptive Step Size (`_rk4_chunk`)
Inside `integrate_geodesics`, each adaptive step computes:

$$h_s = \operatorname{clamp}\!\left(c_{\text{step}} \cdot \|\mathbf{x}_s\|_2,\; h_{\min},\; h_{\max}\right)$$

Early testing revealed a **6.78% error** in $\partial \mathcal{L} / \partial M$ when $h_s$ was `.detach()`ed, because changing $M$ bends trajectories earlier, altering $\|\mathbf{x}_s\|_2$, which alters $h_s$ and the accumulated affine parameter. Keeping $h_s$ attached to PyTorch's autograd graph fixes the finite-difference gradient agreement to `< 1e-4` relative error (`tests/test_gradients.py`).

### Event-Based Termination vs. Fixed-Budget Truncation (Stage B Fix)
Stage A fixed $h_{\max} = 0.55$, which left outer rays ($R_{\text{cam}} = 13.0$) short of traversing the back side of the $r < 10.5$ emission volume after `26` coarse steps (`20.28 dB` PSNR). Stage B introduced outer adaptive stepping (`h_max = 1.4`) plus early termination masks when all active rays either:
- **Escape outward:** $r > r_{\text{escape}}$ (default `14.0`) AND $\mathbf{x} \cdot \mathbf{v} > 0$, or
- **Cross inside the horizon buffer:** $r < 0.85\,r_s$.

While the outer loop terminates early once all batched rays finish (cutting redundant outer-space steps), smooth horizon absorption $a_s = \prod_{j=0}^s \operatorname{sigmoid}((r_j - r_s)/\epsilon_h)$ preserves differentiability across $r = r_s$.

### Chunked Checkpointing
`integrate_geodesics(..., use_checkpoint=True, chunk_size=20)` wraps chunks of 20 RK4 steps with `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)`. Intermediate stage buffers (`k1..k4`) are discarded during forward execution and recomputed per chunk on backward pass, verified identical to unrolled autodiff to `atol=1e-8` in `test_checkpoint_matches_standard_autodiff`.

### Fast Closed-Form Symmetric $3 \times 3$ Inversion (`_inv_det_3x3_sym`)
Instead of calling batched `torch.linalg.inv` on thousands of $[M_{\text{active}}, K, 3, 3]$ effective covariance matrices $\boldsymbol{\Sigma}_{\text{eff}, k}$ during every EWA iteration on CPU, `isolated_variants.py` and `curved_ray_variants.py` compute exact symmetric $3\times 3$ cofactors, adjugate entries, and determinants inline in vectorized PyTorch arithmetic (clamping $\det > 10^{-10}$). Similarly, active-segment pre-filtering excludes empty outer segments ($r \ge 10.5$), keeping CPU iteration times practical (`~92 s` per 180-iteration EWA run on 12 CPU cores).

### Residual Memory & Engineering Limits
Precomputed ray caches still materialize dense float32 tensors over `[n_views * H * W, num_steps]`:
- For 10 `28×28` views (`100` steps), tensor cache memory is **21.68 MB** (`central_ray`), **93.46 MB** (`isotropic_ewa` / `sachs_ewa` / `stage_c_local` storing Sachs frames & $2\times 2$ Jacobi blocks), **195.14 MB** (`explicit_subray_3x3`), and **542.07 MB** (`explicit_subray_5x5`).
- In `explicit_subray_5x5` (`25` rays/pixel), rendering batches pixels sequentially to avoid exhausting CPU RAM, causing inference to take `6.94 s/view` on `28×28`. GPU custom kernels (CUDA / Warp) would remove this precomputed cache entirely by evaluating Gaussians inline inside geodesic marching.

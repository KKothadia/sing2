# Reconstruction Methods & Pipeline Design

This document describes the complete reconstruction pipeline implemented in [src/models/gaussian_field.py](../src/models/gaussian_field.py), [src/models/curved_ray_variants.py](../src/models/curved_ray_variants.py), [src/audit/isolated_variants.py](../src/audit/isolated_variants.py), and [src/train.py](../src/train.py).

![System Architecture](../figures/system_architecture.png)

---

## 1. End-to-End Reconstruction Pipeline

1. **Camera & Metric Setup:** Given multi-view 2D RGB images, known camera poses on a sphere of radius $R_{\text{cam}} = 13.0$ ($\text{FOV} = 50^\circ$), and Schwarzschild mass $M$ ($r_s = 2M$).
2. **Curved Geodesic Tracing (`integrate_geodesics` or `integrate_variational_rk4`):**
   - For fixed-$M$ reconstruction, curved trajectories and variational state matrices are **precomputed once** before optimization (`precompute_audit_cache`, `precompute_subray_cache`, or `_precompute_curved_rays`), leaving only vectorized Gaussian evaluation inside the training loop.
   - For joint mass recovery (`recover_mass_jointly`), `integrate_geodesics` runs inside the optimization loop with differentiable adaptive step sizes $h_s = \operatorname{clamp}(c_{\text{step}} \|\mathbf{x}_s\|_2, h_{\min}, h_{\max})$ and chunked gradient checkpointing so gradients flow into $\log M$.
3. **Scene Representation (`GaussianScene`):** $K$ anisotropic 3D Gaussians ($K=96$ in Stage D/E; $K=128$ in initial Stage A–C benchmarks) initialized in a spherical shell ($r \in [2.0, 6.5], y \in [-1.5, 1.5]$, scale `0.45`).
4. **Segment Filtering & Ray-Gaussian Interaction:** Only ray segments intersecting or near the active emission domain ($r < 10.5$, outside the event horizon) are evaluated. Segment optical depths and emission-weighted colors are accumulated front-to-back into pixel colors $\hat{\mathbf{I}}$.
5. **Optimization Objective:**
   $$\mathcal{L} = \operatorname{MSE}(\hat{\mathbf{I}}, \mathbf{I}) + 0.15\,\operatorname{L1}(\hat{\mathbf{I}}, \mathbf{I}) + 10^{-4}\,\frac{1}{K}\sum_{k=1}^K \sigma_k$$
   optimized with `Adam`.

---

## 2. Model Variants Evaluated in Stage E

To isolate the accuracy–compute trade-off of different ray-bundle approximations on identical optimization budgets, [src/models/curved_ray_variants.py](../src/models/curved_ray_variants.py) implements all six variants under one unified interface (`render_variant`):

| Variant Key | Geodesics / Pixel | Trajectory Approximation | Aperture / Beam Model | Key Question It Isolates |
| :--- | :---: | :--- | :--- | :--- |
| **`central_ray`** | 1 | Piecewise linear chord | Exact 1D `erf` integral (zero beam width) | Baseline curved-ray 3DGS |
| **`explicit_subray_3x3`** | 9 | 9 independent RK4 geodesics | Uniform $3 \times 3$ subpixel average of `erf` | Ground-truth-aligned finite-aperture accuracy (medium cost) |
| **`explicit_subray_5x5`** | 25 | 25 independent RK4 geodesics | Uniform $5 \times 5$ subpixel average of `erf` | Saturation check beyond $3 \times 3$ subpixel sampling |
| **`isotropic_ewa`** | 1 + variational | Osculating quadratic arc + 2-pt GL | Trace-matched scalar footprint $\frac{1}{2}\operatorname{tr}(\boldsymbol{\Sigma}_{\text{beam,2D}})\mathbf{I}_2$ | Contribution of **radial bundle expansion** without directional shear |
| **`sachs_ewa`** | 1 + variational | Osculating quadratic arc + 2-pt GL | Full anisotropic $\boldsymbol{\Sigma}_{\text{beam,2D}} = \sigma_{\text{pix}}^2 \mathbf{D}_{\text{safe}}\mathbf{D}_{\text{safe}}^T$ | Contribution of **anisotropic Sachs-Jacobi shear** vs. isotropic expansion |
| **`stage_c_local`** | 1 + local `da/dx` | Osculating quadratic arc + 2-pt GL | Historical Stage C single-step $\mathbf{J}_{\text{local}}$ + $\|\det \mathbf{J}\|^{-1/2}$ | Confirms why the naive Stage C Jacobian failed |

---

## 3. Design Details That Matter in Practice

### Numerical Stability Near $b \to b_c$: Overflow-Only Frobenius Guard
Near the photon sphere and critical impact parameter $b_c$, $\boldsymbol{\Phi}_{xv}$ grows rapidly, which can cause `float32` overflow in $\det \boldsymbol{\Sigma}_{\text{eff}, k}$. Stage E introduces an explicit overflow-only norm bound (`max_beam_radius`, default `25.0`):

$$\mathbf{D}_{\text{safe}} = \mathbf{D} \cdot \min\!\left(1,\; \frac{r_{\max}}{\sigma_{\text{pix}} \|\mathbf{D}\|_F + 10^{-12}}\right)$$

Setting $r_{\max} = 25.0\text{--}50.0$ prevents `NaN`/`Inf` blow-ups while clipping `0.00%` of normal segments at $M=0.5$ (`results/stage_e3_e4_audit.json`), whereas aggressive clipping ($r_{\max} = 1.5$) clips `3.43%` of active segments and drops `1.6 dB`.

### Explicit Subpixel Generation (`generate_subpixel_rays`)
For a pinhole image of resolution $(H, W)$ and grid size $G \in \{3, 5\}$, pixel $(i, j)$ is partitioned into $G^2$ cell-centered sub-offsets:

$$u_{i,g_x} = i + \frac{g_x + 0.5}{G}, \qquad v_{j,g_y} = j + \frac{g_y + 0.5}{G}, \qquad w = \frac{1}{G^2}$$

Using cell-centered subpixel integration aligns `explicit_subray_3x3`/`5x5` and `isotropic_ewa` / `sachs_ewa` with realistic finite-pixel sensor integration (`sigma_pix = rad(FOV) / W * 0.5`).

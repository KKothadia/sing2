# Known Limitations, Negative Results & Failure Modes

A major part of turning `sing2` into an honest public research artifact is documenting what **did not work**, where the variational EWA approximation breaks down, and what assumptions remain untested.

![Failure Cases and Limitations Summary](../figures/failure_cases.png)

---

## 1. Scientific Negative Results

### Negative Result 1: Stage C's Local Step Jacobian Did Not Work
In Stages A–C, I computed a single-step spatial Jacobian $\mathbf{J}_{\text{local}} = \mathbf{I}_3 + \frac{1}{2} h^2 \partial\mathbf{a}/\partial\mathbf{x}$ reset at every RK4 step, omitted velocity coupling $\mathbf{A}_{vv}$, warped 3D offsets longitudinally, and scaled optical depth by $|\det \mathbf{J}|^{-1/2}$. When I audited this mathematically and experimentally in Stage D:
- At periapsis of a grazing ray ($b=3.3, M=0.5$), $\mathbf{J}_{\text{local}}$ had singular values `[1.0067, 0.9966, 0.9966]` (`1.0101×` anisotropy) vs. **`7.969×` real accumulated Sachs Jacobi anisotropy**.
- Across every paired-seed benchmark in Stage D and Stage E (`stage_c_local`), its performance (`30.93 dB` vs. `30.87 dB` for `central_ray`) was statistically indistinguishable from zero (`+0.06 ± 0.28 dB`, n.s.).

### Negative Result 2: Anisotropic Sachs Shear vs. Trace-Matched Isotropic Bundle Expansion
Replacing Stage C's local Jacobian with the accumulated $2\times 2$ Sachs Jacobi map (`sachs_ewa`) produced genuine `+0.82` to `+2.56 dB` gains over `central_ray` on finite-aperture (`DOPRI5 3×3`) observations. However, **Stage E's trace-matched isotropic ablation (`isotropic_ewa`) matched or slightly outperformed `sachs_ewa`** on `thick_tilted_torus` (`32.74 ± 0.22 dB / 0.9002` IoU vs. `32.44 ± 0.32 dB / 0.8887` IoU), `double_helix_spiral` (`32.38` vs. `32.15 dB`), and `strong_0.85` curvature (`32.77` vs. `31.78 dB`), with `sachs_ewa` winning cleanly only on `warped_torus` (`35.90` vs. `35.75 dB`) and `64×64` (`33.86` vs. `33.77 dB`).

**Takeaway:** Most of single-ray EWA's advantage over `central_ray` comes from **modeling radial ray-bundle expansion** ($\frac{1}{2}\operatorname{tr}(\boldsymbol{\Sigma}_{\text{beam,2D}})$), not specifically from the anisotropic shear eigenvectors of $\mathbf{D}(\lambda)$—especially because our Gaussian primitives are coarse ($K=96$) and can partially absorb local directional mismatch across multi-view intersections.

---

## 2. Specific Failure Modes of Variational EWA

1. **Zero-Width Point-Ray Observations (`point_1x1`):**  
   When observations are traced with infinitesimally thin point rays (`supersample=1`), there is no finite-pixel averaging in the ground truth. Convolving Gaussians with a nonzero EWA beam footprint over-smooths edges, hurting PSNR by **`-6.25 ± 0.71 dB`** (`29.16 dB` vs. `35.41 dB` for `central_ray`).
2. **Weak Gravitational Curvature ($M = 0.20$):**  
   When curvature is weak, rays bend gently and bundle shear is small (`33.92 dB` for `central_ray` vs. `33.56 dB` for `sachs_ewa`, `-0.35 dB`), so the 2-point Gauss-Legendre discretization overhead and beam smoothing slightly trail exact `erf` chord integration.
3. **Aggressive Frobenius-Norm Clipping:**  
   Clipping $\sigma_{\text{pix}}\|\mathbf{D}\|_F$ too tightly (`max_beam_radius=1.5`) clips `3.43%` of active segments near the photon sphere and degrades PSNR by `-1.61 dB` (`31.07` vs. `32.68 dB` at `50.0`). Yet completely removing the guard causes `float32` `NaN`s in $\det \boldsymbol{\Sigma}_{\text{eff}}$ along grazing critical orbits ($b \to b_c$).
4. **Residual `-3.0` to `-3.3 dB` Gap Behind Explicit `3×3` Subrays:**  
   Even with exact variational $\mathbf{D}(\lambda)$, linearizing a pixel cone around one central trajectory cannot handle **non-linear ray splitting across caustics or the shadow rim**, where half of a pixel's subrays capture into the black hole ($r \le r_s$) and the other half orbit to hit the back of the torus. Explicit `3×3` subrays capture that nonlinear boundary directly (`35.77 dB` vs. `32.44–32.74 dB`).

---

## 3. Physics, Representation, and System Scope Limitations

- **Static Schwarzschild Metric Only:** Kerr spin ($a \neq 0$, frame dragging) and dynamic 4D evolving plasma (orbiting hotspots or accretion shocks) are not modeled.
- **Unmodeled Radiative Transfer Physics in Reconstruction:** While `dopri5_redshift` tested physical $g^3 = (1 - r_s/r)^{3/2}$ gravitational redshift mismatch in ground-truth generation, the inverse renderer omits special-relativistic Doppler beaming ($D^3$), gravitational redshift, magnetic fields, polarization, and synchrotron frequency dependence.
- **Synthetic Geometries & Fixed Primitive Budget ($K=96$ / $128$):** Evaluated only on four analytical 3D emission models—no real astrophysical datasets (such as EHT visibilities) or full GRMHD fluid snapshots, and no adaptive 3DGS splitting, cloning, or opacity-based pruning yet.
- **CPU-Only Execution & Dense Trajectory Caches:** All code runs on CPU (`torch 2.13.0+cpu`), which forces precomputed trajectory caches up to `542 MB` even at `28×28` (`5×5` subrays) and prevents scaling `explicit_subray_3x3`/`5x5` to `256²`–`512²` without GPU kernels.
- **Mass-$M$ Recovery Tested in Fixed-Trajectory Pilot Only:** End-to-end differentiable $\log M$ recovery was verified (`0.35 -> 0.5348`) under the Stage A–B renderer, and differentiable geodesic gradients are tested in `test_gradients.py`, but joint `(scene, M, camera pose)` optimization has not yet been wired through the Stage E `sachs_ewa` or `explicit_subray_3x3` renderers.

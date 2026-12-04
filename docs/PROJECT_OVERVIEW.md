# Project Overview

**Title:** Differentiable Curved-Ray 3D Reconstruction  
**Subtitle:** *An Investigation into Physics-Aware Volumetric Reconstruction using Curved Photon Trajectories and 3D Gaussian Representations*  
**Repository:** `https://github.com/KKothadia/sing2`  
**Prior Forward-Simulation Predecessor:** `https://github.com/KKothadia/singularity` (*Singularity* / `valiant-lovelace`)

---

## 1. What I Built

`sing2` is a self-contained PyTorch research framework for **inverse 3D volumetric reconstruction through curved Schwarzschild spacetime**. Given sparse 2D multi-view observations rendered along gravitationally lensed null geodesics around a non-rotating black hole ($r_s = 2M$, geometric units $G = c = 1$), the system optimizes an explicit 3D scene of anisotropic 3D Gaussians—and optionally the black hole mass $M$—by differentiating through a batched curved-ray volumetric renderer.

Across five development stages (Stages A–E), the repository grew to include:

1. **Validated Schwarzschild Null-Geodesic Physics Engine:** A CPU NumPy/SciPy reference integrator ([schwarzschild.py](../src/physics/schwarzschild.py)) and a batched differentiable PyTorch RK4 geodesic solver ([diff_raytracer.py](../src/physics/diff_raytracer.py)) with radius-adaptive stepping, event-based escape/capture termination, smooth horizon absorption, and chunked gradient checkpointing.
2. **Full $6 \times 6$ Variational Ray-Bundle Integrator:** Exact analytical acceleration Jacobians ($\mathbf{A}_{xv} = \partial\mathbf{a}/\partial\mathbf{x}$ and $\mathbf{A}_{vv} = \partial\mathbf{a}/\partial\mathbf{v}$) coupled to a parallel-transported screen basis $\mathbf{E}(\lambda)$ to compute the accumulated $2 \times 2$ **Sachs Jacobi map** $\mathbf{D}(\lambda)$ ([variational.py](../src/audit/variational.py)).
3. **Multiple Curved-Ray 3D Gaussian Renderers & Baselines:**
   - **Central-Ray 3DGS (`central_ray`):** Closed-form 1D `erf` optical-depth integration along piecewise chords of a single central geodesic per pixel ([gaussian_field.py](../src/models/gaussian_field.py), [curved_ray_variants.py](../src/models/curved_ray_variants.py)).
   - **Explicit Multi-Ray Subray 3DGS (`explicit_subray_3x3`, `explicit_subray_5x5`):** Traces 9 or 25 curved geodesics per finite pixel aperture with uniform cell-centered quadrature.
   - **Variational EWA Curved-Ray 3DGS (`isotropic_ewa`, `sachs_ewa`):** Traces 1 geodesic + variational bundle propagation per pixel and convolves 3D Gaussian covariances with the ray bundle's transverse spatial footprint via 2-point Gauss-Legendre osculating arcs.
   - **Baselines:** Straight-ray 3DGS ($M=0$), curved-ray implicit neural field (`FourierMLP` in [neural_field.py](../src/baselines/neural_field.py)), and the audited historical Stage C local-Jacobian formulation (`stage_c_local`).
4. **Independent High-Order Validation Pipeline:** An out-of-distribution ground-truth generator ([independent_gt.py](../src/audit/independent_gt.py)) powered by a 5th-order error-controlled Dormand-Prince (`DOPRI5`) solver and cubic-Hermite 3-point Gauss-Legendre quadrature, eliminating inverse-crime circularity.
5. **Automated Test & Benchmark Suite:** 23 numerical, gradient, physics, and variant-equivalence tests across 5 test modules ([tests/](../tests/)), plus reproducible Stage C, Stage D, and Stage E experiment scripts ([scripts/](../scripts/)).

---

## 2. Core Research Questions & Conclusions

| Question | What the Evidence Actually Shows |
| :--- | :--- |
| **Do curved geodesics matter compared to straight-ray 3DGS?** | **Yes—dramatically.** Ignoring lensing collapses Stage C 2D PSNR by `-10` to `-18 dB` and drops 3D IoU from `0.80–0.92` down to `0.17–0.48`. |
| **Do explicit 3D Gaussians improve over a curved neural field (`FourierMLP`)?** | **Yes for 3D geometry.** On `thick_tilted_torus` (`64×64`), curved-ray 3DGS achieves `0.899` 3D IoU and `0.00097` 3D Density MSE vs. `0.752` 3D IoU and `0.01023` MSE for `FourierMLP`, even when 2D PSNR is comparable. |
| **Did Stage C's local single-step `tidal_J` formulation work?** | **No.** Auditing it in Stage D showed it reset at every step (`1.010×` anisotropy vs. `7.969×` real accumulated bundle shear) and yielded zero statistically significant gain over uncorrected `erf` chord integration. |
| **Does accumulated $2 \times 2$ Sachs-Jacobi EWA improve finite-aperture reconstruction?** | **Yes over `central_ray` (+0.82 to +2.56 dB PSNR, +0.022 to +0.125 3D IoU on `DOPRI5 3×3`),** at **3.4×–9.9× faster training** and **2.1×–5.8× less cache memory** than explicit `3×3`/`5×5` subrays. |
| **Does anisotropic Sachs EWA beat trace-matched isotropic EWA?** | **Not consistently.** Trace-matched `isotropic_ewa` (`32.74 dB`) matches or slightly outperforms anisotropic `sachs_ewa` (`32.44 dB`) on `thick_tilted_torus`, showing that most of the single-ray EWA benefit comes from modeling radial bundle expansion rather than anisotropic shear alone. |
| **Where does single-ray EWA fail?** | On zero-width point-sampled rays (`point_1x1`, `-6.25 dB` blur penalty), weak curvature ($M=0.20$, `-0.35 dB`), aggressive Frobenius clipping ($r_{\max}=1.5$), and strong sub-pixel caustics where `explicit_subray_3x3` retains a `+3.0 to +3.3 dB` lead. |

---

## 3. Repository Structure

```text
sing2/
├── README.md                          # Main project narrative and entry point
├── requirements.txt                   # Minimal Python dependencies
├── CITATION.cff                       # Citation metadata
├── docs/                              # Consolidated 12-document technical reference
├── figures/                           # Release figures used in README and docs
├── results/                           # Saved JSON benchmark outputs & stage summary plots
├── scripts/                           # Benchmark runners, audits, and figure generators
├── src/
│   ├── physics/                       # Reference RK4/DOP853 & differentiable PyTorch RK4 solvers
│   ├── audit/                         # 6x6 variational ODE, Sachs Jacobi map, DOPRI5 GT, ablations
│   ├── models/                        # GaussianScene, Stage A-C renderers, Stage E subray/EWA variants
│   ├── baselines/                     # Curved-ray FourierMLP volumetric baseline
│   ├── data/                          # Synthetic 3D astrophysical emission geometries & cameras
│   ├── metrics.py                     # 2D (PSNR, SSIM) and 3D (Density MSE, IoU) evaluation
│   └── train.py                       # Cached-ray optimization & joint black-hole mass M recovery
└── tests/                             # 23 automated unit & physics validation tests
```

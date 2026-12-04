# Future Work

Based directly on the empirical findings and failure modes identified through Stage E, I plan to pursue the following concrete next steps—roughly ordered by priority.

---

## 1. End-to-End Differentiability Through Variational & Subray Paths
- **Current gap:** In `sing2`, joint black-hole mass recovery (`recover_mass_jointly`) works end-to-end through the central-ray RK4 integrator (`M_init = 0.35 -> 0.5348`), but Stage E's `explicit_subray_3x3`, `isotropic_ewa`, and `sachs_ewa` precompute geodesic caches for fixed $M$ and fixed camera poses.
- **Next step:** Enable end-to-end gradient flow $\partial\mathcal{L}/\partial(M, \text{camera poses}, \text{Gaussians})$ through both `explicit_subray_3x3` and `sachs_ewa` with chunked variational checkpointing, and benchmark joint parameter recovery under `DOPRI5 3×3` mismatch.

---

## 2. Custom GPU Kernels (CUDA / Warp / WebGPU-Inspired)
- **Current gap:** On CPU (`torch 2.13.0+cpu`), tracing 9–25 geodesics per pixel limits primary experiments to `28×28`–`64×64`, requires dense ray caches (`195–542 MB` for 10 `28×28` views), and makes `explicit_subray_5x5` take `~15 min` per seed.
- **Next step:** Move RK4 + $6\times 6$ variational propagation and spatial Gaussian BVH / tile culling into fused CUDA kernels (closing the systems loop back to the GPU architecture used in *Singularity*), eliminating precomputed ray caches and scaling to $K \ge 10{,}000$ Gaussians at $256^2\text{--}512^2$.

---

## 3. Adaptive Gaussian Density Control & Higher Primitive Resolution
- **Current gap:** Fixed $K=96$ primitive count likely explains part of why `isotropic_ewa` matches `sachs_ewa`—large coarse Gaussians cannot resolve sub-pixel caustic shear without under-fitting curvature.
- **Next step:** Add adaptive splitting, cloning, and low-opacity pruning (matching standard 3DGS density control) in curved-ray space and re-test whether finer anisotropic Gaussians (`K = 1,000–5,000`) let directional Sachs-Jacobi shear outperform isotropic bundle expansion.

---

## 4. Kerr Spacetime, Relativistic Radiative Transfer & Astrophysical Benchmarks
- **Physics extensions:** Generalize the 3D Cartesian Schwarzschild ODE to **Kerr** (spinning black holes with frame dragging $a \neq 0$) in Boyer-Lindquist or Kerr-Schild coordinates, and incorporate full special-relativistic Doppler beaming ($D^3$), gravitational redshift ($g^3$), and synchrotron emission-absorption inside the inverse renderer.
- **Realistic datasets:** Move beyond analytical tori and spirals to synthetic GRMHD fluid snapshots and Fourier interferometric visibility losses modeled after Event Horizon Telescope (EHT) observations.

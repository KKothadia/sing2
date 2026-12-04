# Research Motivation & Project Evolution

## 1. Origin: Forward Black-Hole Ray Tracing in WebGPU (*Singularity*)

This project did not start as an inverse-rendering or 3D Gaussian Splatting paper idea. It started with an interactive **forward** black-hole renderer I built earlier: [**Singularity** (`valiant-lovelace`)](https://github.com/KKothadia/singularity).

In *Singularity*, the 3D scene and spacetime geometry are **known ahead of time**:
- A flat Keplerian accretion disk lies in the equatorial plane ($y = 0$, $r \in [3\,r_s, 10\,r_s]$) around a Schwarzschild black hole ($r_s = 2M$).
- A Three.js / WebGPU fragment compute shader (`src/shaders/main.wgsl`, built with Three.js TSL `wgslFn`) launches one camera ray per screen pixel and integrates the 3D Cartesian Schwarzschild null-geodesic equation using 4th-order Runge-Kutta (RK4) with radius-adaptive stepping ($h = \operatorname{clamp}(0.02\,r \cdot \text{stepScale}, 0.015, 0.45)$).
- Along the bent trajectory, the shader tests equatorial plane crossings, evaluates procedural turbulent disk emission modulated by relativistic Doppler beaming ($D^3$) and gravitational redshift, and terminates either upon horizon capture ($r \le r_s$) or asymptotic escape into a procedural 3D grid-hashed starfield.
- To verify the shader physics, I wrote a paired CPU RK4 binary-search validator (`src/physics/math.ts`, `validateShadowRadius`), confirming the simulated black-hole shadow radius hit $2.5979\,r_s$ against the analytical critical impact parameter $b_c = \frac{3\sqrt{3}}{2} r_s \approx 2.5981\,r_s$ (`0.005%` error) while running interactively on an integrated GPU (`renderScale = 0.75`, `maxSteps = 250`).

Once the forward simulator worked, a natural question followed: **what happens when you flip this problem around?**

> *Instead of knowing the 3D plasma distribution and ray-tracing a 2D image of it, what if you only observe sparse 2D lensed images from a few viewpoints—can you differentiate backward through the curved photon paths to reconstruct the unknown 3D volumetric structure and even the black hole's mass $M$?*

---

## 2. Why I ChoseSchwarzschild Null Geodesics + Explicit 3D Gaussians

Two architectural decisions shaped `sing2`:

### Choice 1: Stick to General Relativistic Null Geodesics, Not Refractive Optics Approximations
A tempting shortcut in curved-ray graphics is to replace general relativistic geodesics with a scalar refractive index field $n(\mathbf{x})$ or simple spline bending. I deliberately rejected that shortcut and ported the exact Schwarzschild Cartesian null-geodesic ODE $\ddot{\mathbf{x}} = -\frac{3}{2} r_s \frac{\|\mathbf{x} \times \mathbf{v}\|^2}{r^5} \mathbf{x}$ directly from *Singularity* into Python/SciPy (`schwarzschild.py`) and batched PyTorch (`diff_raytracer.py`). Keeping the true GR equations meant the inverse solver had to confront real relativistic ray phenomena: photon-sphere winding at $r = 1.5\,r_s$, event-horizon capture inside $b_c$, primary plus secondary back-side images of the same 3D clump, and exponential trajectory divergence near the shadow boundary.

### Choice 2: Test Explicit 3D Gaussians Instead of Only Continuous MLPs
Recent black-hole emission tomography work (such as *BH-NeRF*, CVPR 2022, and *PI-DEF*, CVPR 2026) uses neural coordinate fields (MLPs) queried densely at every ray step. I wanted to test whether an explicit volumetric primitive representation—**anisotropic 3D Gaussians**—could recover cleaner 3D geometry under sparse views and gravitational lensing while retaining fast analytic segment evaluation on modest CPU hardware (I developed and benchmarked the entire pipeline on a 12-core CPU with no CUDA GPU).

---

## 3. From Naive Idea to Empirical Revision

My initial hypothesis (Stages A–C) was that pairing curved RK4 rays with a local second-order spatial Taylor Jacobian $\mathbf{J}_{\text{local}} = \mathbf{I} + \frac{1}{2} h^2 \partial\mathbf{a}/\partial\mathbf{x}$, a quadratic osculating arc, and $|\det \mathbf{J}|^{-1/2}$ density scaling would capture local tidal distortion cleanly.

However, systematic validation forced me to revise that hypothesis twice:

1. **Stage B (Solver Failure Under Coarse Budgets):** Early coarse-step experiments (`26` steps, `h_max=0.55`) collapsed PSNR to `20.28 dB` simply because rays ran out of integration steps before clearing the $r < 10.5$ volume. Adding outer adaptive stepping (`h_max=1.4`) and event-based termination solved the traversal failure (`35.22 dB`).
2. **Stage D (Mathematical Audit Disproved Stage C's Local Jacobian):** Testing Stage C's $\mathbf{J}_{\text{local}}$ against an independent 5th-order Dormand-Prince (`DOPRI5`) pipeline and full $6 \times 6$ variational ODE propagation revealed that resetting $\mathbf{J}_{\text{local}}$ at each step reduced anisotropy to `1.010×`—missing almost all of the true `7.969×` accumulated ray-bundle shear—and $|\det\mathbf{J}|^{-1/2}$ lacked physical justification for 1D point-ray density integrals. Empirically, Stage C's local Jacobian had zero significant effect (`+0.001 dB`).
3. **Stage E (Finite-Aperture Ray Bundles, Sachs-Jacobi EWA, and Explicit Subrays):** Replacing the broken local Jacobian with the accumulated $2 \times 2$ Sachs Jacobi map $\mathbf{D}(\lambda)$ inside an Elliptical Weighted Average (EWA) beam convolution produced consistent `+0.8` to `+2.6 dB` gains on finite-aperture (`DOPRI5 3×3`) pixels—yet comparing against trace-matched isotropic EWA (`32.74 dB` vs. `32.44 dB`) and explicit `3×3` subrays (`35.77 dB`) showed that **isotropic bundle expansion accounts for most of the EWA gain**, while variational EWA sits on an intermediate **compute–accuracy Pareto curve** between single-ray (`30.87 dB`, `38.9 s`) and explicit `3×3` subrays (`35.77 dB`, `314.4 s`).

That evolution—building on real forward physics, auditing my own math when preliminary experiments looked inconclusive, discarding a flawed local correction, and isolating what actually works—is the core story of this repository.

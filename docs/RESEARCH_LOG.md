# Research Log & Chronological Evolution

This log summarizes how `sing2` evolved from the *Singularity* (`valiant-lovelace`) forward WebGPU simulator through five iterative engineering and scientific-audit stages (`Stages A–E`), directly matching the repository's git commit history on `main`, `stage-d-audit`, and `stage-e-curved-ray-gaussian`.

---

## Pre-Stage: *Singularity* Forward WebGPU Ray Tracer (`valiant-lovelace`)
- **Codebase:** `https://github.com/KKothadia/singularity` (8 commits).
- **What I built:** Real-time browser Schwarzschild ray tracer using Three.js WebGPU + WGSL compute/fragment shaders (`src/shaders/main.wgsl`), rendering an equatorial accretion disk with Keplerian Doppler beaming ($D^3$), gravitational redshift, procedural starfield, and CPU RK4 shadow-radius verification (`2.5979 r_s` vs. `2.5981 r_s`, `0.005%` error).
- **Pivot:** Decided to flip the forward renderer into an **inverse 3D reconstruction engine**, sticking strictly to General Relativistic null geodesics rather than substituting refractive optics approximations.

---

## Initial Implementation (`8f2be5a`) & Stage A Documentation (`a6f2f2`) — 2026-12-03
- **What I built:**
  - Ported Schwarzschild Cartesian RK4 solver to NumPy/SciPy ([src/physics/schwarzschild.py](../src/physics/schwarzschild.py)) and differentiable PyTorch ([src/physics/diff_raytracer.py](../src/physics/diff_raytracer.py)) with chunked checkpointing and smooth horizon absorption.
  - Caught and fixed an initial **6.78% autodiff error** in $\partial\mathcal{L}/\partial M$ caused by detaching adaptive step sizes $h_s$.
  - Built `GaussianScene`, Straight-Ray 3DGS, Curved Neural Field (`FourierMLP`), Uncorrected Curved 3DGS, and an initial curvature-aware model with quadratic osculating arcs and a single-step `tidal_J`.
  - Early pilot results on `warped_torus` showed Straight-Ray 3DGS collapsing (`20.43 dB / 0.243` IoU) while Curved-Ray 3DGS reached `27.01 dB / 0.733` IoU, and joint black-hole mass optimization recovered $M = 0.5348$ from `M_init = 0.35` (`6.97%` error).
- **Stage A Docs:** Wrote comprehensive mathematical and engineering documentation prior to scaling experiments.

---

## Stage B: Solver Bug Fix & Numerical Validation (`f9a4a7f`) — 2026-12-03
- **Bug found:** Coarse-step (`26`-step, `h_max=0.55`) pilot runs collapsed to `20.28 dB` PSNR because outer camera rays ran out of fixed integration steps before crossing the back of the $r < 10.5$ emission volume.
- **Fix:** Added outer-space adaptive step relaxation (`h_max=1.4`) plus explicit event-based early termination (`r > 14.0` outward or `r < 0.85 * rs`). Coarse-step reconstruction jumped from **`20.28 dB` to `35.22 dB`**.
- **Tests:** Expanded automated suite from `7` to `14` passing validation tests covering `DOP853` step-size convergence, photon-sphere trajectories, and long-horizon $\mathbf{L}$ conservation.

---

## Stage C: Multi-Seed Scaling & Baseline Benchmarks (`7bfef6c`) — 2026-12-03
- **Protocol:** Established strict dev/test separation—tuning hyperparameters solely on `warped_torus`, then evaluating frozen across 3 held-out geometries (`thick_tilted_torus`, `double_helix_spiral`, `binary_spiral`), resolutions (`36²`, `64²`, `128²`), views (`6, 10, 20, 40`), curvatures ($M \in \{0.20, 0.50, 0.85\}$), and noise ($\sigma \in \{0.00, 0.02, 0.05\}$).
- **Observation that triggered the Stage D audit:** While curved-ray 3DGS strongly outperformed Straight-Ray 3DGS (`+10` to `+18 dB`) and `FourierMLP` (`+0.10` to `+0.21` 3D IoU), `Curved 3DGS (Ours)` (`stage_c_local`) scored almost identically to `Curved 3DGS (No Corr)` (`28.83` vs. `28.79 dB` on `thick_tilted_torus`), raising a serious mathematical red flag.

---

## Stage D: Mathematical Audit & Independent `DOPRI5` GT (`112988e`) — 2026-12-03
- **Root-cause diagnosis:**
  1. Derived and verified the exact $6 \times 6$ variational ODE ($\mathbf{A}_{xv}, \mathbf{A}_{vv}$) and parallel-transported $2 \times 2$ Sachs Jacobi map $\mathbf{D}(\lambda)$ ([src/audit/variational.py](../src/audit/variational.py)).
  2. Proved that Stage C's `tidal_J` reset to $\mathbf{I}_3$ each step (`1.0101×` anisotropy vs. `7.969×` real accumulated shear) and applied an unjustified $|\det\mathbf{J}|^{-1/2}$ scalar weight.
  3. Replaced Stage C's shared-solver dataset with an independent `DOPRI5` + cubic-Hermite 3-pt GL ground-truth pipeline ([src/audit/independent_gt.py](../src/audit/independent_gt.py)).
- **Key audit finding:** Across all paired point-ray tests, `stage_c_full` was confirmed null (`+0.001 ± 0.217 dB`, n.s.). Meanwhile, on finite-aperture `dopri5_3x3ss` observations, the newly derived accumulated **Sachs-Jacobi EWA** beat `uncorrected_erf` by **`+3.12 ± 0.50 dB` ($t = 17.2$)** and `+0.0692` 3D IoU.

---

## Stage E: Unified Evaluation, Explicit Subrays & Honest Attribution (`b8843a1`) — 2026-12-04
- **What I built:** Implemented explicit multi-ray finite-pixel baselines (`explicit_subray_3x3`, `explicit_subray_5x5`) and trace-matched `isotropic_ewa` alongside `central_ray`, `sachs_ewa`, and `stage_c_local` ([src/models/curved_ray_variants.py](../src/models/curved_ray_variants.py)), fixed near-critical `float32` overflow via an overflow-only Frobenius norm guard (`r_max = 25.0`), and ran E3/E4 convergence and multi-geometry/sweep benchmarks (23 passing tests).
- **Critical insight added in Stage E:** Comparing `sachs_ewa` (`32.44 dB`) directly against `isotropic_ewa` (`32.74 dB`) and `explicit_subray_3x3` (`35.77 dB`) showed that isotropic bundle expansion drives most of EWA's gain over `central_ray` (`30.87 dB`), positioning variational EWA as an intermediate **compute–accuracy Pareto compromise** (`3.4×–9.9×` faster than explicit subrays) rather than an accuracy replacement for `3×3` subrays.

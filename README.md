# Differentiable Curved-Ray 3D Reconstruction

**An Investigation into Physics-Aware Volumetric Reconstruction using Curved Photon Trajectories and 3D Gaussian Representations**

![Held-Out Visual Reconstruction Comparison](figures/reconstruction_comparison.png)

This repository implements an end-to-end differentiable 3D volumetric reconstruction pipeline in PyTorch for scenes observed along strongly curved light paths in **Schwarzschild spacetime** ($r_s = 2M$, geometric units $G = c = 1$). Given sparse 2D multi-view renders around a non-rotating black hole, I optimize explicit anisotropic 3D Gaussian primitives—and, in the central-ray pipeline, the black-hole mass $M$ itself—by differentiating through general-relativistic null-geodesic trajectories.

---

## 1. The Problem & Why Straight-Ray Reconstruction Fails

Standard 3D reconstruction methods (NeRF, 3D Gaussian Splatting) assume that light travels along Euclidean straight lines $\mathbf{x}(t) = \mathbf{o} + t\mathbf{d}$. Near a massive compact object, spacetime curvature bends photon trajectories violently:

- Rays passing near the **photon sphere** ($r_{\text{ph}} = 1.5\,r_s$) deflect by more than $90^\circ$, creating distorted primary emission alongside secondary lensed arches from the back side of an accretion structure.
- Rays entering inside the **critical impact parameter** ($b_c = \frac{3\sqrt{3}}{2}r_s \approx 2.5981\,r_s$) are captured by the event horizon, carving out the black-hole shadow.

When a straight-line 3DGS model tries to explain both a foreground torus and its gravitationally lensed secondary arch using Euclidean lines, triangulation breaks down completely: across held-out Stage C benchmarks (`64×64`, 10 training views), Straight-Ray 3DGS collapses to **`16.6–19.2 dB` PSNR** and **`0.21–0.37` 3D IoU**.

![Schwarzschild Null Geodesics Visualization](figures/geodesics_visualization.png)

---

## 2. How This Evolved from *Singularity* (`valiant-lovelace`)

This project began as an inverse-problem continuation of my earlier forward black-hole renderer, [**Singularity** (`valiant-lovelace`)](https://github.com/KKothadia/singularity):

![Project Evolution Diagram](figures/project_evolution.png)
*(Explanatory diagram contrasting the earlier forward WebGPU simulator with the inverse PyTorch pipeline; not an experimental output.)*

In *Singularity*, the 3D scene was known in advance: a flat equatorial Keplerian disk illuminated a procedural starfield through a WebGPU/WGSL RK4 null-geodesic shader (`src/shaders/main.wgsl`), verified against analytical general relativity via a CPU binary-search shadow validator (`2.5979 r_s` vs. `2.5981 r_s`, `0.005%` error). Once that forward physics engine worked reliably, I flipped the question:

> *Can we take sparse 2D lensed images rendered around a black hole and invert the general-relativistic ray tracer to recover the unknown 3D volumetric density field—and even the black-hole mass $M$—from scratch?*

Rather than replacing general relativity with simpler optical refractive-index approximations $n(\mathbf{x})$, I kept the exact 3D Cartesian Schwarzschild null-geodesic ODE:

$$\frac{d\mathbf{x}}{d\lambda} = \mathbf{v}, \qquad \frac{d\mathbf{v}}{d\lambda} = \mathbf{a}(\mathbf{x}, \mathbf{v}) = -\frac{3}{2}\, r_s\, \frac{\|\mathbf{x} \times \mathbf{v}\|_2^2}{r^5}\, \mathbf{x}$$

---

## 3. Method & Architecture

![System Architecture Diagram](figures/system_architecture.png)
*(Explanatory architecture overview; not an experimental output.)*

My pipeline in `sing2` pairs general-relativistic geodesic integration with explicit anisotropic 3D Gaussians (`GaussianScene`, `K = 96` in Stages C–E):

1. **Differentiable Curved Geodesic Solver ([src/physics/diff_raytracer.py](src/physics/diff_raytracer.py)):**  
   Integrates batched rays via 4th-order Runge-Kutta (RK4) with radius-adaptive stepping $h_s = \operatorname{clamp}(c_{\text{step}}\|\mathbf{x}_s\|_2, h_{\min}, h_{\max})$, event-based termination ($r > 14.0$ outward escape or $r < 0.85\,r_s$ horizon interior), differentiable horizon attenuation, and chunked gradient checkpointing. Keeping $h_s$ attached to the autograd graph proved critical: detaching $h_s$ in an early prototype caused a `6.78%` error in $\partial\mathcal{L}/\partial M$.
2. **Ray–Gaussian Interaction Formulations Evaluated ([src/models/curved_ray_variants.py](src/models/curved_ray_variants.py)):**
   - **Central-Ray (`central_ray`):** Evaluates 1 geodesic per pixel and integrates Gaussian density analytically along piecewise chords using the exact `erf` integral.
   - **Explicit Curved Subrays (`explicit_subray_3x3`, `explicit_subray_5x5`):** Traces 9 or 25 cell-centered geodesics per finite pixel aperture and averages composited pixel colors uniformly.
   - **Variational Ray-Bundle EWA (`sachs_ewa`, `isotropic_ewa`, [src/audit/variational.py](src/audit/variational.py)):** Traces **1 geodesic per pixel** alongside the exact $6 \times 6$ variational state transition matrix ($\mathbf{A}_{xv} = \partial\mathbf{a}/\partial\mathbf{x}$, $\mathbf{A}_{vv} = \partial\mathbf{a}/\partial\mathbf{v}$) and a parallel-transported orthonormal Sachs basis $\mathbf{E}(\lambda)$, yielding the accumulated **$2 \times 2$ Sachs Jacobi map** $\mathbf{D}(\lambda) = \mathbf{E}(\lambda)^T \boldsymbol{\Phi}_{xv}(\lambda) \mathbf{E}_0$. Convolving each 3D Gaussian with the pixel bundle's transverse covariance $\boldsymbol{\Sigma}_{\text{beam,2D}} = \sigma_{\text{pix}}^2 \mathbf{D}_{\text{safe}}\mathbf{D}_{\text{safe}}^T$ (or its trace-matched isotropic counterpart $\frac{1}{2}\operatorname{tr}(\boldsymbol{\Sigma}_{\text{beam,2D}})\mathbf{I}_2$) produces a volume-normalized EWA optical depth along a 2-point Gauss-Legendre osculating quadratic arc.
3. **Baselines:** Straight-Ray 3DGS ($M=0$), a curved-ray implicit neural field (`FourierMLP` in [src/baselines/neural_field.py](src/baselines/neural_field.py)), and the audited Stage C local-Jacobian model (`stage_c_local`).

![Accumulated Ray-Bundle Shear vs Stage C Local Jacobian](figures/ray_bundle_deformation.png)

---

## 4. Experimental Design & Eliminating Inverse-Crime Circularity

All experiments were designed with two methodological guardrails:

1. **Dev / Test Separation:** Scene hyperparameters (`K=96`, `Adam lr=0.035`, `180` iters) and ray integrator settings (`100` steps, `step_coeff=0.065`) were tuned strictly on a single dev geometry (`warped_torus`) in Stage C and frozen without retuning across three held-out test geometries (`thick_tilted_torus`, `double_helix_spiral`, `binary_spiral`).
2. **Independent `DOPRI5` Ground Truth ([src/audit/independent_gt.py](src/audit/independent_gt.py)):** An internal audit showed that Stage C's synthetic generator shared the inverse renderer's RK4 solver, smooth sigmoid horizon mask, and `1×1` point sampling. In Stages D and E, all primary benchmarks generate ground-truth images with an independent 5th-order error-controlled Dormand-Prince (`DOPRI5`, `rtol=1e-6`, `atol=1e-8`) solver, hard event termination, cubic-Hermite 3-point Gauss-Legendre quadrature, and cell-centered $3\times 3$ finite-pixel supersampling. All multi-seed runs report **mean ± std [95% Student's $t$ CI]** across paired random seeds.

---

## 5. Key Experimental Findings

### Stage E Core 6-Variant Isolation (`thick_tilted_torus`, `28×28`, `DOPRI5 3×3`, $n=5$ Paired Seeds)

| Variant | Geo/px | PSNR ± std [CI95] | SSIM | 3D IoU ± std [CI95] | Train (s) | Render (ms/view) | Cache (MB) | Paired $\Delta$PSNR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`central_ray`** | 1 | 30.87 ± 0.53 [0.66] | 0.9652 | 0.8668 ± 0.0157 [0.0195] | **38.9** | **279.3** | **21.68** | — |
| **`explicit_subray_3x3`** | 9 | **35.77 ± 0.14** [0.18] | **0.9804** | **0.9192 ± 0.0051** [0.0063] | 314.4 | 2518.3 | 195.14 | **+4.90±0.79** (sig) |
| **`explicit_subray_5x5`** | 25 | 34.99 ± 0.49 [0.61] | 0.9793 | 0.9184 ± 0.0045 [0.0056] | 918.9 | 6943.5 | 542.07 | **+4.12±0.82** (sig) |
| **`isotropic_ewa`** | 1+var | 32.74 ± 0.22 [0.27] | 0.9738 | 0.9002 ± 0.0108 [0.0134] | 92.4 | 676.2 | 93.46 | **+1.87±0.63** (sig) |
| **`sachs_ewa`** | 1+var | 32.44 ± 0.32 [0.39] | 0.9699 | 0.8887 ± 0.0102 [0.0126] | 92.9 | 633.7 | 93.46 | **+1.57±0.77** (sig) |
| **`stage_c_local`** | 1+loc | 30.93 ± 0.61 [0.76] | 0.9653 | 0.8633 ± 0.0168 [0.0208] | 41.0 | 386.7 | 93.46 | +0.06±0.28 (n.s.) |

![Accuracy vs Compute Pareto Tradeoff](figures/accuracy_vs_compute.png)

### Summary of What the Data Demonstrates
1. **Curved 3DGS vs. Baselines (Stage C, `64×64`, 5 seeds):** Curved-ray 3DGS beats Straight-Ray 3DGS by **`+10` to `+18 dB` PSNR** and **`+0.40` to `+0.70` 3D IoU** across all tested geometries, resolutions (`36²`–`128²`), view counts (`6`–`40`), curvatures ($M=0.20\text{--}0.85$), and noise levels ($\sigma \le 0.05$). Against a compute-matched curved `FourierMLP`, curved-ray 3DGS yields **`+0.10` to `+0.21` higher 3D IoU** and up to **`10×` lower 3D Density MSE** on `thick_tilted_torus` (`0.00097` vs. `0.01023`), even when smooth MLP interpolation slightly edges 2D PSNR (`30.25` vs. `28.83 dB`).
2. **EWA Variational Beam Splatting Occupies a Real Compute–Accuracy Pareto Niche (Stage E):** On finite-aperture `DOPRI5 3×3` observations across all four geometries (`warped_torus`, `thick_tilted_torus`, `double_helix_spiral`, `binary_spiral`), single-ray variational EWA improves over `central_ray` by **`+0.82` to `+2.56 dB` PSNR** and **`+0.022` to `+0.132` 3D IoU**, at **`3.4×–9.9×` faster training** and **`2.1×–5.8×` less trajectory cache memory** than explicit `3×3` / `5×5` subrays.
3. **Joint Mass-$M$ Recovery & Stage B Traversal Fix:** Under end-to-end differentiable RK4 (`recover_mass_jointly` in Stages A–B), optimizing from a `-30%` underestimate ($M_0 = 0.35$) recovered **`M = 0.5348`** (`6.97%` relative error vs. `M_gt = 0.50`) in `24.84 s` on CPU. Fixing Stage A's fixed `26`-step truncation with adaptive outer stepping (`h_max = 1.4`) and event termination lifted coarse-step PSNR from `20.28 dB` to **`35.22 dB`**.

![Multi-Geometry Generalization Results](figures/multi_geometry_results.png)

---

## 6. What Did Not Work & Honest Lessons Learned

One goal of publishing this repository cleanly is documenting negative results and boundaries rather than hiding them:

![Failure Cases and Limitations](figures/failure_cases.png)

- **Stage C's Local Single-Step Jacobian Was Flawed and Empirically Null:** My initial `tidal_J = I + 0.5 h² (da/dx)` + $|\det\mathbf{J}|^{-1/2}$ weight reset to $\mathbf{I}_3$ at every RK4 step, capturing only `1.010×` anisotropy against `7.969×` real accumulated Sachs shear, and $|\det\mathbf{J}|^{-1/2}$ lacked physical justification for 1D point-ray integrals. Paired Stage D and Stage E audits confirmed zero significant gain (`30.93 dB` vs. `30.87 dB`).
- **Isotropic Bundle Expansion Explains Most of the EWA Gain:** In Stage E, trace-matched `isotropic_ewa` (`32.74 dB / 0.9002` IoU) matched or slightly beat anisotropic `sachs_ewa` (`32.44 dB / 0.8887` IoU) on `thick_tilted_torus` and `double_helix_spiral` (`32.38` vs. `32.15 dB`), while `sachs_ewa` edged ahead on `warped_torus` (`35.90` vs. `35.75 dB`) and `64×64` (`33.86` vs. `33.77 dB`). With `K=96` coarse Gaussians, radial beam expansion matters more consistently than anisotropic shear orientation.
- **Explicit `3×3` Subrays Still Lead by `+3.0 dB` Near Caustics:** Linearizing a pixel bundle around one central geodesic cannot split rays across a shadow boundary; explicit multi-ray tracing retains a `+3.03` to `+3.33 dB` ceiling advantage on `thick_tilted_torus`.
- **Known Regimes Where EWA Hurts:** Zero-width `point_1x1` observations (`-6.25 dB` blur mismatch vs. `central_ray`), weak curvature $M=0.20$ (`-0.35 dB`), and overly tight Frobenius norm clipping (`max_beam_radius = 1.5`, `-1.61 dB`; solved by using an overflow-only guard `max_beam_radius = 25.0–50.0`).
- **Unmodeled Physics & CPU Constraints:** Everything here tests static synthetic scenes in non-rotating Schwarzschild spacetime without spin (Kerr), adaptive 3DGS splitting/pruning, Doppler/redshift inside the inverse model, or CUDA acceleration. Benchmarks ran on CPU (`torch 2.13.0+cpu`, 12 cores).

---

## 7. Quickstart, Verification & Reproducibility

### Installation
```bash
git clone https://github.com/KKothadia/sing2.git
cd sing2
pip install -r requirements.txt
```

### Run the 23 Automated Validation Tests
```bash
python -m pytest tests/ -v
```
This verifies analytical Schwarzschild invariants ($b_c$, 2PN deflection, angular momentum), PyTorch vs. SciPy `DOP853` trajectories, finite-difference gradient accuracy, chunked checkpoint equivalence, the $6 \times 6$ variational ODE + $2 \times 2$ Sachs Jacobi map against finite differences and 121-ray Monte Carlo pixel cones, and Stage E subpixel/EWA variant equivalence.

### Reproduce Benchmarks & Figures
```bash
# Summarize saved Stage C and Stage E tables/plots
python -m scripts.summarize_stage_c
python -m scripts.summarize_stage_e

# Run E3 solver/supersampling convergence & E4 Sachs-Jacobi bound audit
python -u -m scripts.audit_stage_e3_e4

# Regenerate all 8 figures in figures/
python -u -m scripts.generate_release_figures
```
Full multi-seed benchmark scripts (`scripts.run_experiments`, `scripts.run_stage_c_benchmarks`, `scripts.run_stage_d_audit`, `scripts.run_stage_e_benchmarks`) checkpoint incrementally into `results/`.

---

## 8. Repository Structure & Documentation Index

```text
sing2/
├── README.md                  # Research story, methods, key results & verification
├── requirements.txt           # Minimal runtime & test dependencies
├── CITATION.cff               # Software/research citation metadata
├── docs/                      # 12 focused technical documents
├── figures/                   # Explanatory diagrams & data-backed figures
├── results/                   # Saved Stage A–E JSON logs & plots
├── scripts/                   # Benchmark runners, audits & figure scripts
├── src/                       # Physics, variational ODE, Gaussians, baselines, GT & metrics
└── tests/                     # 23 automated unit, physics & gradient checks
```

### Technical Documentation (`docs/`)
- [Project Overview](docs/PROJECT_OVERVIEW.md) — Goals, deliverables, and module summary
- [Research Motivation](docs/RESEARCH_MOTIVATION.md) — From WebGPU forward ray tracing (*Singularity*) to inverse curved-ray 3DGS
- [Mathematical Formulation](docs/MATHEMATICAL_FORMULATION.md) — Schwarzschild ODE, $6 \times 6$ variational system, Sachs Jacobi map, and EWA integrals
- [Method](docs/METHOD.md) — Pipeline architecture, six Stage E model variants, and numerical guards
- [Implementation](docs/IMPLEMENTATION.md) — Codebase guide, autograd step-size fix, event termination, and closed-form $3\times 3$ inverse
- [Experiments](docs/EXPERIMENTS.md) — Scenes, dev/test split, independent `DOPRI5` GT, metrics, and compute exclusions
- [Results](docs/RESULTS.md) — Full Stage A–E quantitative tables and paired statistical tests
- [Limitations](docs/LIMITATIONS.md) — Negative findings, EWA failure regimes, and scope boundaries
- [Related Work](docs/RELATED_WORK.md) — Comparison against GRay, BH-NeRF, PI-DEF, Adjoint Nonlinear Ray Tracing, 3DGRT/3DGUT, and Xu et al.
- [Reproducibility](docs/REPRODUCIBILITY.md) — Hardware, software versions, random seeds, and exact commands
- [Research Log](docs/RESEARCH_LOG.md) — Chronological progression from Stages A through E
- [Future Work](docs/FUTURE_WORK.md) — End-to-end subray/EWA mass recovery, GPU kernels, adaptive density control, Kerr physics

---

## 9. Citation & License

If you build on this code or audit methodology, please refer to [CITATION.cff](CITATION.cff).

The original source code and documentation in this repository are released under the [MIT License](LICENSE) (`Copyright (c) 2026 Khushi Kothadia`). External dependencies listed in [requirements.txt](requirements.txt) remain under their own respective licenses.

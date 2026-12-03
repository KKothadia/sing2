# Project Overview

**Working Title:** *Differentiable Curved-Ray 3D Gaussian Splatting for Physics-Aware 3D Reconstruction*  
**Track:** Schwarzschild General Relativistic Null Geodesics (extending the *Singularity* WebGPU ray tracer)  
**Repository:** `c:\Users\Khushi\Desktop\My Projects\sing2` (remote: `https://github.com/KKothadia/sing2`)

---

## 1. Research Question & Objectives

**Core Research Question:**  
*Given sparse 2D observations generated along strongly curved light paths (Schwarzschild null geodesics), can a differentiable curved-ray 3D Gaussian Splatting (3DGS) renderer recover the underlying 3D emission/density field and physical metric parameters more accurately and efficiently than straight-ray 3DGS or curved-ray neural-field baselines?*

### Primary Objectives
1. **Validated Forward Physics:** Port and verify the Schwarzschild null-geodesic solver from `valiant-lovelace` (`src/physics/math.ts`) in Python/NumPy (`src/physics/schwarzschild.py`) against analytical GR benchmarks ($b_c$, 2PN deflection, angular momentum conservation) and high-order SciPy `DOP853`.
2. **Differentiable Curved-Ray Engine:** Build a batched PyTorch RK4 geodesic integrator (`src/physics/diff_raytracer.py`) with smooth horizon absorption and verified autodiff gradients (checked against central finite differences).
3. **Curvature-Aware 3DGS Formulation:** Model the interaction of anisotropic 3D Gaussians with curved geodesics using a 2-point Gauss-Legendre osculating quadratic arc and a local variational ray-transfer Jacobian $\mathbf{J}$ (`src/models/gaussian_field.py`).
4. **Controlled Synthetic Evaluation & Joint Parameter Recovery:** Benchmark against Straight-Ray 3DGS, Curved-Ray Neural Field (`FourierMLP`), and Uncorrected Curved-Ray 3DGS on both 2D held-out views (PSNR, SSIM) and 3D ground-truth volumetric grids (Density MSE, 3D IoU), as well as joint black-hole mass $M$ recovery.

---

## 2. System Architecture

```text
sing2/
├── docs/                           # Stage A technical documentation
├── scripts/
│   └── run_experiments.py          # End-to-end benchmark, ablations & stress tests
├── src/
│   ├── physics/
│   │   ├── schwarzschild.py        # CPU NumPy/SciPy reference RK4 & DOP853 solver
│   │   └── diff_raytracer.py       # Differentiable PyTorch RK4 + local ray-transfer Jacobian
│   ├── data/
│   │   └── synthetic.py            # Analytical 3D scenes & curved-ray GT dataset generator
│   ├── baselines/
│   │   └── neural_field.py         # Curved-ray Fourier-MLP volumetric baseline
│   ├── models/
│   │   └── gaussian_field.py       # GaussianScene + straight, uncorrected & curvature-aware renderers
│   ├── metrics.py                  # 2D (PSNR, SSIM) and 3D (Density MSE, IoU) metrics
│   └── train.py                    # Cached-ray vectorized training & joint mass-M recovery
├── tests/
│   ├── test_physics.py             # 4 forward-physics validation tests
│   └── test_gradients.py           # 3 finite-difference & checkpoint gradient tests
└── results/
    ├── benchmark_summary.json      # Recorded quantitative metrics
    ├── warped_torus_comparison.png # Qualitative comparison on warped_torus
    └── binary_spiral_sparse6.png   # Sparse-view (6-view) stress test on binary_spiral
```

### Data & Optimization Flow
1. **Fixed-Mass Stage (Cached Geodesics):** When black-hole mass $M$ is fixed, `src/train.py` precomputes curved RK4 trajectories $(\mathbf{p}_0, \mathbf{p}_1, \mathbf{v}_0, h)$ and local ray-transfer Jacobians $\mathbf{J}$ once per training set, enabling single-pass vectorized Gaussian evaluation across active segments ($r < 10.5$) for fast CPU optimization.
2. **Joint Physical Parameter Stage:** When $M$ is learnable (`recover_mass_jointly`), gradients flow end-to-end through `integrate_geodesics` and the volumetric rendering equation into $\log M$.

---

## 3. Current Progress

| Phase | Deliverable | Status |
| :--- | :--- | :--- |
| **Phase 0** | Literature audit & novelty statement | Completed (`docs/RELATED_WORK.md`) |
| **Phase 1** | CPU reference solver & 4 physics tests | Completed & Passing (`tests/test_physics.py`) |
| **Phase 2** | Differentiable PyTorch RK4 & 3 gradient tests | Completed & Passing (`tests/test_gradients.py`) |
| **Phase 3** | Synthetic datasets (`warped_torus`, `binary_spiral`) & baselines | Completed (`src/data/synthetic.py`, `src/baselines/neural_field.py`) |
| **Phase 4** | Curvature-aware 3DGS + ray-transfer Jacobian | Completed (`src/models/gaussian_field.py`) |
| **Phase 5–7** | Benchmarks, ablations, mass recovery & 6-view stress test | Completed (`results/benchmark_summary.json`) |
| **Stage A** | Full mathematical & engineering documentation | In Progress (`docs/*.md`) |

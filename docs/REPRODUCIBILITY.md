# Reproducibility Guide

This guide documents the software environment, hardware profile, random seeds, and exact commands needed to verify all tests and reproduce all tables and figures in `sing2`.

---

## 1. Software & Hardware Environment

- **Verified OS:** Windows (64-bit)
- **Verified Hardware:** 12 logical CPU cores (`torch.cuda.is_available() == False`)
- **Verified Python Version:** `3.12.9`
- **Dependencies (`requirements.txt`):**
  - `torch>=2.1.0` (verified with `2.13.0+cpu`)
  - `numpy>=1.26.0` (verified with `2.5.3`)
  - `scipy>=1.11.0` (verified with `1.18.0`)
  - `matplotlib>=3.8.0` (verified with `3.11.2`)
  - `pytest>=8.0.0` (verified with `8.3.2`)

### Setup
```bash
git clone https://github.com/KKothadia/sing2.git
cd sing2
pip install -r requirements.txt
```

---

## 2. Verification Suite (23 Automated Tests)

Run the complete test suite across all 5 test files:
```bash
python -m pytest tests/ -v
```
Expected result: **23 passed** across:
- [test_physics.py](../tests/test_physics.py) (`4` tests): critical impact parameter $b_c$ (`< 0.05%`), weak-field 2PN deflection (`< 2%`), angular momentum conservation (`< 1e-5`), RK4 vs. SciPy `DOP853` strong-lensing match (`< 1e-3 rad`).
- [test_gradients.py](../tests/test_gradients.py) (`3` tests): autodiff vs. central finite differences (`< 1e-4`), chunked checkpoint equivalence (`atol=1e-8`), local `da/dx` verification (`atol=1e-5`).
- [test_stage_b_validation.py](../tests/test_stage_b_validation.py) (`7` tests): adaptive stepping convergence vs. `DOP853`, long-horizon conservation, photon-sphere ($r = 1.5\,r_s$) stability, escape/capture/volume-crossing event flags, step-size stability.
- [test_stage_d1_variational.py](../tests/test_stage_d1_variational.py) (`4` tests): exact analytical Jacobians $\mathbf{A}_{xv}, \mathbf{A}_{vv}$ & tracelessness (`< 1e-14`), full-trajectory variational ODE vs. finite differences (`< 1e-4`), accumulated $2 \times 2$ Sachs Jacobi map (`atol=1e-4`), EWA beam vs. 121-ray Monte Carlo cone integral.
- [test_stage_e.py](../tests/test_stage_e.py) (`5` tests): cell-centered subpixel quadrature exactness, `central_ray` vs. `uncorrected_erf` equivalence, isotropic vs. Sachs EWA rotational symmetry & divergence, Frobenius norm bound behavior, end-to-end differentiable training across variants.

---

## 3. Reproducing Benchmarks, Audits & Figures

```bash
# 1. Early Stage A-B pilot benchmark & joint mass recovery (~11 min CPU)
python -u -m scripts.run_experiments

# 2. Stage C multi-seed, resolution, sparsity, curvature & noise benchmarks (resumes results/stage_c_results.json)
python -u -m scripts.run_stage_c_benchmarks
python -m scripts.summarize_stage_c

# 3. Stage D mathematical audit, independent DOPRI5 GT & 7-variant isolation (resumes results/stage_d_audit_results.json)
python -u -m scripts.run_stage_d_audit

# 4. Stage E3 convergence & E4 Sachs-Jacobi Frobenius bound audit
python -u -m scripts.audit_stage_e3_e4

# 5. Stage E full benchmark suite (resumes results/stage_e_results.json; long CPU run)
python -u -m scripts.run_stage_e_benchmarks
python -m scripts.summarize_stage_e

# 6. Regenerate all 8 release figures in figures/
python -u -m scripts.generate_release_figures
```

*Note on Stage E runtime:* All `run_stage_*` benchmark scripts checkpoint progressively to JSON so interrupted CPU runs resume cleanly without recomputing completed seeds. On a 12-core CPU, a single `explicit_subray_5x5` seed on `thick_tilted_torus` takes ~15 min (~75 min for 5 seeds), whereas `central_ray` takes ~39 s/seed and `isotropic_ewa` / `sachs_ewa` take ~92 s/seed.

---

## 4. Random Seeds & Frozen Hyperparameters

| Pipeline | Seeds | Hyperparameters |
| :--- | :---: | :--- |
| **Stage A–B Pilot (`run_experiments.py`)** | `42` | `K=128`, `lr=0.03`, `iters=160` (`150` spiral), `batch_rays=512`, `num_steps=56`, `step_coeff=0.045` |
| **Stage C Benchmarks (`run_stage_c_benchmarks.py`)** | `0..4` (`0..2` `128²`/sweeps) | `K=96`, `lr=0.035`, `iters=180`, `batch_rays=256`, `num_steps=100` (`130` at $M=0.85$), `step_coeff=0.065` |
| **Stage D Audit (`run_stage_d_audit.py`)** | `0..4` | Same `K=96` config; GT via `DOPRI5` (`rtol=1e-6, atol=1e-8`, cubic-Hermite 3-pt GL) |
| **Stage E Benchmarks (`run_stage_e_benchmarks.py`)** | `0..4` (`0..2` sweeps) | `K=96`, `lr=0.035`, `iters=180`, `batch_pixels=192`, `num_steps=100`, `step_coeff=0.065`, `max_beam_radius=25.0` |
| **Gaussian Scene Init** | per seed | Radial shell $r \in [2.0, 6.5]$, $y \in [-1.5, 1.5]$, `init_scale=0.45`, loss `MSE + 0.15*L1 + 1e-4*mean_opacity` |

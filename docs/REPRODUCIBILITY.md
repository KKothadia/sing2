# Reproducibility Guide

This document lists the verified software environment, hardware configuration, random seeds, and exact commands required to reproduce all physics tests, gradient checks, and benchmark results in `sing2`.

---

## 1. Verified Hardware & Software Environment

- **OS:** Windows (64-bit)
- **CPU:** 12 logical cores (`cuda: False`)
- **Python:** `3.12.9`
- **Verified Packages:**
  - `torch == 2.13.0+cpu`
  - `numpy == 2.5.3`
  - `scipy == 1.18.0`
  - `matplotlib == 3.11.2`
  - `pytest == 8.3.2`

### Installation
```bash
git clone https://github.com/KKothadia/sing2.git
cd sing2
pip install torch numpy scipy matplotlib pytest
```

---

## 2. Verification & Benchmark Commands

### Run Physics & Gradient Validation Suite (7 Tests)
```bash
python -m pytest tests/test_physics.py tests/test_gradients.py -v
```
Expected runtime: ~20 s on 12-core CPU. All 7 tests (`test_physics.py`: 4, `test_gradients.py`: 3) should pass.

### Run Full Benchmark, Ablations & Stress Tests
```bash
python -u -m scripts.run_experiments
```
Expected runtime: ~11 minutes on 12-core CPU (`torch+cpu`).  
Outputs written to:
- `results/benchmark_summary.json`
- `results/warped_torus_comparison.png`
- `results/binary_spiral_sparse6.png`

---

## 3. Seeds & Hyperparameters

| Experiment | Seed | Key Hyperparameters |
| :--- | :---: | :--- |
| **Gradient finite-diff check** | `0` | `float64`, `num_steps=45`, `step_coeff=0.04`, `eps=1e-6` |
| **Gaussian models (`warped_torus`)** | `42` | `K=128`, `iters=160`, `batch_rays=512`, `lr=0.03`, `num_steps=56`, `step_coeff=0.045` |
| **Neural Field (`warped_torus`)** | `42` | `num_freqs=6`, `hidden_dim=64`, `iters=200`, `batch_rays=512`, `lr=4e-3` |
| **Coarse-step ablation** | `42` | `K=128`, `iters=160`, `num_steps=26`, `step_coeff=0.095` |
| **Joint mass-$M$ recovery** | `42` | `M_init=0.35`, `M_gt=0.50`, `iters=40`, `batch_rays=192`, `lr_mass=0.04`, `lr_scene=0.01` |
| **Sparse-view (`binary_spiral`)** | `42` | `n_train=6`, `n_test=4`, `K=128`, `iters=150`, `batch_rays=512` |

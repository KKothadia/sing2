# Stage D — Experiment Design

This document details the experimental design used for Tasks 2–4 ([independent_gt.py](file:///C:/Users/Khushi/Desktop/My%20Projects/sing2/src/audit/independent_gt.py), [isolated_variants.py](file:///C:/Users/Khushi/Desktop/My%20Projects/sing2/src/audit/isolated_variants.py), [run_stage_d_audit.py](file:///C:/Users/Khushi/Desktop/My%20Projects/sing2/scripts/run_stage_d_audit.py)).

---

## 1. Shared Approximations Found in Stage C Synthetic Data

Inspecting [synthetic.py](file:///C:/Users/Khushi/Desktop/My%20Projects/sing2/src/data/synthetic.py) revealed three shared approximations between the Stage C ground-truth generator (`render_ground_truth_view`) and the inverse renderer:
1. **Identical ODE solver:** Both called `integrate_geodesics` (PyTorch RK4 with heuristic `h = clamp(step_coeff * r, h_min, h_max)`).
2. **Identical smooth horizon mask:** Both applied `sigmoid((r - rs) / horizon_eps)` rather than exact $r = r_s$ termination.
3. **Infinitesimal point-ray sampling:** Both sampled a single center ray per pixel (`supersample=1`), omitting finite pixel-aperture integration and relativistic redshift ($g^3$).

---

## 2. Independent Ground-Truth & Model-Mismatch Pipeline (Task 2)

To eliminate inverse-crime circularity, `src/audit/independent_gt.py` uses a completely separate **vectorized 5th-order error-controlled Dormand-Prince (`DOPRI5` / `RK45`)** solver (`rtol=1e-6, atol=1e-8`) with exact event termination ($r \le r_s$ and outward $r > 14.0$) and **cubic-Hermite 3-point Gauss-Legendre** volumetric quadrature on `thick_tilted_torus` (`28×28`, `10` train / `4` test views, $M=0.5$):

1. **`dopri5_point`:** Numerical solver & quadrature mismatch only (`supersample=1`).
2. **`dopri5_3x3ss`:** Finite pixel-aperture mismatch (`3×3` stratified sub-pixel supersampling, 9 rays/pixel).
3. **`dopri5_redshift`:** Physical model mismatch adding gravitational redshift attenuation $g^3 = (1 - r_s/r)^{3/2}$ omitted by the inverse model.

---

## 3. Contribution Isolation Matrix (Task 3)

On `thick_tilted_torus` (`36×36`, `10` train / `4` test views, `K=96`, `batch_rays=256`, `iters=180`, `lr=0.035`), we evaluate seven isolated variants across three curvature / step-budget regimes:
- **`strong_M0.85_step0.065`** ($M=0.85$, `step_coeff=0.065`, `num_steps=130`)
- **`moderate_M0.50_coarse0.14`** ($M=0.50$, `step_coeff=0.14`, `num_steps=75`)
- **`strong_M0.85_coarse0.14`** ($M=0.85$, `step_coeff=0.14`, `num_steps=95`)

| Variant | Chord / Arc | Quadrature | Jacobian | Det Weight | Isolates |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `uncorrected_erf` | Straight chord | Exact `erf` | None | None | Baseline |
| `uncorrected_gl2` | Straight chord | 2-pt GL | None | None | `erf` vs. 2-pt GL |
| `osculating_gl2` | Osculating arc | 2-pt GL | None | None | Curved arc sag |
| `osculating_gl3` | Osculating arc | 3-pt GL | None | None | Quadrature order (`GL3` vs `GL2`) |
| `stage_c_no_det` | Osculating arc | 2-pt GL | Local `tidal_J` | None | Local Jacobian warping |
| `stage_c_full` | Osculating arc | 2-pt GL | Local `tidal_J` | $\|\det \mathbf{J}\|^{-1/2}$ | Determinant weighting |
| `sachs_ewa_jacobi` | Osculating arc | 2-pt GL | Accumulated $2\times 2$ $\mathbf{D}(\lambda)$ | $\sqrt{\det\boldsymbol{\Sigma}_k / \det\boldsymbol{\Sigma}_{\text{eff}}}$ | Physically consistent EWA beam |

---

## 4. Statistical Validation Protocol (Task 4)

Every variant in Tasks 2 and 3 runs with **5 paired random seeds** (`[0, 1, 2, 3, 4]`, sharing identical Gaussian initializations and ray-batch sampling per seed). We report mean, sample std ($s$, `ddof=1`), and two-sided **95% Student's $t$ confidence intervals** ($\text{df}=4$, $t_{0.975,4} = 2.776$, half-width $= 2.776 \cdot s / \sqrt{5}$), alongside paired-difference 95% CIs ($\Delta = \text{variant} - \text{uncorrected\_erf}$) and paired $t$-statistics.

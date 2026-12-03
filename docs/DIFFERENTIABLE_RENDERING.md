# Differentiable Rendering & Gradient Validation

This document details how gradients flow through curved Schwarzschild geodesics in [diff_raytracer.py](file:///C:/Users/Khushi/Desktop/My%20Projects/sing2/src/physics/diff_raytracer.py) and how those gradients are validated in [test_gradients.py](file:///C:/Users/Khushi/Desktop/My%20Projects/sing2/tests/test_gradients.py).

---

## 1. Batched Differentiable RK4 Integration

`integrate_geodesics` evolves $N$ rays simultaneously as `[N, 3]` PyTorch tensors over $S$ RK4 steps (`num_steps`, default `56`–`80`), returning:
- `pos`: `[S+1, N, 3]` trajectory positions
- `vel`: `[S+1, N, 3]` trajectory velocities
- `alive`: `[S+1, N]` smooth horizon survival factor
- `h`: `[S, N]` adaptive step sizes

### Differentiating Through the Step-Size Schedule
At each step, the adaptive step size is computed as:

$$h_s = \operatorname{clamp}\!\left(c_{\text{step}} \cdot \|\mathbf{x}_s\|_2,\; h_{\min},\; h_{\max}\right)$$

**Important design lesson:** In an initial prototype, $h_s$ was detached from the autograd graph (`.detach()`). Finite-difference validation revealed a **6.78% discrepancy** in $\frac{\partial \mathcal{L}}{\partial M}$ (`-16.934` autodiff vs. `-15.859` finite difference) because perturbing $M$ alters $\mathbf{x}_s$, which alters $h_s$ and thus the total integrated affine parameter $\Lambda = \sum_s h_s$. Keeping $h_s$ **differentiable** (not detached) inside `_rk4_chunk` ensures PyTorch autodiff accounts for the exact step-size dependence, reducing the finite-difference discrepancy to $< 10^{-4}$ relative error.

### Smooth Horizon Absorption
A hard termination test (`if r < r_s: stop`) has zero derivative almost everywhere and infinite/undefined derivative at the event-horizon boundary $r = r_s = 2M$. To permit smooth optimization of physical parameters such as $M$, we replace hard capture with a cumulative differentiable survival probability:

$$a_s = \prod_{j=0}^{s} \sigma\!\left(\frac{\|\mathbf{x}_j\|_2 - r_s}{\epsilon_h}\right), \qquad \sigma(z) = \frac{1}{1 + e^{-z}}$$

with $\epsilon_h \in [0.015, 0.03]$. Outside the horizon ($r - r_s \gg \epsilon_h$), $a_s \to 1$; inside ($r < r_s$), $a_s \to 0$ smoothly attenuates downstream emission and transmittance.

---

## 2. Memory-Efficient Gradient Checkpointing & Trajectory Caching

We support two complementary strategies to keep CPU memory and runtime minimal:

1. **Chunked Gradient Checkpointing (`use_checkpoint=True`):**  
   `integrate_geodesics` groups steps into chunks of size `chunk_size` (default `20`) and wraps `_rk4_chunk` with `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)`. Intermediate RK4 stage activations (`k1..k4`, `p2..p4`) are discarded during the forward pass and recomputed per chunk during backpropagation, reducing peak activation memory from $O(S \cdot N)$ to $O((S/C + C) \cdot N)$.
2. **Cached-Ray Fixed-Mass Optimization (`src/train.py`):**  
   When black-hole mass $M$ and camera poses are fixed (Stage 1 scene recovery), the geodesic trajectories $(\mathbf{p}_0, \mathbf{p}_1, \mathbf{v}_0, h)$ and local ray-transfer Jacobians $\mathbf{J}$ are **invariant across optimization iterations**. Precomputing them once in `_precompute_curved_rays` eliminates all RK4 integration from the inner training loop, leaving only single-pass active-segment Gaussian/MLP evaluation.

---

## 3. Volumetric Emission-Absorption Compositing

Along each ray, segment optical depths $\tau_s$ (modulated by `mid_alive`) and segment colors $\mathbf{c}_s$ are composited front-to-back:

$$\alpha_s = 1 - e^{-\tau_s}, \qquad T_s = \prod_{j=0}^{s-1} (1 - \alpha_j + 10^{-8}), \qquad \hat{\mathbf{I}} = \sum_{s=0}^{S-1} T_s\, \alpha_s\, \mathbf{c}_s$$

For the `GaussianScene` model, $\tau_s$ and $\mathbf{c}_s$ are differentiable w.r.t. Gaussian means $\boldsymbol{\mu}_k$, log-scales $\log \mathbf{s}_k$, quaternions $\mathbf{q}_k$, raw opacities, raw colors, and (when `learn_mass=True`) $\log M$.

---

## 4. Gradient Validation (`tests/test_gradients.py`)

All three automated gradient tests pass in `float64` precision:
1. **`test_autodiff_matches_finite_differences`:** Compares $\frac{\partial \mathcal{L}}{\partial M}$ and directional derivatives $\nabla_{\mathbf{x}_0}\mathcal{L} \cdot \delta\mathbf{x}_0 + \nabla_{\mathbf{v}_0}\mathcal{L} \cdot \delta\mathbf{v}_0$ against central finite differences ($\epsilon = 10^{-6}$). Relative error is $< 10^{-4}$.
2. **`test_checkpoint_matches_standard_autodiff`:** Verifies that `use_checkpoint=True` produces identical forward loss (`atol=1e-10`) and identical gradients w.r.t. `mass`, `pos0`, and `vel0` (`atol=1e-8`) compared to unrolled autodiff.
3. **`test_local_ray_transfer_jacobian_matches_autodiff`:** Verifies the analytical tidal Jacobian $\mathbf{J}_{\text{tidal}} = \mathbf{I} + \frac{1}{2} h^2 \frac{\partial \mathbf{a}}{\partial \mathbf{x}}$ against central finite differences of the quadratic Taylor step $\mathbf{x}_{\text{next}} = \mathbf{x} + h\mathbf{v} + \frac{1}{2}h^2\mathbf{a}(\mathbf{x}, \mathbf{v})$ within `atol=1e-5`.

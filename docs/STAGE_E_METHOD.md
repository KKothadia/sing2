# Stage E — Curved-Ray 3D Gaussian Splatting Method

**Implementation:** [curved_ray_variants.py](file:///C:/Users/Khushi/Desktop/My%20Projects/sing2/src/models/curved_ray_variants.py), [variational.py](file:///C:/Users/Khushi/Desktop/My%20Projects/sing2/src/audit/variational.py), [diff_raytracer.py](file:///C:/Users/Khushi/Desktop/My%20Projects/sing2/src/physics/diff_raytracer.py).

---

## 1. Framework Overview

Curved-Ray 3D Gaussian Splatting reconstructs a continuous 3D volumetric emission-absorption field from sparse 2D views observed through curved Schwarzschild spacetime ($G=c=1$, $r_s = 2M$). The pipeline combines four components:

1. **Differentiable Null-Geodesic Integration:** Batched RK4 integration of $\ddot{\mathbf{x}} = -\frac{3}{2} r_s \frac{\|\mathbf{x}\times\mathbf{v}\|^2}{r^5}\mathbf{x}$ with radius-adaptive stepping ($h = \operatorname{clip}(c_{\text{step}} r, h_{\min}, h_{\max})$), smooth horizon absorption, and event-based termination ($r > r_{\text{escape}}$ outward or $r < 0.85 r_s$).
2. **Anisotropic 3D Gaussian Scene Representation:** $K$ volumetric Gaussians $(\boldsymbol{\mu}_k, \mathbf{s}_k, \mathbf{q}_k, \sigma_k, \mathbf{c}_k)$ with covariance $\boldsymbol{\Sigma}_k = \mathbf{R}_k \mathbf{S}_k^2 \mathbf{R}_k^T$.
3. **Physics-Informed Ray-Bundle Modeling (Sachs-Jacobi Map):** Coupled $6\times 6$ variational ODE integration yielding the accumulated $2\times 2$ Sachs Jacobi map $\mathbf{D}(\lambda)$ in a parallel-transported screen basis $\mathbf{E}(\lambda) = [\mathbf{e}_1(\lambda), \mathbf{e}_2(\lambda)]$.
4. **Curved-Ray Gaussian Interaction:** Osculating quadratic arc evaluation combined with 2D transverse ray-bundle EWA convolution along the curved trajectory.

---

## 2. Explicit Curved Subray Integration (Variants B & C)

For a pinhole camera of resolution $(H, W)$ and vertical field of view $\text{FOV}$, each pixel cell $(i, j)$ is partitioned into a uniform $G \times G$ cell-centered subpixel grid (`generate_subpixel_rays`). Each subray $m \in \{1, \dots, G^2\}$ traces an independent curved geodesic $\mathbf{x}_m(\lambda)$, integrates Gaussian optical depth analytically along each chord $\mathbf{p}_0 \to \mathbf{p}_1$ via the closed-form `erf` integral, composites front-to-back transmittance to produce $\hat{\mathbf{I}}_{p, m}$, and averages with uniform quadrature weights $w_m = G^{-2}$:

$$\hat{\mathbf{I}}_p = \sum_{m=1}^{G^2} \frac{1}{G^2}\, \hat{\mathbf{I}}_{p, m}$$

Explicit subrays serve as the high-accuracy finite-pixel baseline (`3×3` = 9 geodesics/pixel; `5×5` = 25 geodesics/pixel).

---

## 3. Sachs-Jacobi Map & Effective Pixel Footprint (Variants D & E)

To approximate finite-aperture ray-bundle integration using **one** central geodesic plus variational propagation per pixel, we propagate the $6\times 6$ state transition matrix $\boldsymbol{\Phi}(\lambda) = \frac{\partial(\mathbf{x}(\lambda), \mathbf{v}(\lambda))}{\partial(\mathbf{x}_0, \mathbf{v}_0)}$ alongside $(\mathbf{x}, \mathbf{v})$:

$$\frac{d\boldsymbol{\Phi}}{d\lambda} = \begin{bmatrix}\mathbf{0}_3 & \mathbf{I}_3 \\ \mathbf{A}_{xv} & \mathbf{A}_{vv}\end{bmatrix}\boldsymbol{\Phi}, \qquad \boldsymbol{\Phi}(0) = \mathbf{I}_6$$

where $\mathbf{A}_{xv} = \partial\mathbf{a}/\partial\mathbf{x}$ and $\mathbf{A}_{vv} = \partial\mathbf{a}/\partial\mathbf{v} = 2\kappa\,\mathbf{x}(\mathbf{L}\times\mathbf{x})^T$. Simultaneously, an orthonormal screen basis $\mathbf{E}(\lambda) \perp \hat{\mathbf{v}}(\lambda)$ is parallel-transported via $\dot{\mathbf{e}}_a = -\frac{\mathbf{e}_a \cdot \mathbf{a}}{\|\mathbf{v}\|^2}\mathbf{v}$ (with Gram-Schmidt re-orthonormalization). The $2\times 2$ Sachs Jacobi map is:

$$\mathbf{D}(\lambda) = \mathbf{E}(\lambda)^T \boldsymbol{\Phi}_{xv}(\lambda) \mathbf{E}_0, \qquad \mathbf{D}(0) = \mathbf{0}_{2\times 2}$$

For a pixel angular standard deviation $\sigma_{\text{pix}}$ ($\text{FOV}/(2W)$ in radians), the ray bundle's 2D transverse spatial covariance at $\lambda$ is:

$$\boldsymbol{\Sigma}_{\text{beam,2D}}(\lambda) = \sigma_{\text{pix}}^2\,\mathbf{D}_{\text{safe}}(\lambda)\mathbf{D}_{\text{safe}}(\lambda)^T$$

### Trace-Matched Isotropic EWA (Variant D) vs. Sachs-Jacobi EWA (Variant E)
- **Sachs-Jacobi EWA (Variant E):** Uses the full anisotropic $\boldsymbol{\Sigma}_{\text{beam,2D}}(\lambda)$:
  $$\boldsymbol{\Sigma}_{\text{eff}, k}(\lambda) = \boldsymbol{\Sigma}_k + \mathbf{E}(\lambda)\,\boldsymbol{\Sigma}_{\text{beam,2D}}(\lambda)\,\mathbf{E}(\lambda)^T$$
- **Trace-Matched Isotropic EWA (Variant D):** Replaces $\boldsymbol{\Sigma}_{\text{beam,2D}}$ with $\frac{1}{2}\operatorname{tr}(\boldsymbol{\Sigma}_{\text{beam,2D}})\,\mathbf{I}_2$, preserving the exact mean squared transverse beam radius (radial bundle expansion) while removing all anisotropic gravitational shear.

Convolving the 3D Gaussian with the 2D transverse beam yields the normalized optical-depth contribution at 2-point Gauss-Legendre nodes $\mathbf{x}_q$ along the osculating quadratic arc $\mathbf{x}(t) = (1-t)\mathbf{p}_0 + t\mathbf{p}_1 - \frac{1}{2}t(1-t)h^2\mathbf{a}_{\text{mid}}$:

$$\Delta\tau_k = \frac{1}{2}\Delta s\,\sigma_k \sum_{q=1}^2 \sqrt{\frac{\det\boldsymbol{\Sigma}_k}{\det\boldsymbol{\Sigma}_{\text{eff}, k}}} \exp\!\left(-\frac{1}{2}(\mathbf{x}_q - \boldsymbol{\mu}_k)^T \boldsymbol{\Sigma}_{\text{eff}, k}^{-1} (\mathbf{x}_q - \boldsymbol{\mu}_k)\right)$$

evaluated via exact closed-form $3\times 3$ cofactor inversion (`_inv_det_3x3_sym`).

---

## 4. Frobenius-Norm Overflow Bound & Limitations

Near critical trajectories ($b \to b_c$), $\boldsymbol{\Phi}_{xv}$ grows exponentially, which can overflow `float32` $\det(\boldsymbol{\Sigma}_{\text{eff}})$ at coarse step sizes. We apply an overflow-only Frobenius-norm cap:

$$\mathbf{D}_{\text{safe}} = \mathbf{D} \cdot \min\!\left(1,\; \frac{r_{\max}}{\sigma_{\text{pix}}\|\mathbf{D}\|_F}\right)$$

- **Sensitivity Audit (`results/stage_e3_e4_audit.json`):** An aggressive cap ($r_{\max} = 1.5$) clipped **3.43%** of active segments and degraded PSNR to `31.07 dB` (`0.8782` 3D IoU). Relaxing to an overflow-only guard ($r_{\max} = 25.0$–$50.0$) reduced clipping at $M=0.5$ to **0.00%** and improved reconstruction to **`32.68 dB` / `0.8964` 3D IoU**.
- **Approximations & Limitations:**
  1. Single-Gaussian-per-segment beam convolution assumes the ray bundle stays approximately linear across each individual Gaussian's width; strongly curved sub-pixel caustics where different subrays hit opposite sides of a shadow are better captured by explicit multi-ray integration (`3×3` / `5×5`).
  2. When observations are zero-width point rays (`1×1`), EWA beam convolution introduces artificial blur (`-6.25 dB` vs. `central_ray`).

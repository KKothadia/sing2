# Stage D — Mathematical Audit

**Scope:** Theoretical and numerical audit of the curved-ray Gaussian formulation in `sing2` (`stage-d-audit` branch; audit implementation in [variational.py](file:///C:/Users/Khushi/Desktop/My%20Projects/sing2/src/audit/variational.py) and [test_stage_d1_variational.py](file:///C:/Users/Khushi/Desktop/My%20Projects/sing2/tests/test_stage_d1_variational.py)).

---

## 1. Full Variational Equations for the Schwarzschild System

Our ray integrator evolves the 6D phase-space state $\mathbf{z}(\lambda) = (\mathbf{x}(\lambda), \mathbf{v}(\lambda)) \in \mathbb{R}^6$ under:

$$\frac{d\mathbf{x}}{d\lambda} = \mathbf{v}, \qquad \frac{d\mathbf{v}}{d\lambda} = \mathbf{a}(\mathbf{x}, \mathbf{v}) = \kappa(r)\,\|\mathbf{L}\|_2^2\,\mathbf{x}$$

where $\mathbf{L} = \mathbf{x} \times \mathbf{v}$, $r = \|\mathbf{x}\|_2$, and $\kappa(r) = -\frac{3}{2} r_s r^{-5}$.

Differentiating the ODE with respect to initial state perturbations $\delta\mathbf{z}_0 = (\delta\mathbf{x}_0, \delta\mathbf{v}_0)$ yields the exact $6 \times 6$ variational ODE for the **state transition matrix** $\boldsymbol{\Phi}(\lambda) = \frac{\partial(\mathbf{x}(\lambda), \mathbf{v}(\lambda))}{\partial(\mathbf{x}_0, \mathbf{v}_0)}$:

$$\frac{d\boldsymbol{\Phi}}{d\lambda} = \begin{bmatrix} \mathbf{0}_3 & \mathbf{I}_3 \\ \mathbf{A}_{xv}(\mathbf{x}, \mathbf{v}) & \mathbf{A}_{vv}(\mathbf{x}, \mathbf{v}) \end{bmatrix} \boldsymbol{\Phi}, \qquad \boldsymbol{\Phi}(0) = \mathbf{I}_6$$

with closed-form $3 \times 3$ blocks:

$$\mathbf{A}_{xv} \equiv \frac{\partial \mathbf{a}}{\partial \mathbf{x}} = \kappa\|\mathbf{L}\|_2^2\,\mathbf{I}_3 - \frac{5\kappa\|\mathbf{L}\|_2^2}{r^2}\,\mathbf{x}\mathbf{x}^T + 2\kappa\,\mathbf{x}(\mathbf{v}\times\mathbf{L})^T$$

$$\mathbf{A}_{vv} \equiv \frac{\partial \mathbf{a}}{\partial \mathbf{v}} = 2\kappa\,\mathbf{x}(\mathbf{L}\times\mathbf{x})^T$$

### Phase-Space Volume Conservation (Liouville Invariant)
Notice that $\operatorname{tr}(\mathbf{A}_{vv}) = 2\kappa\, \mathbf{x} \cdot (\mathbf{L} \times \mathbf{x}) \equiv 0$. Consequently, the full $6\times 6$ system matrix has zero trace, so $\det\boldsymbol{\Phi}(\lambda) = 1$ along exact trajectories (verified to $< 10^{-14}$ in `test_acceleration_jacobians_da_dx_da_dv_and_traceless`).

### Complete-Trajectory Finite-Difference Verification
Propagating $\boldsymbol{\Phi}(\lambda)$ alongside RK4 over a complete 85-step trajectory ($\mathbf{x}_0 = (13.0, 3.6, 0.4)$, $\lambda_{\text{end}} = 21.25$) matches central finite differences of `integrate_geodesics` across all 36 entries of $\boldsymbol{\Phi}(\lambda_{\text{end}})$ with relative Frobenius error $< 10^{-4}$ (`test_full_trajectory_variational_matches_finite_differences`).

---

## 2. Local $3\times 3$ Step Jacobian vs. Accumulated Ray-Bundle Deformation

Stage C's `compute_local_ray_transfer` computed only a **single-step spatial Jacobian** reset to $\mathbf{I}_3$ at every RK4 step:

$$\mathbf{J}_{\text{local}}(h) = \mathbf{I}_3 + \frac{1}{2} h^2 \mathbf{A}_{xv}$$

In contrast, for a pinhole camera at fixed $\mathbf{x}_0$ ($\delta\mathbf{x}_0 = \mathbf{0}$), a pixel's ray bundle varies in initial direction $\delta\mathbf{v}_0$, so the **actual spatial ray-bundle deformation** at $\lambda$ is the **accumulated** $3\times 3$ block $\boldsymbol{\Phi}_{xv}(\lambda) = \frac{\partial \mathbf{x}(\lambda)}{\partial \mathbf{v}_0}$ governed by $\ddot{\boldsymbol{\Phi}}_{xv} = \mathbf{A}_{xv}\boldsymbol{\Phi}_{xv} + \mathbf{A}_{vv}\dot{\boldsymbol{\Phi}}_{xv}$.

**Quantitative Audit Measurement** (`b = 3.3, M = 0.5, r_min = 2.5936`, 90 steps at `h = 0.22`):
- **Stage C's $\mathbf{J}_{\text{local}}$ at periapsis:** singular values `[1.0067, 0.9966, 0.9966]`, anisotropy **`1.0101×`**, $\det \mathbf{J}_{\text{local}} = 0.99997$.
- **Accumulated normalized Sachs map $\mathbf{D}(\lambda)/\lambda$:** singular values `[4.0708, 0.5108]`, anisotropy **`7.969×`**.

**Conclusion:** Resetting $\mathbf{J}_{\text{local}}$ at each step reduced the Stage C Jacobian to a **~1% perturbation of $\mathbf{I}_3$**, discarding almost 100% of the real gravitational tidal shear accumulated across the curved trajectory.

---

## 3. Appropriate $2\times 2$ Screen-Space Sachs Jacobi Map

Along a ray with velocity $\mathbf{v}(\lambda)$, let $\mathbf{E}(\lambda) = [\mathbf{e}_1(\lambda), \mathbf{e}_2(\lambda)] \in \mathbb{R}^{3\times 2}$ be an orthonormal screen basis perpendicular to $\hat{\mathbf{v}}(\lambda)$ parallel-transported via:

$$\frac{d\mathbf{e}_a}{d\lambda} = -\frac{\mathbf{e}_a \cdot \mathbf{a}}{\|\mathbf{v}\|_2^2}\,\mathbf{v}, \qquad a \in \{1, 2\}$$

Projecting initial camera tangent-plane angles $\mathbf{E}_0$ through $\boldsymbol{\Phi}_{xv}(\lambda)$ onto the local screen plane gives the **$2\times 2$ Sachs Jacobi map**:

$$\mathbf{D}(\lambda) = \mathbf{E}(\lambda)^T\, \boldsymbol{\Phi}_{xv}(\lambda)\, \mathbf{E}_0 \in \mathbb{R}^{2\times 2}$$

In `test_sachs_screen_jacobi_map_and_local_vs_accumulated_audit`, $\mathbf{D}(\lambda)$ matches finite-difference transverse separations of neighboring camera rays within `atol=1e-4`.

---

## 4. Audit of $|\det \mathbf{J}|^{-1/2}$ Weighting & Gaussian Physical Quantity

Each primitive in `GaussianScene` stores a **volumetric emission-absorption density** $\sigma_k$ (optical depth per unit path length, $\text{length}^{-1}$), so along a single infinitesimally thin ray $\mathbf{x}(s)$, the exact physical line integral is:

$$\tau = \int \sum_k \sigma_k \exp\!\left(-\frac{1}{2}(\mathbf{x}(s) - \boldsymbol{\mu}_k)^T \boldsymbol{\Sigma}_k^{-1} (\mathbf{x}(s) - \boldsymbol{\mu}_k)\right) ds$$

### Errors Identified in Stage C's Formulation
1. **Unjustified $|\det \mathbf{J}_{\text{local}}|^{-1/2}$ factor:** For a 1D point-sampled ray in a 3D density field, there is **no** Jacobian change-of-variables factor multiplying $\sigma_k$; multiplying density by $|\det \mathbf{J}|^{-1/2}$ violates conservation of optical depth along a single ray. (Stage C escaped visible harm only because $\det \mathbf{J}_{\text{local}} \approx 0.99997$.)
2. **Erroneous 3D offset warping $\mathbf{J}_{\text{local}}(\mathbf{x}_q - \boldsymbol{\mu}_k)$:** Applying a 3D step Jacobian directly to world-space offsets distorts longitudinal arc-length spacing already accounted for by $ds$, rather than warping the ray bundle's **transverse 2D pixel footprint**.

### Physically Consistent Replacement: 2D Sachs-Jacobi EWA Beam Convolution
When a pixel has finite angular covariance $\boldsymbol{\Sigma}_{\text{pix}} = \sigma_{\text{pix}}^2 \mathbf{I}_2$ (finite-aperture observation or anti-aliased splatting), the ray bundle's transverse spatial covariance at $\lambda$ is $\boldsymbol{\Sigma}_{\text{beam}}(\lambda) = \mathbf{D}(\lambda)\,\boldsymbol{\Sigma}_{\text{pix}}\,\mathbf{D}(\lambda)^T$. Convolving the 3D Gaussian $\mathcal{N}(\boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k)$ with this 2D transverse beam gives:

$$\boldsymbol{\Sigma}_{\text{eff}, k}(\lambda) = \boldsymbol{\Sigma}_k + \mathbf{E}(\lambda)\,\boldsymbol{\Sigma}_{\text{beam}}(\lambda)\,\mathbf{E}(\lambda)^T, \qquad w_{\text{norm}} = \sqrt{\frac{\det \boldsymbol{\Sigma}_k}{\det \boldsymbol{\Sigma}_{\text{eff}, k}(\lambda)}}$$

In `test_ewa_jacobi_gaussian_matches_monte_carlo_ray_bundle`, this formulation reduces error against a 121-ray Monte Carlo pixel-cone integral by $> 2\times$ compared to point-sampled rays.

---

## 5. Identified Missing Terms, Approximations & Failure Modes

1. **Missing $\mathbf{A}_{vv} = \partial\mathbf{a}/\partial\mathbf{v}$ in Stage C:** Stage C omitted velocity sensitivity entirely.
2. **Near-critical exponential growth overflow:** Near $b \to b_c$, $\boldsymbol{\Phi}_{xv}$ grows exponentially, causing $\det(\boldsymbol{\Sigma}_{\text{eff}})$ to overflow `float32` (`NaN` observed at `step_coeff=0.14` prior to adding $\|\mathbf{D}\|_F$ clamping).
3. **Point-ray vs. finite-aperture mismatch:** On point-sampled synthetic datasets (`supersample=1`), there is no pixel-cone averaging in the observations, so EWA beam convolution introduces over-smoothing mismatch; it is beneficial specifically when observations integrate over finite pixel apertures (`supersample=3`).

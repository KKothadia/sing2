# Mathematical Formulation

This document derives the Schwarzschild null-geodesic dynamics, the exact $6 \times 6$ variational ODE, the accumulated $2 \times 2$ Sachs Jacobi map, and the curved-ray 3D Gaussian optical-depth integrals used in `sing2`.

---

## 1. Schwarzschild Spacetime & 3D Null-Geodesic ODE

In geometric units ($G = c = 1$), a non-rotating, spherically symmetric black hole of mass $M$ has event-horizon (Schwarzschild) radius:

$$r_s = 2M$$

with the static spherically symmetric line element:

$$ds^2 = -\left(1 - \frac{r_s}{r}\right) dt^2 + \left(1 - \frac{r_s}{r}\right)^{-1} dr^2 + r^2 \left(d\theta^2 + \sin^2\theta\, d\phi^2\right)$$

Because the metric is static and spherically symmetric, any null geodesic ($ds^2 = 0$) lies in a single orbital plane passing through the origin, conserving specific angular momentum $\mathbf{L} = \mathbf{x} \times \mathbf{v}$. Eliminating coordinate singularities at the poles via 3D Cartesian coordinates $\mathbf{x}(\lambda) \in \mathbb{R}^3$ and affine-like parameter $\lambda$ gives the second-order ODE:

$$\frac{d\mathbf{x}}{d\lambda} = \mathbf{v}, \qquad \frac{d\mathbf{v}}{d\lambda} = \mathbf{a}(\mathbf{x}, \mathbf{v}) = \kappa(r)\, \|\mathbf{L}\|_2^2\, \mathbf{x}$$

where:

$$r = \|\mathbf{x}\|_2, \qquad \mathbf{L} = \mathbf{x} \times \mathbf{v}, \qquad \kappa(r) = -\frac{3}{2} r_s r^{-5}$$

### Key Analytical Invariants & Benchmarks
1. **Planar Conservation of $\mathbf{L}$:** $\frac{d\mathbf{L}}{d\lambda} = \mathbf{x} \times \mathbf{a} \propto \mathbf{x} \times \mathbf{x} = \mathbf{0}$, so $\mathbf{L}$ is conserved identically along exact trajectories.
2. **Photon Sphere:** Circular unstable photon orbits exist at $r_{\text{ph}} = \frac{3}{2} r_s$.
3. **Critical Impact Parameter:** Rays approaching from infinity with impact parameter $b < b_c$ are captured, where:
   $$b_c = \frac{3\sqrt{3}}{2} r_s \approx 2.598076\, r_s$$
4. **Weak-Field Deflection (2PN):** For $b \gg r_s$, total deflection angle obeys $\Delta\phi = \frac{2 r_s}{b} + \frac{15\pi}{16}\left(\frac{r_s}{b}\right)^2 + \mathcal{O}\!\left((r_s/b)^3\right)$.

---

## 2. Full $6 \times 6$ Variational System for Neighboring Rays

To track how an infinitesimal bundle of neighboring photons deforms around a central trajectory $\mathbf{z}(\lambda) = (\mathbf{x}(\lambda), \mathbf{v}(\lambda)) \in \mathbb{R}^6$, differentiate the ODE with respect to initial perturbations $\delta\mathbf{z}_0 = (\delta\mathbf{x}_0, \delta\mathbf{v}_0)$. Defining the state transition matrix $\boldsymbol{\Phi}(\lambda) = \frac{\partial (\mathbf{x}(\lambda), \mathbf{v}(\lambda))}{\partial (\mathbf{x}_0, \mathbf{v}_0)} \in \mathbb{R}^{6 \times 6}$ yields:

$$\frac{d\boldsymbol{\Phi}}{d\lambda} = \begin{bmatrix} \mathbf{0}_3 & \mathbf{I}_3 \\ \mathbf{A}_{xv}(\mathbf{x}, \mathbf{v}) & \mathbf{A}_{vv}(\mathbf{x}, \mathbf{v}) \end{bmatrix} \boldsymbol{\Phi}, \qquad \boldsymbol{\Phi}(0) = \mathbf{I}_6$$

Applying the product rule to $\mathbf{a} = \kappa(r) \|\mathbf{L}\|_2^2 \mathbf{x}$ with $\frac{\partial r}{\partial \mathbf{x}} = \frac{\mathbf{x}^T}{r}$, $\frac{\partial \kappa}{\partial \mathbf{x}} = -\frac{5\kappa}{r^2}\mathbf{x}^T$, $\frac{\partial \|\mathbf{L}\|_2^2}{\partial \mathbf{x}} = 2(\mathbf{v} \times \mathbf{L})^T$, and $\frac{\partial \|\mathbf{L}\|_2^2}{\partial \mathbf{v}} = 2(\mathbf{L} \times \mathbf{x})^T$ gives the exact closed-form $3 \times 3$ blocks (`geodesic_jacobians` in [src/audit/variational.py](../src/audit/variational.py)):

$$\mathbf{A}_{xv} \equiv \frac{\partial \mathbf{a}}{\partial \mathbf{x}} = \kappa \|\mathbf{L}\|_2^2\, \mathbf{I}_3 - \frac{5\kappa \|\mathbf{L}\|_2^2}{r^2}\,\mathbf{x}\mathbf{x}^T + 2\kappa\, \mathbf{x}(\mathbf{v} \times \mathbf{L})^T$$

$$\mathbf{A}_{vv} \equiv \frac{\partial \mathbf{a}}{\partial \mathbf{v}} = 2\kappa\, \mathbf{x}(\mathbf{L} \times \mathbf{x})^T$$

### Phase-Space Volume Preservation (Liouville Invariant)
Because $\operatorname{tr}(\mathbf{A}_{vv}) = 2\kappa\, \mathbf{x} \cdot (\mathbf{L} \times \mathbf{x}) \equiv 0$, the $6 \times 6$ generator matrix is traceless, guaranteeing $\det \boldsymbol{\Phi}(\lambda) = 1$ along exact phase-space flows (verified numerically to $< 10^{-14}$ in `test_acceleration_jacobians_da_dx_da_dv_and_traceless`).

---

## 3. Orthonormal Sachs Screen Basis & $2 \times 2$ Jacobi Map

For a pinhole camera at fixed $\mathbf{x}_0$ ($\delta \mathbf{x}_0 = \mathbf{0}$), rays within a finite pixel vary in initial direction $\delta\mathbf{v}_0$. Extracting the upper-right $3 \times 3$ block $\boldsymbol{\Phi}_{xv}(\lambda) = \frac{\partial \mathbf{x}(\lambda)}{\partial \mathbf{v}_0}$ maps initial angular velocity perturbations directly to spatial separations at $\lambda$.

To project these separations into the local transverse wavefront perpendicular to the ray velocity $\hat{\mathbf{v}}(\lambda)$, construct an orthonormal **Sachs screen basis** $\mathbf{E}(\lambda) = [\mathbf{e}_1(\lambda), \mathbf{e}_2(\lambda)] \in \mathbb{R}^{3\times 2}$ (`make_sachs_frame` at $\lambda=0$), parallel-transported along the curved trajectory:

$$\frac{d\mathbf{e}_a}{d\lambda} = -\frac{\mathbf{e}_a \cdot \mathbf{a}}{\|\mathbf{v}\|_2^2}\,\mathbf{v}, \qquad a \in \{1, 2\}$$

with Gram-Schmidt re-orthonormalization at each step. Projecting initial screen angles $\mathbf{E}_0$ onto $\mathbf{E}(\lambda)$ gives the accumulated **$2 \times 2$ Sachs Jacobi map**:

$$\mathbf{D}(\lambda) = \mathbf{E}(\lambda)^T\, \boldsymbol{\Phi}_{xv}(\lambda)\, \mathbf{E}_0 \in \mathbb{R}^{2 \times 2}, \qquad \mathbf{D}(0) = \mathbf{0}_{2 \times 2}$$

For a pixel whose angular distribution has isotropic angular variance $\boldsymbol{\Sigma}_{\text{pix}} = \sigma_{\text{pix}}^2 \mathbf{I}_2$, the linearized transverse spatial covariance of the curved ray bundle at $\lambda$ is:

$$\boldsymbol{\Sigma}_{\text{beam,2D}}(\lambda) = \sigma_{\text{pix}}^2\, \mathbf{D}(\lambda)\mathbf{D}(\lambda)^T$$

---

## 4. 3D Gaussian Scene & Volumetric Line Integration

Each scene primitive $k \in \{1, \dots, K\}$ in `GaussianScene` ([src/models/gaussian_field.py](../src/models/gaussian_field.py)) stores mean $\boldsymbol{\mu}_k \in \mathbb{R}^3$, anisotropic scales $\mathbf{s}_k = \operatorname{clamp}(\exp(\log \mathbf{s}_k), 0.05, 3.0)$, unit quaternion $\mathbf{q}_k \mapsto \mathbf{R}_k \in SO(3)$, density $\sigma_k = \operatorname{softplus}(\tilde{\sigma}_k)$, and RGB emission $\mathbf{c}_k = \operatorname{sigmoid}(\tilde{\mathbf{c}}_k)$, defining covariance $\boldsymbol{\Sigma}_k = \mathbf{R}_k \mathbf{S}_k^2 \mathbf{R}_k^T$.

Under emission-absorption radiative transfer along optical depth $\tau(s)$, discrete front-to-back segment compositing over steps $s = 0, \dots, S-1$ is:

$$\alpha_s = 1 - \exp(-\tau_s), \qquad T_s = \prod_{j=0}^{s-1} (1 - \alpha_j + 10^{-8}), \qquad \hat{\mathbf{I}} = \sum_{s=0}^{S-1} T_s\, \alpha_s\, \mathbf{c}_s$$

### Formulation A: Exact `erf` Chord Integral (Point-Sampled Central Ray & Explicit Subrays)
Treating each curved step $\mathbf{p}_0 \to \mathbf{p}_1$ as a straight chord $\mathbf{x}(t) = \mathbf{p}_0 + t\mathbf{d}$ ($\mathbf{d} = \mathbf{p}_1 - \mathbf{p}_0$, $\Delta s = \|\mathbf{d}\|_2$), let $\tilde{\mathbf{u}} = \mathbf{S}_k^{-1}\mathbf{R}_k^T(\mathbf{p}_0 - \boldsymbol{\mu}_k)$ and $\tilde{\mathbf{d}} = \mathbf{S}_k^{-1}\mathbf{R}_k^T\mathbf{d}$, with $a = \|\tilde{\mathbf{d}}\|_2^2$, $b = \tilde{\mathbf{u}}\cdot\tilde{\mathbf{d}}$, and $c = \|\tilde{\mathbf{u}}\|_2^2$. Integrating $\sigma_k \exp(-\frac{1}{2}\|\tilde{\mathbf{u}} + t\tilde{\mathbf{d}}\|_2^2)\Delta s$ over $t \in [0, 1]$ yields:

$$\Delta\tau_k^{\text{lin}} = \sigma_k \Delta s \sqrt{\frac{\pi}{2a}} \exp\!\left(-\frac{1}{2}\left(c - \frac{b^2}{a}\right)\right) \left[\operatorname{erf}\!\left(\frac{a+b}{\sqrt{2a}}\right) - \operatorname{erf}\!\left(\frac{b}{\sqrt{2a}}\right)\right]$$

### Formulation B: Sachs-Jacobi EWA Beam Convolution Along the Osculating Arc
When integrating over a finite pixel footprint approximated by $\boldsymbol{\Sigma}_{\text{beam,2D}}(\lambda)$, convolving the 3D Gaussian $\mathcal{N}(\boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k)$ with the 2D transverse Gaussian beam in the local screen plane produces an effective 3D covariance:

$$\boldsymbol{\Sigma}_{\text{eff}, k}(\lambda) = \boldsymbol{\Sigma}_k + \mathbf{E}(\lambda)\, \boldsymbol{\Sigma}_{\text{beam,2D}}(\lambda)\, \mathbf{E}(\lambda)^T$$

evaluated at 2-point Gauss-Legendre nodes $\mathbf{x}_q$ ($t_{1,2} = \frac{1}{2} \mp \frac{1}{2\sqrt{3}}$) along the osculating quadratic arc $\mathbf{x}_{\text{arc}}(t) = (1-t)\mathbf{p}_0 + t\mathbf{p}_1 - \frac{1}{2}t(1-t)h^2 \mathbf{a}_{\text{mid}}$:

$$\Delta\tau_k^{\text{EWA}} = \frac{1}{2} \Delta s\, \sigma_k \sum_{q=1}^2 \sqrt{\frac{\det \boldsymbol{\Sigma}_k}{\det \boldsymbol{\Sigma}_{\text{eff}, k}}} \exp\!\left(-\frac{1}{2} (\mathbf{x}_q - \boldsymbol{\mu}_k)^T \boldsymbol{\Sigma}_{\text{eff}, k}^{-1} (\mathbf{x}_q - \boldsymbol{\mu}_k)\right)$$

Unlike Stage C's ad-hoc $|\det \mathbf{J}|^{-1/2}$ multiplier, the factor $\sqrt{\det \boldsymbol{\Sigma}_k / \det \boldsymbol{\Sigma}_{\text{eff}, k}}$ is the exact Gaussian convolution normalization: total integrated emission energy over the transverse pixel plane is conserved as the bundle stretches or compresses.

# Physics Formulation: Schwarzschild Null Geodesics

This document specifies the general-relativistic forward model implemented in [schwarzschild.py](file:///C:/Users/Khushi/Desktop/My%20Projects/sing2/src/physics/schwarzschild.py) and [diff_raytracer.py](file:///C:/Users/Khushi/Desktop/My%20Projects/sing2/src/physics/diff_raytracer.py), matching the coordinate and unit conventions of the *Singularity* WebGPU engine (`valiant-lovelace`).

---

## 1. Units & Schwarzschild Metric

We work in **geometric units** where the gravitational constant and speed of light are normalized to unity ($G = c = 1$). A non-rotating, spherically symmetric black hole of mass $M$ is characterized by its **Schwarzschild radius** (event horizon):

$$r_s = 2M$$

In standard Schwarzschild coordinates $(t, r, \theta, \phi)$, the spacetime line element is:

$$ds^2 = -\left(1 - \frac{r_s}{r}\right) dt^2 + \left(1 - \frac{r_s}{r}\right)^{-1} dr^2 + r^2 \left(d\theta^2 + \sin^2\theta\, d\phi^2\right)$$

Because the spacetime is static and spherically symmetric, every photon trajectory (null geodesic, $ds^2 = 0$) is confined to a single orbital plane passing through the origin, with conserved specific energy $E$ and specific angular momentum $\mathbf{L} = \mathbf{x} \times \mathbf{v}$.

---

## 2. 3D Cartesian Null-Geodesic Equation

In the orbital plane, substituting the conserved quantities into the null condition and changing variables to $u(\phi) = 1/r(\phi)$ yields the classical **Binet orbital equation** for light in Schwarzschild spacetime:

$$\frac{d^2 u}{d\phi^2} + u = \frac{3}{2}\, r_s\, u^2$$

To integrate rays in 3D Cartesian coordinates $\mathbf{x} \in \mathbb{R}^3$ without coordinate singularities at the poles ($\theta = 0, \pi$), we parameterize the spatial trajectory by an affine-like parameter $\lambda$ such that $\mathbf{v} = \frac{d\mathbf{x}}{d\lambda}$ and $|\mathbf{x} \times \mathbf{v}| = L$ is conserved. Rewriting the Binet equation as a radial central-force acceleration in 3D gives:

$$\frac{d^2 \mathbf{x}}{d\lambda^2} = -\frac{3}{2}\, r_s\, \frac{|\mathbf{x} \times \mathbf{v}|^2}{r^5}\, \mathbf{x}, \qquad r = \|\mathbf{x}\|_2$$

### Physical Properties Preserved by This Equation
1. **Planar Motion & Angular Momentum Conservation:** Since $\frac{d\mathbf{L}}{d\lambda} = \mathbf{x} \times \frac{d^2\mathbf{x}}{d\lambda^2} \propto \mathbf{x} \times \mathbf{x} = \mathbf{0}$, $\mathbf{L} = \mathbf{x} \times \mathbf{v}$ is an exact invariant of the continuous ODE.
2. **Photon Sphere ($r_{\text{ph}} = 1.5\,r_s$):** Circular unstable photon orbits exist at $r = \frac{3}{2} r_s$, where the effective centrifugal barrier balances gravitational attraction.
3. **Critical Impact Parameter ($b_c$):** Rays launched from infinity with impact parameter $b < b_c$ are captured by the event horizon, while rays with $b > b_c$ escape to infinity:
   $$b_c = \frac{3\sqrt{3}}{2}\, r_s \approx 2.598076\, r_s$$
4. **Weak-Field Deflection:** For $b \gg r_s$, the total deflection angle follows the 2nd-order post-Newtonian (2PN) expansion:
   $$\Delta\phi = \frac{2 r_s}{b} + \frac{15\pi}{16}\left(\frac{r_s}{b}\right)^2 + \mathcal{O}\!\left(\left(\frac{r_s}{b}\right)^3\right)$$

### Documented Modeling Assumptions
- **Static, non-spinning metric:** Frame dragging (Kerr spin $a \neq 0$) is neglected.
- **Geometric-optics emission-absorption:** Polarization, wave-optics interference, and gravitational frequency-shift ($\sqrt{1 - r_s/r}$ / Doppler beaming) are omitted from the baseline inverse-rendering forward model so that reconstruction errors isolate geometric lensing vs. straight-ray assumptions.

---

## 3. Coordinate Conventions & Termination Conditions

- **Origin:** Black hole center at $\mathbf{x} = (0, 0, 0)$.
- **Camera Initialization:** Pinhole cameras sit on a sphere of radius $R_{\text{cam}}$ (default $13.0$ in synthetic datasets) looking at the origin with unit initial ray directions $\mathbf{v}_0$ ($\|\mathbf{v}_0\|_2 = 1$).
- **Event-Horizon Capture:**
  - In the CPU reference solver (`trace_rays_rk4`): hard termination when $r < r_s$.
  - In the differentiable PyTorch solver (`integrate_geodesics`): smooth absorption factor $\sigma_{\text{alive}} = \text{sigmoid}((r - r_s) / \epsilon_h)$ multiplied cumulatively across steps.
- **Asymptotic Escape:** In `trace_rays_rk4`, rays reaching $r > r_{\text{escape}}$ (default $50.0$) are marked escaped.

---

## 4. 4th-Order Runge-Kutta (RK4) Integration

Both `schwarzschild.py` and `diff_raytracer.py` integrate the first-order system $(\mathbf{x}, \mathbf{v})$ using classical **RK4** with radius-adaptive step size $h$:

$$h = \operatorname{clip}\!\left(c_{\text{step}} \cdot r,\; h_{\min},\; h_{\max}\right)$$

where $c_{\text{step}} = 0.02 \cdot (\text{base\_step} / 0.05)$ in `schwarzschild.py` (default $h \in [0.01, 0.5]$) and $c_{\text{step}} \in [0.025, 0.045]$ in `diff_raytracer.py` (default $h \in [0.02, 0.55]$). Shrinking $h$ proportionally to $r$ concentrates integration accuracy near the photon sphere ($r = 1.5\,r_s$) while taking larger steps in nearly flat outer space.

### Numerical Validation (`tests/test_physics.py`)
All 4 validation tests pass at `float64` precision:
1. `test_critical_impact_parameter_matches_analytical`: Binary-searched $b_c$ matches $\frac{3\sqrt{3}}{2}r_s$ within $< 0.05\%$.
2. `test_weak_field_einstein_deflection`: At $b = 20\,r_s$, measured deflection (`0.10687 rad`) matches the 2PN analytical prediction (`0.10736 rad`) within $< 2\%$.
3. `test_angular_momentum_conservation`: Relative drift $\|\mathbf{L}_f - \mathbf{L}_0\| / \|\mathbf{L}_0\| < 10^{-5}$.
4. `test_rk4_matches_dop853_reference`: In the strong-lensing regime ($b = 3.2$, $M = 0.5$), RK4 final ray direction agrees with SciPy `DOP853` (`rtol=1e-10, atol=1e-12`) within $< 10^{-3}\text{ rad}$.

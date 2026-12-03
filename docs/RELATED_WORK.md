# Related Work & Novelty Statement

This document situates **Curvature-Aware Curved-Ray 3D Gaussian Splatting** against the four anchor prior works identified in `Curved-Ray_3D_Reconstruction_Workbook.docx`.

---

## 1. Related-Work Comparison Matrix

| Method / Paper | Physics Model | Scene Representation | Gradient Method | Observations | Key Baselines | Limitations | Distinct Contribution |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **PI-DEF** (Feng et al., CVPR 2026) | GR null geodesics around a black hole | Physics-informed dynamic neural field (MLP) | Differentiable ray integration (autodiff) | Sparse / multi-view black-hole emission | Static NeRF, non-physics dynamic fields | Dense MLP evaluation per ray step; no explicit sparse geometric primitives | Dynamic 4D black-hole emission tomography with physics-informed priors |
| **Single-View Refractive Index Tomography** (Zhao et al., CVPR 2024) | Eikonal / optical ray bending in $n(\mathbf{x})$ | Continuous 3D neural field for $n(\mathbf{x})$ | Differentiable ray marching through $n(\mathbf{x})$ | Single-view / sparse optical observations | Multi-view tomography, straight-ray baselines | Optical medium only; MLP queries at every step; no explicit 3DGS primitives | Recovering 3D refractive-index field $n(\mathbf{x})$ from single-view images |
| **Stochastic Ray Tracing for 3DGS** (Xu et al., CVPR 2026) | Straight-line Euclidean ray tracing | Anisotropic 3D Gaussians | Differentiable ray-traced 3DGS | Multi-view RGB images | Rasterized 3DGS, NeRF | Assumes straight rays; cannot model gravitational lensing or refractive curvature | Unbiased/variance-reduced stochastic ray tracing for straight-ray 3DGS |
| **Adjoint Nonlinear Ray Tracing** (Teh, O'Toole & Gkioulekas) | General nonlinear curved-ray ODEs | Continuous volumetric / refractive fields | Continuous adjoint-state ODE backpropagation | Multi-view / refractive imaging | Unrolled autodiff through ODE steps | Focuses on memory-efficient ODE gradients for continuous fields, not curvature-aware 3DGS | Memory-efficient $O(1)$-space adjoint gradients for nonlinear ray tracing |
| **Ours (Curvature-Aware Curved-Ray 3DGS)** | Schwarzschild GR null geodesics ($r_s = 2M$) | Anisotropic 3D Gaussians | Differentiable RK4 + chunked checkpointing + cached-ray optimization | Sparse multi-view lensed 2D renders | Straight-ray 3DGS, Curved-ray Neural Field, No-Jacobian Curved 3DGS | Static 3D scenes on synthetic data; Schwarzschild before Kerr; coarse fixed-step exit limit | **Curvature-aware Gaussian/ray interaction** via osculating quadratic arc + local ray-transfer Jacobian $\mathbf{J}$ |

---

## 2. Novelty Statement

Prior work has separately demonstrated differentiable curved-ray integration with neural fields (*PI-DEF*, *Zhao et al.*), memory-efficient adjoint differentiation for nonlinear rays (*Teh et al.*), and ray-traced 3D Gaussian Splatting for straight rays (*Xu et al.*). However, directly evaluating 3D Gaussians along piecewise-linear segments of a curved trajectory ignores both intra-step ray curvature and ray-bundle tidal shear across a Gaussian's spatial extent—degrading 3D geometric accuracy near high-curvature regions such as a black hole's photon sphere ($r = 1.5\,r_s$). We introduce **Curvature-Aware Curved-Ray 3D Gaussian Splatting**, which models each Gaussian's interaction with a curved geodesic using an osculating quadratic arc and the analytical local ray-transfer Jacobian $\mathbf{J} = \mathbf{I} + \frac{1}{2}h^2\frac{\partial \mathbf{a}}{\partial \mathbf{x}}$, enabling accurate sparse-view 3D scene and physical-parameter recovery.

---

## 3. References
1. Feng et al., *Dynamic Black-hole Emission Tomography with Physics-informed Neural Fields*, CVPR 2026 (PI-DEF).
2. Zhao et al., *Single-View Refractive Index Tomography with Neural Fields*, CVPR 2024.
3. Xu et al., *Stochastic Ray Tracing for the Reconstruction of 3D Gaussian Splatting*, CVPR 2026.
4. Teh, O'Toole & Gkioulekas, *Adjoint Nonlinear Ray Tracing*.

"""3D Gaussian Scene Representation & Curved-Ray / Straight-Ray Renderers (Phases 3 & 4).

Implements:
- GaussianScene: learnable K anisotropic 3D Gaussians (means, scales, quats, opacity, rgb)
  plus optional learnable black-hole mass.
- render_gaussians_straight: Baseline 1 (M = 0 straight-line rays, analytic Gaussian integral).
- render_gaussians_curved:
  - use_curvature_correction=False: Ablation A (piecewise-linear segments on curved RK4 path).
  - use_curvature_correction=True:  Core contribution — curvature-aware 2-point Gauss-Legendre
    integration along the osculating quadratic geodesic arc + local ray-transfer Jacobian
    (tidal shear/magnification) correction.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.physics.diff_raytracer import (
    compute_local_ray_transfer,
    integrate_geodesics,
)


def quats_to_rotmats(q: torch.Tensor) -> torch.Tensor:
    """Convert [K, 4] quaternions (w, x, y, z) to [K, 3, 3] rotation matrices."""
    q = F.normalize(q, dim=-1)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z

    r00 = 1.0 - 2.0 * (yy + zz)
    r01 = 2.0 * (xy - wz)
    r02 = 2.0 * (xz + wy)
    r10 = 2.0 * (xy + wz)
    r11 = 1.0 - 2.0 * (xx + zz)
    r12 = 2.0 * (yz - wx)
    r20 = 2.0 * (xz - wy)
    r21 = 2.0 * (yz + wx)
    r22 = 1.0 - 2.0 * (xx + yy)

    row0 = torch.stack([r00, r01, r02], dim=-1)
    row1 = torch.stack([r10, r11, r12], dim=-1)
    row2 = torch.stack([r20, r21, r22], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


class GaussianScene(nn.Module):
    """Learnable 3D Gaussian volumetric emission-absorption scene."""

    def __init__(
        self,
        num_gaussians: int = 256,
        init_radius: float = 4.0,
        init_scale: float = 0.45,
        init_mass: float = 0.5,
        learn_mass: bool = False,
    ):
        super().__init__()
        # Initialize Gaussians in a thick spherical/toroidal shell around the black hole
        angles = torch.rand(num_gaussians) * 2.0 * math.pi
        radii = 2.0 + torch.rand(num_gaussians) * init_radius
        y_off = (torch.rand(num_gaussians) - 0.5) * 3.0
        means = torch.stack(
            [radii * torch.cos(angles), y_off, radii * torch.sin(angles)], dim=-1
        )

        self.means = nn.Parameter(means)
        self.log_scales = nn.Parameter(
            torch.full((num_gaussians, 3), math.log(init_scale))
        )
        quats = torch.zeros((num_gaussians, 4))
        quats[:, 0] = 1.0
        self.quats = nn.Parameter(quats)
        self.raw_opacity = nn.Parameter(torch.full((num_gaussians,), -0.5))
        self.raw_color = nn.Parameter(torch.zeros((num_gaussians, 3)))

        if learn_mass:
            self.log_mass = nn.Parameter(torch.tensor(math.log(init_mass)))
        else:
            self.register_buffer("log_mass", torch.tensor(math.log(init_mass)))

    @property
    def mass(self) -> torch.Tensor:
        return torch.exp(self.log_mass)

    @property
    def scales(self) -> torch.Tensor:
        return torch.clamp(torch.exp(self.log_scales), 0.05, 3.0)

    @property
    def opacities(self) -> torch.Tensor:
        return F.softplus(self.raw_opacity)

    @property
    def colors(self) -> torch.Tensor:
        return torch.sigmoid(self.raw_color)

    def precision_factors(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return rotation R [K, 3, 3] and inverse scales inv_s [K, 3]."""
        R = quats_to_rotmats(self.quats)
        inv_s = 1.0 / self.scales
        return R, inv_s

    def eval_field(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluate volumetric density and RGB at 3D points x [..., 3] (for 3D eval)."""
        flat_x = x.reshape(-1, 3)
        R, inv_s = self.precision_factors()
        opac = self.opacities
        cols = self.colors

        # Process in chunks to keep memory low on CPU
        sigmas = []
        rgbs = []
        chunk = 4096
        for i in range(0, flat_x.shape[0], chunk):
            pts = flat_x[i : i + chunk]  # [M, 3]
            diff = pts.unsqueeze(1) - self.means.unsqueeze(0)  # [M, K, 3]
            local = torch.einsum("mkj,kji->mki", diff, R) * inv_s.unsqueeze(0)
            q = (local * local).sum(dim=-1)  # [M, K]
            g = torch.exp(-0.5 * torch.clamp(q, max=40.0)) * opac.unsqueeze(0)
            s_tot = g.sum(dim=-1)  # [M]
            c_tot = (g.unsqueeze(-1) * cols.unsqueeze(0)).sum(dim=1) / (
                s_tot.unsqueeze(-1) + 1e-6
            )
            sigmas.append(s_tot)
            rgbs.append(c_tot)

        sigma_out = torch.cat(sigmas, dim=0).reshape(x.shape[:-1])
        rgb_out = torch.cat(rgbs, dim=0).reshape(*x.shape[:-1], 3)
        return sigma_out, rgb_out


def _analytic_segment_gaussian_integral(
    p0: torch.Tensor,
    p1: torch.Tensor,
    means: torch.Tensor,
    R: torch.Tensor,
    inv_s: torch.Tensor,
    opac: torch.Tensor,
    cols: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Analytic 1D integral of K 3D Gaussians along straight segments p0 -> p1.

    p0, p1: [B, 3]
    Returns: (tau [B], weighted_rgb [B, 3])
    """
    d = p1 - p0  # [B, 3]
    ds = torch.linalg.norm(d, dim=-1, keepdim=True) + 1e-8  # [B, 1]
    u = p0.unsqueeze(1) - means.unsqueeze(0)  # [B, K, 3]

    # Transform to whitened Gaussian local coordinates
    u_loc = torch.einsum("bkj,kji->bki", u, R) * inv_s.unsqueeze(0)  # [B, K, 3]
    d_loc = torch.einsum("bj,kji->bki", d, R) * inv_s.unsqueeze(0)   # [B, K, 3]

    a = (d_loc * d_loc).sum(dim=-1) + 1e-8  # [B, K]
    b = (u_loc * d_loc).sum(dim=-1)         # [B, K]
    c = (u_loc * u_loc).sum(dim=-1)         # [B, K]

    # Minimum quadratic exponent on t in [0, 1] for culling
    t_star = torch.clamp(-b / a, 0.0, 1.0)
    q_min = c + 2.0 * b * t_star + a * t_star * t_star
    # Perp distance squared q_perp = c - b^2 / a
    q_perp = torch.clamp(c - (b * b) / a, min=0.0, max=40.0)

    sqrt_2a = torch.sqrt(2.0 * a)
    erf_diff = torch.erf((a + b) / sqrt_2a) - torch.erf(b / sqrt_2a)
    erf_diff = torch.clamp(erf_diff, min=0.0)

    # Integral = sqrt(pi / (2a)) * exp(-0.5 * q_perp) * erf_diff * ds
    integral = (
        math.sqrt(math.pi / 2.0)
        / torch.sqrt(a)
        * torch.exp(-0.5 * q_perp)
        * erf_diff
        * ds
    )
    # Zero out negligible far Gaussians cleanly
    integral = integral * (q_min < 16.0).to(integral.dtype)

    tau_k = integral * opac.unsqueeze(0)  # [B, K]
    tau = tau_k.sum(dim=-1)               # [B]
    rgb = (tau_k.unsqueeze(-1) * cols.unsqueeze(0)).sum(dim=1) / (
        tau.unsqueeze(-1) + 1e-6
    )
    return tau, rgb


def _curvature_aware_segment_eval(
    p0: torch.Tensor,
    p1: torch.Tensor,
    v0: torch.Tensor,
    h: torch.Tensor,
    rs: torch.Tensor | float,
    means: torch.Tensor,
    R: torch.Tensor,
    inv_s: torch.Tensor,
    opac: torch.Tensor,
    cols: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Curvature-aware 2-point Gauss-Legendre integration along the osculating
    quadratic geodesic arc + local ray-transfer Jacobian (tidal shear) correction.

    Along a curved step p0 -> p1 with parameter step h and local acceleration a_mid:
      x(t) = (1-t)*p0 + t*p1 - 0.5 * t * (1-t) * h^2 * a_mid,   t in [0, 1]
    And the local ray-transfer Jacobian J_t = I + 0.5 * (t*h)^2 * (da/dx) warps
    the local offset (x(t) - mu_k) into the ray-bundle's sheared frame.
    """
    p_mid_lin = 0.5 * (p0 + p1)
    acc_mid, tidal_J = compute_local_ray_transfer(p_mid_lin, v0, h, rs)

    d = p1 - p0
    ds = torch.linalg.norm(d, dim=-1) + 1e-8  # [B]
    h2 = (h * h).unsqueeze(-1)  # [B, 1]

    # 2-point Gauss-Legendre nodes on [0, 1]: t = 0.5 +/- 1/(2*sqrt(3))
    inv_2sqrt3 = 0.5 / math.sqrt(3.0)
    t1 = 0.5 - inv_2sqrt3
    t2 = 0.5 + inv_2sqrt3
    # Quadratic Hermite-osculating arc sag: -0.5 * t * (1-t) * h^2 * acc
    sag_coeff = 0.5 * t1 * (1.0 - t1)  # same for t1 and t2 (= 1/12)
    x1 = p0 + t1 * d - sag_coeff * h2 * acc_mid
    x2 = p0 + t2 * d - sag_coeff * h2 * acc_mid

    # Apply local ray-transfer Jacobian correction to Gaussian offsets
    # and weight density by |det(J)|^(-1/2) clamped for numerical stability near horizon
    det_J = torch.linalg.det(tidal_J)
    jac_weight = torch.clamp(torch.abs(det_J), 0.25, 4.0).pow(-0.5)  # [B]

    tau_tot = torch.zeros_like(ds)
    rgb_num = torch.zeros((p0.shape[0], 3), dtype=p0.dtype, device=p0.device)

    for x_q in (x1, x2):
        diff = x_q.unsqueeze(1) - means.unsqueeze(0)  # [B, K, 3]
        # Transform offset by local tidal Jacobian J: diff_warped = J @ diff
        diff_warped = torch.einsum("bij,bkj->bki", tidal_J, diff)
        local = torch.einsum("bkj,kji->bki", diff_warped, R) * inv_s.unsqueeze(0)
        q = (local * local).sum(dim=-1)  # [B, K]
        g = torch.exp(-0.5 * torch.clamp(q, max=32.0)) * opac.unsqueeze(0)
        g = g * (q < 16.0).to(g.dtype)
        tau_k = 0.5 * ds.unsqueeze(-1) * jac_weight.unsqueeze(-1) * g
        tau_tot = tau_tot + tau_k.sum(dim=-1)
        rgb_num = rgb_num + (tau_k.unsqueeze(-1) * cols.unsqueeze(0)).sum(dim=1)

    rgb = rgb_num / (tau_tot.unsqueeze(-1) + 1e-6)
    return tau_tot, rgb


def render_gaussians_straight(
    scene: GaussianScene,
    origins: torch.Tensor,
    dirs: torch.Tensor,
    num_steps: int = 32,
    t_max: float = 22.0,
) -> torch.Tensor:
    """Baseline 1: Straight-ray 3D Gaussian volumetric rendering (no gravity)."""
    ts = torch.linspace(0.0, t_max, num_steps + 1, dtype=origins.dtype, device=origins.device)
    pts = origins.unsqueeze(0) + ts.view(-1, 1, 1) * dirs.unsqueeze(0)  # [S+1, N, 3]
    R, inv_s = scene.precision_factors()
    opac, cols = scene.opacities, scene.colors

    taus = []
    rgbs = []
    for s in range(num_steps):
        tau_s, rgb_s = _analytic_segment_gaussian_integral(
            pts[s], pts[s + 1], scene.means, R, inv_s, opac, cols
        )
        taus.append(tau_s)
        rgbs.append(rgb_s)

    tau = torch.stack(taus, dim=0)  # [S, N]
    rgb = torch.stack(rgbs, dim=0)  # [S, N, 3]
    alpha = 1.0 - torch.exp(-tau)
    ones = torch.ones((1, alpha.shape[1]), dtype=alpha.dtype, device=alpha.device)
    trans = torch.cumprod(torch.cat([ones, 1.0 - alpha[:-1] + 1e-8], dim=0), dim=0)
    return ((trans * alpha).unsqueeze(-1) * rgb).sum(dim=0)


def render_gaussians_curved(
    scene: GaussianScene,
    origins: torch.Tensor,
    dirs: torch.Tensor,
    num_steps: int = 80,
    step_coeff: float = 0.045,
    h_max: float = 1.4,
    r_escape: float = 14.0,
    use_curvature_correction: bool = True,
    use_checkpoint: bool = False,
) -> torch.Tensor:
    """Render GaussianScene along curved Schwarzschild geodesics with event termination."""
    mass = scene.mass
    rs = 2.0 * mass
    traj = integrate_geodesics(
        origins,
        dirs,
        mass=mass,
        num_steps=num_steps,
        step_coeff=step_coeff,
        h_min=0.02,
        h_max=h_max,
        horizon_eps=0.02,
        r_escape=r_escape,
        use_checkpoint=use_checkpoint,
    )
    pos = traj["pos"]       # [S_run+1, N, 3]
    vel = traj["vel"]       # [S_run+1, N, 3]
    alive = traj["alive"]   # [S_run+1, N]
    h_all = traj["h"]       # [S_run, N]
    s_run = h_all.shape[0]

    R, inv_s = scene.precision_factors()
    opac, cols = scene.opacities, scene.colors

    taus = []
    rgbs = []
    for s in range(s_run):
        p0, p1 = pos[s], pos[s + 1]
        mid_alive = 0.5 * (alive[s] + alive[s + 1])
        r_mid = torch.linalg.norm(0.5 * (p0 + p1), dim=-1)
        active = (r_mid < 10.5) & (mid_alive > 1e-3) & (h_all[s] > 0.0)

        tau_s = torch.zeros_like(mid_alive)
        rgb_s = torch.zeros((p0.shape[0], 3), dtype=p0.dtype, device=p0.device)

        if torch.any(active):
            if use_curvature_correction:
                t_act, c_act = _curvature_aware_segment_eval(
                    p0[active],
                    p1[active],
                    vel[s][active],
                    h_all[s][active],
                    rs,
                    scene.means,
                    R,
                    inv_s,
                    opac,
                    cols,
                )
            else:
                t_act, c_act = _analytic_segment_gaussian_integral(
                    p0[active],
                    p1[active],
                    scene.means,
                    R,
                    inv_s,
                    opac,
                    cols,
                )
            tau_s[active] = t_act * mid_alive[active]
            rgb_s[active] = c_act

        taus.append(tau_s)
        rgbs.append(rgb_s)

    tau = torch.stack(taus, dim=0)
    rgb = torch.stack(rgbs, dim=0)
    alpha = 1.0 - torch.exp(-tau)
    ones = torch.ones((1, alpha.shape[1]), dtype=alpha.dtype, device=alpha.device)
    trans = torch.cumprod(torch.cat([ones, 1.0 - alpha[:-1] + 1e-8], dim=0), dim=0)
    return ((trans * alpha).unsqueeze(-1) * rgb).sum(dim=0)

"""Stage D Task 1: Full Variational ODE, 2x2 Sachs Jacobi Map, and EWA Beam Audit.

Pure audit & verification module — does NOT modify the Stage A-C implementation.
"""

from __future__ import annotations

import math
import torch

from src.physics.diff_raytracer import geodesic_acceleration_torch


def geodesic_jacobians(
    pos: torch.Tensor, vel: torch.Tensor, rs: torch.Tensor | float, eps: float = 1e-6
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (acc [..., 3], da_dx [..., 3, 3], da_dv [..., 3, 3]) for:
        a(x, v) = -1.5 * rs * |x x v|^2 / r^5 * x
    """
    r2 = (pos * pos).sum(dim=-1, keepdim=True) + eps * eps
    r = torch.sqrt(r2)
    L = torch.cross(pos, vel, dim=-1)
    L2 = (L * L).sum(dim=-1, keepdim=True)
    kappa = -1.5 * rs / (r2 * r2 * r)  # [..., 1]
    acc = kappa * L2 * pos

    eye = torch.eye(3, dtype=pos.dtype, device=pos.device)
    dL2_dx = 2.0 * torch.cross(vel, L, dim=-1)
    dL2_dv = 2.0 * torch.cross(L, pos, dim=-1)

    da_dx = (
        (kappa * L2).unsqueeze(-1) * eye
        - (5.0 * kappa * L2 / r2).unsqueeze(-1) * (pos.unsqueeze(-1) * pos.unsqueeze(-2))
        + kappa.unsqueeze(-1) * (pos.unsqueeze(-1) * dL2_dx.unsqueeze(-2))
    )
    da_dv = kappa.unsqueeze(-1) * (pos.unsqueeze(-1) * dL2_dv.unsqueeze(-2))
    return acc, da_dx, da_dv


def _augmented_rhs(
    pos: torch.Tensor,
    vel: torch.Tensor,
    Phi: torch.Tensor,
    E: torch.Tensor,
    rs: torch.Tensor | float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute RHS of the coupled (x, v, Phi_6x6, Sachs_frame_3x2) ODE."""
    acc, da_dx, da_dv = geodesic_jacobians(pos, vel, rs)

    # dPhi/dlambda = A * Phi, where A = [[0, I], [da_dx, da_dv]]
    Phi_xx = Phi[..., :3, :3]
    Phi_xv = Phi[..., :3, 3:]
    Phi_vx = Phi[..., 3:, :3]
    Phi_vv = Phi[..., 3:, 3:]

    dPhi_top = torch.cat([Phi_vx, Phi_vv], dim=-1)
    dPhi_bot = torch.cat(
        [
            torch.matmul(da_dx, Phi_xx) + torch.matmul(da_dv, Phi_vx),
            torch.matmul(da_dx, Phi_xv) + torch.matmul(da_dv, Phi_vv),
        ],
        dim=-1,
    )
    dPhi = torch.cat([dPhi_top, dPhi_bot], dim=-2)

    # Parallel-transport Sachs screen basis E = [e1, e2] orthogonal to v:
    # de_a/dlambda = -(e_a . a / |v|^2) * v
    v2 = (vel * vel).sum(dim=-1, keepdim=True).unsqueeze(-1) + 1e-12  # [..., 1, 1]
    e_dot_a = torch.matmul(E.transpose(-1, -2), acc.unsqueeze(-1))     # [..., 2, 1]
    dE = -torch.matmul(vel.unsqueeze(-1), e_dot_a.transpose(-1, -2)) / v2
    return vel, acc, dPhi, dE


def make_sachs_frame(vel: torch.Tensor) -> torch.Tensor:
    """Build initial orthonormal screen basis E0 = [e1, e2] in R^{..., 3, 2} perp to vel."""
    v_hat = vel / (torch.linalg.norm(vel, dim=-1, keepdim=True) + 1e-12)
    ref = torch.zeros_like(v_hat)
    ref[..., 1] = 1.0
    # Fallback if nearly parallel to y-axis
    use_x = torch.abs(v_hat[..., 1]) > 0.95
    if torch.any(use_x):
        ref = torch.where(
            use_x.unsqueeze(-1),
            torch.tensor([1.0, 0.0, 0.0], dtype=vel.dtype, device=vel.device),
            ref,
        )
    e1 = torch.cross(ref, v_hat, dim=-1)
    e1 = e1 / (torch.linalg.norm(e1, dim=-1, keepdim=True) + 1e-12)
    e2 = torch.cross(v_hat, e1, dim=-1)
    e2 = e2 / (torch.linalg.norm(e2, dim=-1, keepdim=True) + 1e-12)
    return torch.stack([e1, e2], dim=-1)


def integrate_variational_rk4(
    pos0: torch.Tensor,
    vel0: torch.Tensor,
    mass: float = 0.5,
    num_steps: int = 120,
    step_coeff: float = 0.04,
    h_min: float = 0.015,
    h_max: float = 1.2,
    r_escape: float | None = 14.0,
) -> dict[str, torch.Tensor]:
    """Integrate (x, v, Phi_6x6, E_sachs) along Schwarzschild geodesics with RK4."""
    rs = 2.0 * mass
    N = pos0.shape[0]
    dtype, device = pos0.dtype, pos0.device

    pos = pos0.clone()
    vel = vel0.clone()
    Phi = torch.eye(6, dtype=dtype, device=device).unsqueeze(0).expand(N, 6, 6).clone()
    E0 = make_sachs_frame(vel0)
    E = E0.clone()
    active = torch.ones(N, dtype=torch.bool, device=device)

    pos_hist = [pos.clone()]
    vel_hist = [vel.clone()]
    Phi_hist = [Phi.clone()]
    E_hist = [E.clone()]
    D_hist = [torch.zeros((N, 2, 2), dtype=dtype, device=device)]
    h_hist = []

    for _ in range(num_steps):
        r = torch.linalg.norm(pos, dim=-1)
        if r_escape is not None:
            radial_out = (pos * vel).sum(dim=-1) > 0.0
            active = active & ~((r > r_escape) & radial_out) & ~(r < 0.85 * rs)
        if not torch.any(active):
            break

        h = torch.clamp(step_coeff * r, min=h_min, max=h_max)
        h_eff = torch.where(active, h, torch.zeros_like(h))
        hs = h_eff.unsqueeze(-1)
        hm = hs.unsqueeze(-1)

        k1p, k1v, k1P, k1E = _augmented_rhs(pos, vel, Phi, E, rs)
        k2p, k2v, k2P, k2E = _augmented_rhs(
            pos + 0.5 * hs * k1p, vel + 0.5 * hs * k1v,
            Phi + 0.5 * hm * k1P, E + 0.5 * hm * k1E, rs
        )
        k3p, k3v, k3P, k3E = _augmented_rhs(
            pos + 0.5 * hs * k2p, vel + 0.5 * hs * k2v,
            Phi + 0.5 * hm * k2P, E + 0.5 * hm * k2E, rs
        )
        k4p, k4v, k4P, k4E = _augmented_rhs(
            pos + hs * k3p, vel + hs * k3v,
            Phi + hm * k3P, E + hm * k3E, rs
        )

        pos = pos + (hs / 6.0) * (k1p + 2.0 * k2p + 2.0 * k3p + k4p)
        vel = vel + (hs / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)
        Phi = Phi + (hm / 6.0) * (k1P + 2.0 * k2P + 2.0 * k3P + k4P)
        E = E + (hm / 6.0) * (k1E + 2.0 * k2E + 2.0 * k3E + k4E)

        # Re-orthonormalize Sachs basis against numerical drift
        v_hat = vel / (torch.linalg.norm(vel, dim=-1, keepdim=True) + 1e-12)
        e1 = E[..., 0] - (E[..., 0] * v_hat).sum(dim=-1, keepdim=True) * v_hat
        e1 = e1 / (torch.linalg.norm(e1, dim=-1, keepdim=True) + 1e-12)
        e2 = E[..., 1] - (E[..., 1] * v_hat).sum(dim=-1, keepdim=True) * v_hat
        e2 = e2 - (e2 * e1).sum(dim=-1, keepdim=True) * e1
        e2 = e2 / (torch.linalg.norm(e2, dim=-1, keepdim=True) + 1e-12)
        E = torch.stack([e1, e2], dim=-1)

        # 2x2 Sachs Jacobi map D(lambda) = E(lambda)^T * Phi_xv(lambda) * E0
        D = torch.matmul(E.transpose(-1, -2), torch.matmul(Phi[:, :3, 3:], E0))

        pos_hist.append(pos.clone())
        vel_hist.append(vel.clone())
        Phi_hist.append(Phi.clone())
        E_hist.append(E.clone())
        D_hist.append(D)
        h_hist.append(h_eff)

    return {
        "pos": torch.stack(pos_hist, dim=0),
        "vel": torch.stack(vel_hist, dim=0),
        "Phi": torch.stack(Phi_hist, dim=0),
        "E": torch.stack(E_hist, dim=0),
        "D": torch.stack(D_hist, dim=0),
        "E0": E0,
        "h": torch.stack(h_hist, dim=0),
    }


def eval_ewa_jacobi_gaussian_beam(
    traj: dict[str, torch.Tensor],
    mu_k: torch.Tensor,
    Sigma_k: torch.Tensor,
    sigma_val: float,
    sigma_pix_rad: float,
) -> torch.Tensor:
    """Evaluate 1 - exp(-tau) for a single Gaussian using physically consistent
    2x2 Sachs-Jacobi EWA beam convolution along the curved ray:
        Sigma_eff(lambda) = Sigma_k + E(lambda) * (D(lambda) * Sigma_pix * D(lambda)^T) * E(lambda)^T
    preserving integrated 3D density mass (prefactor sqrt(|Sigma_k| / |Sigma_eff|))
    projected to the 2D transverse plane, or equivalently peak-conserving 2D EWA!

    Specifically, for a narrow pixel cone of transverse covariance Sigma_beam = D Sigma_pix D^T,
    convolving the 3D Gaussian G(mu_k, Sigma_k) with the 2D transverse Gaussian kernel in E(lambda)
    preserves the 2D transverse integral:
        tau = int sigma_k * sqrt(|Sigma_k| / |Sigma_eff|) * exp(-0.5 (x - mu)^T Sigma_eff^-1 (x - mu)) ds
    """
    pos = traj["pos"]
    D = traj["D"]
    E = traj["E"]
    h = traj["h"]

    p0 = pos[:-1, 0]
    p1 = pos[1:, 0]
    ds = torch.linalg.norm(p1 - p0, dim=-1)
    active = h[:, 0] > 0.0

    D_mid = 0.5 * (D[:-1, 0] + D[1:, 0])
    E_mid = 0.5 * (E[:-1, 0] + E[1:, 0])
    x_mid = 0.5 * (p0 + p1)

    Sigma_pix = (sigma_pix_rad ** 2) * torch.eye(2, dtype=pos.dtype, device=pos.device)
    det_k = torch.linalg.det(Sigma_k)

    tau_tot = torch.tensor(0.0, dtype=pos.dtype, device=pos.device)
    for s in range(p0.shape[0]):
        if not active[s]:
            continue
        D_s = D_mid[s]
        E_s = E_mid[s]
        Sigma_beam_2d = D_s @ Sigma_pix @ D_s.T
        Sigma_beam_3d = E_s @ Sigma_beam_2d @ E_s.T
        Sigma_eff = Sigma_k + Sigma_beam_3d
        det_eff = torch.linalg.det(Sigma_eff)
        norm_factor = torch.sqrt(det_k / det_eff)
        diff = x_mid[s] - mu_k
        q = diff @ torch.linalg.solve(Sigma_eff, diff)
        tau_tot = tau_tot + ds[s] * sigma_val * norm_factor * torch.exp(-0.5 * q)
    return 1.0 - torch.exp(-tau_tot)

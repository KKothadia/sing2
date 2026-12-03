"""Stage D Task 1 Validation Tests: Full Variational ODE, Complete-Trajectory FD,
2x2 Sachs Jacobi Map, and EWA Beam Convolution vs. Monte Carlo Ray Bundle."""

from __future__ import annotations

import math
import torch

from src.audit.variational import (
    eval_ewa_jacobi_gaussian_beam,
    geodesic_jacobians,
    integrate_variational_rk4,
)
from src.physics.diff_raytracer import compute_local_ray_transfer, integrate_geodesics


def test_acceleration_jacobians_da_dx_da_dv_and_traceless():
    """Verify exact da/dx, da/dv against central FD and confirm trace(da/dv) == 0."""
    pos = torch.tensor([[3.1, 2.3, -0.7]], dtype=torch.float64)
    vel = torch.tensor([[-0.95, 0.2, 0.15]], dtype=torch.float64)
    rs = 1.0
    acc, da_dx, da_dv = geodesic_jacobians(pos, vel, rs)

    # Trace of da/dv must be zero (x . (L x x) == 0 -> phase-space volume conserved)
    tr_dv = torch.trace(da_dv[0]).item()
    assert abs(tr_dv) < 1e-14, f"da/dv should be traceless, got {tr_dv}"

    eps = 1e-7
    fd_dx = torch.zeros(3, 3, dtype=torch.float64)
    fd_dv = torch.zeros(3, 3, dtype=torch.float64)
    for j in range(3):
        dp = torch.zeros_like(pos)
        dp[0, j] = eps
        ap, _, _ = geodesic_jacobians(pos + dp, vel, rs)
        am, _, _ = geodesic_jacobians(pos - dp, vel, rs)
        fd_dx[:, j] = ((ap - am) / (2.0 * eps)).squeeze(0)

        avp, _, _ = geodesic_jacobians(pos, vel + dp, rs)
        avm, _, _ = geodesic_jacobians(pos, vel - dp, rs)
        fd_dv[:, j] = ((avp - avm) / (2.0 * eps)).squeeze(0)

    assert torch.allclose(da_dx[0], fd_dx, atol=1e-7)
    assert torch.allclose(da_dv[0], fd_dv, atol=1e-7)


def test_full_trajectory_variational_matches_finite_differences():
    """Compare propagated 6x6 Phi(lambda) against central finite differences
    of a complete multi-step curved trajectory (fixed step schedule)."""
    pos0 = torch.tensor([[13.0, 3.6, 0.4]], dtype=torch.float64)
    vel0 = torch.tensor([[-1.0, 0.0, 0.0]], dtype=torch.float64)
    mass = 0.5
    n_steps = 85

    # Fixed step schedule h_min=h_max=0.25 so both FD and variational ODE integrate
    # over identical affine parameter lambda = n_steps * 0.25 = 21.25.
    traj = integrate_variational_rk4(
        pos0, vel0, mass=mass, num_steps=n_steps, step_coeff=1.0, h_min=0.25, h_max=0.25, r_escape=None
    )
    Phi_end = traj["Phi"][-1, 0]  # [6, 6]

    def _run_end(p, v):
        res = integrate_geodesics(
            p, v, mass=mass, num_steps=n_steps, step_coeff=1.0, h_min=0.25, h_max=0.25, r_escape=None
        )
        return res["pos"][-1, 0], res["vel"][-1, 0]

    eps = 1e-6
    Phi_fd = torch.zeros(6, 6, dtype=torch.float64)
    for j in range(3):
        dp = torch.zeros_like(pos0)
        dp[0, j] = eps
        pp, vp = _run_end(pos0 + dp, vel0)
        pm, vm = _run_end(pos0 - dp, vel0)
        Phi_fd[:3, j] = (pp - pm) / (2.0 * eps)
        Phi_fd[3:, j] = (vp - vm) / (2.0 * eps)

        pvp, vvp = _run_end(pos0, vel0 + dp)
        pvm, vvm = _run_end(pos0, vel0 - dp)
        Phi_fd[:3, 3 + j] = (pvp - pvm) / (2.0 * eps)
        Phi_fd[3:, 3 + j] = (vvp - vvm) / (2.0 * eps)

    rel_err = torch.linalg.norm(Phi_end - Phi_fd) / torch.linalg.norm(Phi_fd)
    assert rel_err < 1e-4, f"Complete-trajectory Phi mismatch: rel_err={rel_err.item():.6f}"


def test_sachs_screen_jacobi_map_and_local_vs_accumulated_audit():
    """Verify the 2x2 Sachs Jacobi map D(lambda) against pixel-ray FD perturbations
    and quantify how much Stage C's single-step tidal_J underestimates bundle shear."""
    pos0 = torch.tensor([[13.0, 3.3, 0.0]], dtype=torch.float64)
    vel0 = torch.tensor([[-1.0, 0.0, 0.0]], dtype=torch.float64)
    mass = 0.5
    n_steps = 90

    traj = integrate_variational_rk4(
        pos0, vel0, mass=mass, num_steps=n_steps, step_coeff=1.0, h_min=0.22, h_max=0.22, r_escape=None
    )
    D_end = traj["D"][-1, 0]    # [2, 2]
    E0 = traj["E0"][0]          # [3, 2]
    E_end = traj["E"][-1, 0]    # [3, 2]

    # Check finite-difference transverse deflection of two orthogonal camera angle rays
    eps = 1e-6
    D_fd = torch.zeros(2, 2, dtype=torch.float64)
    for a in range(2):
        dv = eps * E0[:, a].unsqueeze(0)
        rp = integrate_geodesics(
            pos0, vel0 + dv, mass=mass, num_steps=n_steps, step_coeff=1.0, h_min=0.22, h_max=0.22, r_escape=None
        )["pos"][-1, 0]
        rm = integrate_geodesics(
            pos0, vel0 - dv, mass=mass, num_steps=n_steps, step_coeff=1.0, h_min=0.22, h_max=0.22, r_escape=None
        )["pos"][-1, 0]
        D_fd[:, a] = E_end.T @ ((rp - rm) / (2.0 * eps))

    assert torch.allclose(D_end, D_fd, atol=1e-4), f"D_end vs D_fd mismatch:\n{D_end}\nvs\n{D_fd}"

    # Audit comparison: Stage C's single-step tidal_J has singular values ≈ 1.0,
    # whereas the normalized accumulated Sachs Jacobi map D / lambda exhibits strong
    # gravitational lensing anisotropy (shear) near the photon sphere!
    total_lam = n_steps * 0.22
    D_norm = D_end / total_lam  # In flat space, D / lambda == I_2
    svals_D = torch.linalg.svdvals(D_norm)
    anisotropy_D = (svals_D[0] / svals_D[1]).item()

    # Evaluate Stage C's local tidal_J at periapsis
    r_all = torch.linalg.norm(traj["pos"][:, 0], dim=-1)
    idx_min = int(torch.argmin(r_all).item())
    _, tidal_J_peri = compute_local_ray_transfer(
        traj["pos"][idx_min, 0].unsqueeze(0),
        traj["vel"][idx_min, 0].unsqueeze(0),
        torch.tensor([0.22], dtype=torch.float64),
        2.0 * mass,
    )
    svals_local = torch.linalg.svdvals(tidal_J_peri[0])
    anisotropy_local = (svals_local[0] / svals_local[-1]).item()
    assert anisotropy_D > 1.3 and anisotropy_local < 1.05, (
        f"Expected strong accumulated shear ({anisotropy_D:.3f}) vs near-identity local ({anisotropy_local:.3f})"
    )


def test_ewa_jacobi_gaussian_matches_monte_carlo_ray_bundle():
    """Verify physically consistent 2x2 Sachs EWA beam convolution against a 121-ray
    Monte Carlo pixel-cone integral, and check Stage C's |det J|^-1/2 behavior."""
    pos0 = torch.tensor([[13.0, 3.4, 0.0]], dtype=torch.float64)
    vel0 = torch.tensor([[-1.0, 0.0, 0.0]], dtype=torch.float64)
    mass = 0.5
    n_steps = 85
    h_val = 0.25

    traj = integrate_variational_rk4(
        pos0, vel0, mass=mass, num_steps=n_steps, step_coeff=1.0, h_min=h_val, h_max=h_val, r_escape=None
    )
    # Place a narrow 3D Gaussian on the deflected ray path behind/near periapsis
    pos_arr = traj["pos"][:, 0]
    mu_k = pos_arr[52].clone() + torch.tensor([0.0, 0.08, 0.0], dtype=torch.float64)
    Sigma_k = torch.diag(torch.tensor([0.12**2, 0.12**2, 0.12**2], dtype=torch.float64))
    sigma_val = 1.5
    sigma_pix = 0.025  # pixel angular std (rad)

    # 1. Exact Monte Carlo pixel-cone ground truth (11x11 Gauss-Hermite / grid importance samples)
    E0 = traj["E0"][0]
    grid = torch.linspace(-2.5, 2.5, 11, dtype=torch.float64)
    g1, g2 = torch.meshgrid(grid, grid, indexing="ij")
    w = torch.exp(-0.5 * (g1**2 + g2**2))
    w = w / w.sum()
    offsets = (g1.reshape(-1, 1) * E0[:, 0] + g2.reshape(-1, 1) * E0[:, 1]) * sigma_pix
    v_mc = vel0.expand(offsets.shape[0], 3) + offsets
    v_mc = v_mc / torch.linalg.norm(v_mc, dim=-1, keepdim=True)
    p_mc = pos0.expand(offsets.shape[0], 3)
    res_mc = integrate_geodesics(
        p_mc, v_mc, mass=mass, num_steps=n_steps, step_coeff=1.0, h_min=h_val, h_max=h_val, r_escape=None
    )
    p_mid_mc = 0.5 * (res_mc["pos"][:-1] + res_mc["pos"][1:])
    ds_mc = torch.linalg.norm(res_mc["pos"][1:] - res_mc["pos"][:-1], dim=-1)
    diff_mc = p_mid_mc - mu_k.view(1, 1, 3)
    inv_Sig = torch.linalg.inv(Sigma_k)
    q_mc = torch.einsum("sni,ij,snj->sn", diff_mc, inv_Sig, diff_mc)
    tau_mc = (ds_mc * sigma_val * torch.exp(-0.5 * q_mc)).sum(dim=0)
    alpha_mc = float(((1.0 - torch.exp(-tau_mc)) * w.reshape(-1)).sum().item())

    # 2. Infinitesimal central-ray point integral (no beam convolution)
    p_mid_0 = 0.5 * (pos_arr[:-1] + pos_arr[1:])
    ds_0 = torch.linalg.norm(pos_arr[1:] - pos_arr[:-1], dim=-1)
    diff_0 = p_mid_0 - mu_k.unsqueeze(0)
    q_0 = torch.einsum("si,ij,sj->s", diff_0, inv_Sig, diff_0)
    alpha_pt = float((1.0 - torch.exp(-(ds_0 * sigma_val * torch.exp(-0.5 * q_0)).sum())).item())

    # 3. Physically consistent 2x2 Sachs-Jacobi EWA beam convolution
    alpha_ewa = float(
        eval_ewa_jacobi_gaussian_beam(traj, mu_k, Sigma_k, sigma_val, sigma_pix).item()
    )

    err_pt = abs(alpha_pt - alpha_mc)
    err_ewa = abs(alpha_ewa - alpha_mc)
    assert err_ewa < err_pt * 0.5, (
        f"Sachs-EWA ({alpha_ewa:.4f}) should match MC bundle ({alpha_mc:.4f}) "
        f"much closer than point ray ({alpha_pt:.4f})"
    )

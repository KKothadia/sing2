"""Stage B Numerical & Mathematical Validation Suite.

Covers:
1. Finite-difference validation specifically for the local ray-transfer Jacobian
   (both against quadratic Taylor step, true RK4 step convergence, and autodiff grads).
2. Step-size convergence tests against SciPy DOP853.
3. Long-trajectory conservation checks (angular momentum & orbital planarity).
4. Photon-sphere and capture-boundary tests near b_c = (3*sqrt(3)/2) * r_s.
5. Event-based termination & emission-volume crossing tests (escape / capture / coarse steps).
6. Numerical stability across coarse-to-fine integration step sizes.
"""

from __future__ import annotations

import math
import numpy as np
import torch

from src.data.synthetic import generate_camera_rays, make_lookat_camera
from src.physics.diff_raytracer import (
    compute_local_ray_transfer,
    integrate_geodesics,
    rk4_step_torch,
)
from src.physics.schwarzschild import trace_ray_dop853, trace_rays_rk4


# ---------------------------------------------------------------------------
# 1. Local Ray-Transfer Jacobian Validation (FD + RK4 + Autodiff Gradients)
# ---------------------------------------------------------------------------

def test_jacobian_converges_to_true_rk4_jacobian():
    """As step size h shrinks, tidal_J = I + 0.5*h^2*(da/dx) must converge toward
    the exact finite-difference spatial Jacobian of an RK4 step dx_next/dx."""
    pos = torch.tensor([[3.0, 2.2, 0.4]], dtype=torch.float64)
    vel = torch.tensor([[-1.0, 0.15, -0.05]], dtype=torch.float64)
    rs = 1.0
    eps = 1e-6

    errors = []
    for h_val in (0.12, 0.06, 0.03):
        h = torch.tensor([h_val], dtype=torch.float64)
        _, tidal_J = compute_local_ray_transfer(pos, vel, h, rs)

        rk4_J = torch.zeros(3, 3, dtype=torch.float64)
        for j in range(3):
            dp = torch.zeros_like(pos)
            dp[0, j] = eps
            p_plus, _ = rk4_step_torch(pos + dp, vel, h.unsqueeze(-1), rs)
            p_minus, _ = rk4_step_torch(pos - dp, vel, h.unsqueeze(-1), rs)
            rk4_J[:, j] = ((p_plus - p_minus) / (2.0 * eps)).squeeze(0)

        err = torch.linalg.norm(tidal_J[0] - rk4_J).item()
        errors.append(err)

    assert errors[1] < errors[0] * 0.3, f"Expected O(h^3) decay, got {errors}"
    assert errors[2] < errors[1] * 0.3, f"Expected O(h^3) decay, got {errors}"
    assert errors[2] < 2e-5, f"Final Jacobian error too large: {errors[2]}"


def test_gradients_through_local_ray_transfer_match_fd():
    """Backpropagating a loss through compute_local_ray_transfer w.r.t. pos, vel, rs
    must match central finite differences."""
    pos = torch.tensor([[2.8, 1.9, -0.6]], dtype=torch.float64, requires_grad=True)
    vel = torch.tensor([[-0.9, 0.25, 0.1]], dtype=torch.float64, requires_grad=True)
    rs = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
    h = torch.tensor([0.08], dtype=torch.float64)

    def _loss(p, v, r_s):
        acc, J = compute_local_ray_transfer(p, v, h, r_s)
        return (acc ** 2).sum() + (J ** 2).sum() + torch.linalg.det(J).sum()

    loss = _loss(pos, vel, rs)
    loss.backward()

    eps = 1e-6
    with torch.no_grad():
        fd_rs = (_loss(pos, vel, rs + eps) - _loss(pos, vel, rs - eps)) / (2.0 * eps)
        d_p = torch.tensor([[0.3, -0.5, 0.2]], dtype=torch.float64)
        d_v = torch.tensor([[-0.1, 0.4, -0.3]], dtype=torch.float64)
        fd_dir = (
            _loss(pos + eps * d_p, vel + eps * d_v, rs)
            - _loss(pos - eps * d_p, vel - eps * d_v, rs)
        ) / (2.0 * eps)

    ad_dir = (pos.grad * d_p).sum() + (vel.grad * d_v).sum()
    assert abs(rs.grad.item() - fd_rs.item()) / (abs(fd_rs.item()) + 1e-8) < 1e-5
    assert abs(ad_dir.item() - fd_dir.item()) / (abs(fd_dir.item()) + 1e-8) < 1e-5


# ---------------------------------------------------------------------------
# 2. Step-Size Convergence Against DOP853
# ---------------------------------------------------------------------------

def test_step_size_convergence_against_dop853():
    """Refining step_coeff must monotonically reduce final direction error vs DOP853."""
    mass = 0.5
    b = 3.0  # strong lensing near b_c ≈ 2.598
    p0_np = np.array([25.0, b, 0.0], dtype=np.float64)
    v0_np = np.array([-1.0, 0.0, 0.0], dtype=np.float64)
    out_ref, _, vf_ref = trace_ray_dop853(
        p0_np, v0_np, mass=mass, r_escape=26.0, rtol=1e-11, atol=1e-13
    )
    assert out_ref == 2
    vf_ref_u = vf_ref / np.linalg.norm(vf_ref)

    p0 = torch.tensor(p0_np[None, :], dtype=torch.float64)
    v0 = torch.tensor(v0_np[None, :], dtype=torch.float64)

    angle_errors = []
    for coeff in (0.08, 0.04, 0.02, 0.01):
        traj = integrate_geodesics(
            p0,
            v0,
            mass=mass,
            num_steps=8000,
            step_coeff=coeff,
            h_min=0.002,
            h_max=1.0,
            r_escape=26.0,
        )
        assert int(traj["outcome"][0].item()) == 2
        vf = traj["vel"][-1, 0].numpy()
        vf_u = vf / np.linalg.norm(vf)
        ang = float(np.arccos(np.clip(np.dot(vf_u, vf_ref_u), -1.0, 1.0)))
        angle_errors.append(ang)

    for i in range(len(angle_errors) - 1):
        assert angle_errors[i + 1] < angle_errors[i], (
            f"Non-monotonic convergence across step_coeff: {angle_errors}"
        )
    assert angle_errors[-1] < 1e-4, f"Finest RK4 error vs DOP853 too high: {angle_errors[-1]}"


# ---------------------------------------------------------------------------
# 3. Long-Trajectory Conservation Checks
# ---------------------------------------------------------------------------

def test_long_trajectory_conservation_and_planarity():
    """Verify angular momentum L and orbital planarity over a long grazing trajectory."""
    mass = 0.5
    pos = np.array([[60.0, 2.8, 0.7], [60.0, -3.5, 1.2]], dtype=np.float64)
    vel = np.array([[-1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]], dtype=np.float64)
    L0 = np.cross(pos, vel)
    L0_hat = L0 / np.linalg.norm(L0, axis=-1, keepdims=True)

    res = trace_rays_rk4(
        pos, vel, mass=mass, max_steps=10000, base_step=0.03, r_escape=70.0
    )
    assert np.all(res.outcome == 2)
    Lf = np.cross(res.final_pos, res.final_vel)
    L_rel_drift = np.linalg.norm(Lf - L0, axis=-1) / np.linalg.norm(L0, axis=-1)
    assert np.all(L_rel_drift < 1e-5), f"Long-trajectory L drift: {L_rel_drift}"

    # Out-of-plane deviation x . L_hat / |x| should remain near zero
    out_of_plane = np.abs(np.sum(res.final_pos * L0_hat, axis=-1)) / np.linalg.norm(
        res.final_pos, axis=-1
    )
    assert np.all(out_of_plane < 1e-6), f"Orbital plane drift: {out_of_plane}"


# ---------------------------------------------------------------------------
# 4. Photon Sphere & Capture Boundary Tests
# ---------------------------------------------------------------------------

def test_photon_sphere_and_capture_boundary():
    """Rays tightly bracketing b_c = 1.5*sqrt(3)*r_s must exhibit capture vs large-angle
    photon-sphere grazing near r_min ≈ 1.5*r_s."""
    mass = 0.5
    rs = 2.0 * mass
    bc = 1.5 * math.sqrt(3.0) * rs

    # Tightly bracket capture boundary
    b_in = bc - 0.005 * rs
    b_out = bc + 0.005 * rs
    pos = np.array([[35.0, b_in, 0.0], [35.0, b_out, 0.0]], dtype=np.float64)
    vel = np.array([[-1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]], dtype=np.float64)

    res = trace_rays_rk4(pos, vel, mass=mass, max_steps=8000, base_step=0.02, r_escape=40.0)
    assert res.outcome[0] == 1, "Ray inside b_c should be captured"
    assert res.outcome[1] == 2, "Ray outside b_c should escape"
    # Escaping ray grazing b_c must approach the photon sphere (1.5 * rs)
    assert 1.48 * rs <= res.min_radius[1] <= 1.70 * rs, f"Unexpected r_min: {res.min_radius[1]}"

    # Measure true cumulative winding deflection angle along the escaping trajectory
    traj = integrate_geodesics(
        torch.tensor(pos[1:2], dtype=torch.float64),
        torch.tensor(vel[1:2], dtype=torch.float64),
        mass=mass,
        num_steps=8000,
        step_coeff=0.015,
        h_min=0.005,
        h_max=0.5,
        r_escape=40.0,
    )
    assert int(traj["outcome"][0].item()) == 2
    v = traj["vel"][:, 0]
    v_u = v / torch.linalg.norm(v, dim=-1, keepdim=True)
    dots = torch.clamp((v_u[:-1] * v_u[1:]).sum(dim=-1), -1.0, 1.0)
    cum_deflection = float(torch.acos(dots).sum().item())
    assert cum_deflection > 3.5, f"Expected >pi winding near photon sphere, got {cum_deflection}"


# ---------------------------------------------------------------------------
# 5. Event-Based Termination & Emission-Volume Crossing (Coarse-Step Fix)
# ---------------------------------------------------------------------------

def test_escape_capture_emission_crossing_and_coarse_budget():
    """Verify capture, emission-volume crossing, escape, and full traversal under coarse steps."""
    mass = 0.5
    # 3 canonical rays from R_cam = 13:
    #   ray 0: b=1.0 -> captured
    #   ray 1: b=3.5 -> crosses emission volume (r < 10.5) & escapes past r=14.0
    #   ray 2: b=11.5 -> outer escape
    pos0 = torch.tensor([[13.0, 1.0, 0.0], [13.0, 3.5, 0.0], [13.0, 11.5, 0.0]], dtype=torch.float32)
    vel0 = torch.tensor([[-1.0, 0.0, 0.0]] * 3, dtype=torch.float32)

    traj = integrate_geodesics(
        pos0, vel0, mass=mass, num_steps=80, step_coeff=0.095, h_min=0.02, h_max=1.4, r_escape=14.0
    )
    outcomes = traj["outcome"].tolist()
    assert outcomes == [1, 2, 2], f"Expected [captured, escaped, escaped], got {outcomes}"
    assert traj["alive"][-1, 0].item() < 0.05
    assert traj["alive"][-1, 1].item() > 0.99
    assert traj["alive"][-1, 2].item() > 0.99

    # Ray 1 must have crossed the emission volume (min radius < 4.0) and exited > 14.0
    r_traj_1 = torch.linalg.norm(traj["pos"][:, 1], dim=-1)
    assert r_traj_1.min().item() < 4.0
    assert r_traj_1[-1].item() > 14.0

    # Full camera view under coarse step_coeff=0.095, h_max=1.4 with event termination ceiling=80:
    # zero rays should remain unfinished (outcome == 0).
    cam = make_lookat_camera(radius=13.0, azimuth_rad=0.4, elevation_rad=0.3, height=16, width=16)
    o, d = generate_camera_rays(cam)
    cam_traj = integrate_geodesics(
        o, d, mass=mass, num_steps=80, step_coeff=0.095, h_min=0.02, h_max=1.4, r_escape=14.0
    )
    unfinished = int((cam_traj["outcome"] == 0).sum().item())
    assert unfinished == 0, f"Found {unfinished} unfinished rays under coarse adaptive budget"


# ---------------------------------------------------------------------------
# 6. Numerical Stability Across Step Sizes
# ---------------------------------------------------------------------------

def test_numerical_stability_across_step_sizes():
    """Verify NaN/Inf-free integration and bounded tidal_J across coarse-to-fine step sizes."""
    mass = 0.5
    rs = 2.0 * mass
    pos0 = torch.tensor(
        [[13.0, 1.5, 0.0], [13.0, 2.75, 0.2], [13.0, 5.0, -1.0]], dtype=torch.float32
    )
    vel0 = torch.tensor([[-1.0, 0.0, 0.0]] * 3, dtype=torch.float32)

    for coeff in (0.10, 0.06, 0.03, 0.015):
        traj = integrate_geodesics(
            pos0, vel0, mass=mass, num_steps=800, step_coeff=coeff, h_min=0.01, h_max=1.4, r_escape=14.0
        )
        assert torch.isfinite(traj["pos"]).all()
        assert torch.isfinite(traj["vel"]).all()
        assert torch.isfinite(traj["alive"]).all()
        assert traj["outcome"].tolist() == [1, 2, 2], f"Unstable outcome at coeff={coeff}"

        # Check local ray-transfer Jacobian stability along active steps
        h = traj["h"]
        act = h > 0.0
        acc, J = compute_local_ray_transfer(traj["pos"][:-1][act], traj["vel"][:-1][act], h[act], rs)
        assert torch.isfinite(acc).all() and torch.isfinite(J).all()
        dets = torch.linalg.det(J)
        assert (dets > 0.05).all() and (dets < 10.0).all(), f"Extreme det(J) at coeff={coeff}"

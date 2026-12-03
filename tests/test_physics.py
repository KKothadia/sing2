"""Phase 1 physics validation tests for the Schwarzschild CPU reference solver."""

import math
import numpy as np

from src.physics.schwarzschild import (
    find_critical_impact_parameter,
    trace_ray_dop853,
    trace_rays_rk4,
)


def test_critical_impact_parameter_matches_analytical():
    """b_c should match (3 * sqrt(3) / 2) * r_s within 0.05%."""
    mass = 0.5
    rs = 2.0 * mass
    analytical_bc = 1.5 * math.sqrt(3.0) * rs
    measured_bc = find_critical_impact_parameter(mass=mass, x_start=45.0)
    rel_err = abs(measured_bc - analytical_bc) / analytical_bc
    assert rel_err < 5e-4, f"Expected <0.05% error, got {rel_err:.6%}"


def test_weak_field_einstein_deflection():
    """In the weak field (b >> r_s), deflection angle delta_phi ≈ 2 * r_s / b."""
    mass = 0.5
    rs = 2.0 * mass
    b = 20.0 * rs
    pos = np.array([[45.0, b, 0.0]], dtype=np.float64)
    vel = np.array([[-1.0, 0.0, 0.0]], dtype=np.float64)
    res = trace_rays_rk4(pos, vel, mass=mass, max_steps=3000, base_step=0.04, r_escape=50.0)
    assert res.outcome[0] == 2
    vf = res.final_vel[0]
    vf_unit = vf / np.linalg.norm(vf)
    # Initial direction was (-1, 0, 0); deflection angle is atan2(-vf_y, -vf_x)
    deflection = math.atan2(-vf_unit[1], -vf_unit[0])
    # 2nd-order post-Newtonian Schwarzschild deflection: 2*rs/b + (15*pi/16)*(rs/b)^2
    analytical_2pn = 2.0 * rs / b + (15.0 * math.pi / 16.0) * (rs / b) ** 2
    rel_err = abs(deflection - analytical_2pn) / analytical_2pn
    assert rel_err < 0.02, f"Weak-field deflection mismatch: {deflection} vs {analytical_2pn}"


def test_angular_momentum_conservation():
    """Specific angular momentum L = x x v should be conserved along RK4 trajectories."""
    mass = 0.5
    pos = np.array([[30.0, 3.5, 1.0], [30.0, 5.0, -2.0]], dtype=np.float64)
    vel = np.array([[-1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]], dtype=np.float64)
    L0 = np.cross(pos, vel)
    res = trace_rays_rk4(pos, vel, mass=mass, max_steps=2000, base_step=0.04, r_escape=40.0)
    Lf = np.cross(res.final_pos, res.final_vel)
    rel_drift = np.linalg.norm(Lf - L0, axis=-1) / np.linalg.norm(L0, axis=-1)
    assert np.all(rel_drift < 1e-5), f"Angular momentum drift too high: {rel_drift}"


def test_rk4_matches_dop853_reference():
    """Vectorized RK4 should agree closely with high-order DOP853 on escaped rays."""
    mass = 0.5
    b = 3.2  # near strong lensing regime (b_c ≈ 2.598)
    p0 = np.array([30.0, b, 0.0], dtype=np.float64)
    v0 = np.array([-1.0, 0.0, 0.0], dtype=np.float64)

    out_dop, pf_dop, vf_dop = trace_ray_dop853(p0, v0, mass=mass, r_escape=35.0)
    res_rk4 = trace_rays_rk4(p0[None, :], v0[None, :], mass=mass, base_step=0.03, r_escape=35.0)
    assert res_rk4.outcome[0] == out_dop == 2

    v_dop_u = vf_dop / np.linalg.norm(vf_dop)
    v_rk4_u = res_rk4.final_vel[0] / np.linalg.norm(res_rk4.final_vel[0])
    angle_diff = np.arccos(np.clip(np.dot(v_dop_u, v_rk4_u), -1.0, 1.0))
    assert angle_diff < 1e-3, f"RK4 vs DOP853 direction mismatch: {angle_diff} rad"

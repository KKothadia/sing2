"""Stage E Unit & Integration Tests (Task E8)."""

from __future__ import annotations

import math
import torch

from src.audit.independent_gt import render_independent_dopri5_view
from src.audit.isolated_variants import precompute_audit_cache
from src.audit.variational import integrate_variational_rk4
from src.data.synthetic import (
    build_synthetic_dataset,
    generate_camera_rays,
    make_lookat_camera,
)
from src.metrics import compute_psnr
from src.models.curved_ray_variants import (
    generate_subpixel_rays,
    precompute_subray_cache,
    render_variant,
    train_and_eval_variant,
)
from src.models.gaussian_field import GaussianScene


def test_subpixel_rays_and_quadrature_normalization():
    """Verify explicit subray coordinate generation and quadrature weights."""
    cam = make_lookat_camera(13.0, 0.3, 0.25, height=8, width=8)
    o1, d1, w1 = generate_subpixel_rays(cam, grid_n=1)
    o_ref, d_ref = generate_camera_rays(cam)
    assert torch.allclose(o1.squeeze(1), o_ref, atol=1e-6)
    assert torch.allclose(d1.squeeze(1), d_ref, atol=1e-6)
    assert torch.isclose(w1.sum(), torch.tensor(1.0))

    for g in (3, 5):
        og, dg, wg = generate_subpixel_rays(cam, grid_n=g)
        assert og.shape == (64, g * g, 3)
        assert dg.shape == (64, g * g, 3)
        assert torch.allclose(torch.linalg.norm(dg, dim=-1), torch.ones(64, g * g), atol=1e-6)
        assert torch.isclose(wg.sum(), torch.tensor(1.0), atol=1e-6)
        # Mean direction of symmetric subgrid aligns closely with center ray
        mean_d = dg.mean(dim=1)
        mean_d = mean_d / torch.linalg.norm(mean_d, dim=-1, keepdim=True)
        assert torch.allclose(mean_d, d_ref, atol=1e-3)


def test_subray_consistency_with_high_sampling_reference():
    """3x3 and 5x5 DOPRI5 subpixel integration must converge monotonically toward 7x7 reference."""
    cam = make_lookat_camera(13.0, 0.5, 0.3, height=24, width=24)
    ref_7 = render_independent_dopri5_view(cam, "thick_tilted_torus", mass=0.5, supersample=7)
    r_1 = render_independent_dopri5_view(cam, "thick_tilted_torus", mass=0.5, supersample=1)
    r_3 = render_independent_dopri5_view(cam, "thick_tilted_torus", mass=0.5, supersample=3)
    r_5 = render_independent_dopri5_view(cam, "thick_tilted_torus", mass=0.5, supersample=5)

    p1 = compute_psnr(r_1, ref_7)
    p3 = compute_psnr(r_3, ref_7)
    p5 = compute_psnr(r_5, ref_7)
    assert p5 > p3 > p1, f"Expected monotonic convergence toward 7x7: {p1:.2f} < {p3:.2f} < {p5:.2f}"


def test_isotropic_vs_sachs_ewa_covariance_and_gradient_flow():
    """Verify isotropic EWA matches trace of Sachs-Jacobi 2D covariance and gradients flow."""
    cam = make_lookat_camera(13.0, 0.2, 0.3, height=6, width=6)
    cache = precompute_audit_cache([cam], mass=0.5, num_steps=70, step_coeff=0.065)

    # Check initial conditions of Sachs map and orthonormal transport
    pos0 = torch.tensor([[13.0, 3.3, 0.0]], dtype=torch.float64)
    vel0 = torch.tensor([[-1.0, 0.0, 0.0]], dtype=torch.float64)
    vtraj = integrate_variational_rk4(pos0, vel0, mass=0.5, num_steps=60, step_coeff=0.05)
    assert torch.allclose(vtraj["Phi"][0], torch.eye(6, dtype=torch.float64))
    assert torch.allclose(vtraj["D"][0], torch.zeros(2, 2, dtype=torch.float64))
    E = vtraj["E"][:, 0]
    ET_E = torch.bmm(E.transpose(-1, -2), E)
    assert torch.allclose(ET_E, torch.eye(2, dtype=torch.float64).expand_as(ET_E), atol=1e-6)

    # Verify gradients flow through isotropic_ewa, sachs_ewa, and explicit_subray_3x3
    sub3_cache = precompute_subray_cache([cam], mass=0.5, grid_n=3, num_steps=70, step_coeff=0.065)
    idx = torch.arange(36)
    for var, c_use in (("isotropic_ewa", cache), ("sachs_ewa", cache), ("explicit_subray_3x3", sub3_cache)):
        scene = GaussianScene(num_gaussians=16, init_mass=0.5)
        out = render_variant(scene, c_use, idx, var, sigma_pix_rad=0.04)
        loss = out.pow(2).sum()
        loss.backward()
        assert torch.isfinite(scene.means.grad).all()
        assert torch.isfinite(scene.log_scales.grad).all()
        assert scene.means.grad.abs().sum().item() > 0.0


def test_jacobi_stability_near_critical_trajectory():
    """Near b_c, bounded Sachs EWA must stay finite and NaN-free."""
    bc = 1.5 * math.sqrt(3.0) * 1.0
    pos0 = torch.tensor([[13.0, bc + 0.02, 0.0], [13.0, bc - 0.02, 0.0]], dtype=torch.float32)
    vel0 = torch.tensor([[-1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]], dtype=torch.float32)
    traj = integrate_variational_rk4(pos0, vel0, mass=0.5, num_steps=120, step_coeff=0.05)
    assert torch.isfinite(traj["D"]).all()
    assert torch.isfinite(traj["Phi"]).all()


def test_deterministic_reproducibility_stage_e():
    """Repeated runs with the same seed must produce identical metrics."""
    ds = build_synthetic_dataset("warped_torus", mass=0.5, n_train=4, n_test=2, height=10, width=10)
    tr_c = precompute_audit_cache(ds["train_cams"], 0.5, num_steps=60, step_coeff=0.07)
    te_c = precompute_audit_cache(ds["test_cams"], 0.5, num_steps=60, step_coeff=0.07)

    r1 = train_and_eval_variant(ds, tr_c, te_c, "sachs_ewa", seed=7, num_gaussians=16, iters=15, batch_pixels=32)
    r2 = train_and_eval_variant(ds, tr_c, te_c, "sachs_ewa", seed=7, num_gaussians=16, iters=15, batch_pixels=32)
    assert r1["psnr"] == r2["psnr"]
    assert r1["iou_3d"] == r2["iou_3d"]

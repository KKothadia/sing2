"""Phase 2 gradient validation tests: PyTorch autodiff vs central finite differences."""

import torch

from src.physics.diff_raytracer import compute_local_ray_transfer, integrate_geodesics


def _scalar_ray_loss(
    pos0: torch.Tensor,
    vel0: torch.Tensor,
    mass: torch.Tensor,
    use_checkpoint: bool = False,
) -> torch.Tensor:
    traj = integrate_geodesics(
        pos0,
        vel0,
        mass=mass,
        num_steps=45,
        step_coeff=0.04,
        h_min=0.02,
        h_max=0.5,
        use_checkpoint=use_checkpoint,
    )
    final_pos = traj["pos"][-1]
    final_vel = traj["vel"][-1]
    alive = traj["alive"][-1]
    return (alive * (final_pos.pow(2).sum(dim=-1) + final_vel.pow(2).sum(dim=-1))).sum()


def test_autodiff_matches_finite_differences():
    """Verify gradients w.r.t. pos0, vel0, and mass against central finite differences."""
    torch.manual_seed(0)
    pos0 = torch.tensor([[14.0, 3.6, 0.4], [14.0, 5.2, -0.8]], dtype=torch.float64, requires_grad=True)
    vel0 = torch.tensor([[-1.0, 0.0, 0.0], [-1.0, 0.02, 0.0]], dtype=torch.float64, requires_grad=True)
    mass = torch.tensor(0.5, dtype=torch.float64, requires_grad=True)

    loss = _scalar_ray_loss(pos0, vel0, mass)
    loss.backward()

    eps = 1e-6

    # Check mass gradient
    with torch.no_grad():
        l_plus = _scalar_ray_loss(pos0.detach(), vel0.detach(), mass.detach() + eps)
        l_minus = _scalar_ray_loss(pos0.detach(), vel0.detach(), mass.detach() - eps)
        fd_mass = (l_plus - l_minus) / (2.0 * eps)
    rel_err_mass = abs(mass.grad.item() - fd_mass.item()) / (abs(fd_mass.item()) + 1e-8)
    assert rel_err_mass < 1e-4, f"Mass grad mismatch: {mass.grad.item()} vs {fd_mass.item()}"

    # Check directional derivative w.r.t. pos0 and vel0
    d_pos = torch.randn_like(pos0)
    d_vel = torch.randn_like(vel0)
    autodiff_dir = (pos0.grad * d_pos).sum() + (vel0.grad * d_vel).sum()
    with torch.no_grad():
        l_p = _scalar_ray_loss(pos0.detach() + eps * d_pos, vel0.detach() + eps * d_vel, mass.detach())
        l_m = _scalar_ray_loss(pos0.detach() - eps * d_pos, vel0.detach() - eps * d_vel, mass.detach())
        fd_dir = (l_p - l_m) / (2.0 * eps)
    rel_err_dir = abs(autodiff_dir.item() - fd_dir.item()) / (abs(fd_dir.item()) + 1e-8)
    assert rel_err_dir < 1e-4, f"Directional grad mismatch: {autodiff_dir.item()} vs {fd_dir.item()}"


def test_checkpoint_matches_standard_autodiff():
    """Checkpointed RK4 must produce identical values and gradients to unrolled autodiff."""
    pos0_a = torch.tensor([[12.0, 4.0, 0.5]], dtype=torch.float64, requires_grad=True)
    vel0_a = torch.tensor([[-1.0, 0.0, 0.0]], dtype=torch.float64, requires_grad=True)
    mass_a = torch.tensor(0.5, dtype=torch.float64, requires_grad=True)

    pos0_b = pos0_a.detach().clone().requires_grad_(True)
    vel0_b = vel0_a.detach().clone().requires_grad_(True)
    mass_b = mass_a.detach().clone().requires_grad_(True)

    loss_a = _scalar_ray_loss(pos0_a, vel0_a, mass_a, use_checkpoint=False)
    loss_a.backward()

    loss_b = _scalar_ray_loss(pos0_b, vel0_b, mass_b, use_checkpoint=True)
    loss_b.backward()

    assert torch.allclose(loss_a, loss_b, atol=1e-10)
    assert torch.allclose(mass_a.grad, mass_b.grad, atol=1e-8)
    assert torch.allclose(pos0_a.grad, pos0_b.grad, atol=1e-8)
    assert torch.allclose(vel0_a.grad, vel0_b.grad, atol=1e-8)


def test_local_ray_transfer_jacobian_matches_autodiff():
    """Analytical tidal_J should match finite-difference dx_next/dx for small h."""
    pos = torch.tensor([[4.0, 3.0, 0.5]], dtype=torch.float64, requires_grad=True)
    vel = torch.tensor([[-1.0, 0.1, 0.0]], dtype=torch.float64)
    h = torch.tensor([0.05], dtype=torch.float64)
    rs = 1.0

    _, tidal_J = compute_local_ray_transfer(pos, vel, h, rs)

    # Compare against exact Taylor step x_next = x + h*v + 0.5*h^2*a(x, v)
    eps = 1e-6
    J_fd = torch.zeros(3, 3, dtype=torch.float64)
    for j in range(3):
        dp = torch.zeros_like(pos)
        dp[0, j] = eps
        a_p, _ = compute_local_ray_transfer(pos.detach() + dp, vel, h, rs)
        a_m, _ = compute_local_ray_transfer(pos.detach() - dp, vel, h, rs)
        x_p = (pos.detach() + dp) + h * vel + 0.5 * (h ** 2) * a_p
        x_m = (pos.detach() - dp) + h * vel + 0.5 * (h ** 2) * a_m
        J_fd[:, j] = ((x_p - x_m) / (2.0 * eps)).squeeze(0)

    assert torch.allclose(tidal_J[0], J_fd, atol=1e-5), f"tidal_J mismatch:\n{tidal_J[0]}\nvs\n{J_fd}"

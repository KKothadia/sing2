"""Differentiable PyTorch Schwarzschild Null-Geodesic Integrator (Phase 2).

Supports batched [N, 3] ray integration with gradients w.r.t.:
- initial ray positions / directions (pos0, vel0)
- black-hole mass M (r_s = 2M)
- optional gradient checkpointing for memory efficiency
- optional local ray-transfer Jacobian propagation for curvature-aware 3DGS
"""

from __future__ import annotations

import torch
from torch.utils.checkpoint import checkpoint


def geodesic_acceleration_torch(
    pos: torch.Tensor, vel: torch.Tensor, rs: torch.Tensor | float, eps: float = 1e-6
) -> torch.Tensor:
    """Compute Schwarzschild null-geodesic acceleration for [..., 3] tensors."""
    r2 = (pos * pos).sum(dim=-1, keepdim=True)
    r = torch.sqrt(r2 + eps * eps)
    L = torch.cross(pos, vel, dim=-1)
    L2 = (L * L).sum(dim=-1, keepdim=True)
    factor = -1.5 * rs * L2 / (r2 * r2 * r)
    return factor * pos


def rk4_step_torch(
    pos: torch.Tensor, vel: torch.Tensor, h: torch.Tensor, rs: torch.Tensor | float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single vectorized RK4 step on [N, 3] tensors."""
    k1x = vel
    k1v = geodesic_acceleration_torch(pos, vel, rs)

    p2 = pos + 0.5 * h * k1x
    v2 = vel + 0.5 * h * k1v
    k2x = v2
    k2v = geodesic_acceleration_torch(p2, v2, rs)

    p3 = pos + 0.5 * h * k2x
    v3 = vel + 0.5 * h * k2v
    k3x = v3
    k3v = geodesic_acceleration_torch(p3, v3, rs)

    p4 = pos + h * k3x
    v4 = vel + h * k3v
    k4x = v4
    k4v = geodesic_acceleration_torch(p4, v4, rs)

    next_pos = pos + (h / 6.0) * (k1x + 2.0 * k2x + 2.0 * k3x + k4x)
    next_vel = vel + (h / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)
    return next_pos, next_vel


def _rk4_chunk(
    pos: torch.Tensor,
    vel: torch.Tensor,
    rs: torch.Tensor,
    n_steps: int,
    step_coeff: float,
    h_min: float,
    h_max: float,
    horizon_eps: float,
    r_escape: float | None = None,
    r_capture_stop: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run a chunk of RK4 steps, returning (pos_traj, vel_traj, alive_traj, h_traj)."""
    pos_list = []
    vel_list = []
    alive_list = []
    h_list = []

    alive = torch.ones(pos.shape[0], dtype=pos.dtype, device=pos.device)
    active = torch.ones(pos.shape[0], dtype=torch.bool, device=pos.device)

    for _ in range(n_steps):
        r = torch.linalg.norm(pos, dim=-1, keepdim=True)
        h = torch.clamp(step_coeff * r, min=h_min, max=h_max)

        if r_escape is not None or r_capture_stop is not None:
            r_flat = r.squeeze(-1)
            radial_out = (pos * vel).sum(dim=-1) > 0.0
            if r_escape is not None:
                active = active & ~((r_flat > r_escape) & radial_out)
            if r_capture_stop is not None:
                active = active & ~(r_flat < r_capture_stop)

        act_col = active.unsqueeze(-1)
        h_eff = torch.where(act_col, h, torch.zeros_like(h))

        next_pos_raw, next_vel_raw = rk4_step_torch(pos, vel, h_eff, rs)
        next_pos = torch.where(act_col, next_pos_raw, pos)
        next_vel = torch.where(act_col, next_vel_raw, vel)

        r_next = torch.linalg.norm(next_pos, dim=-1)
        # Smooth horizon absorption factor: 1 outside horizon, 0 inside
        step_alive = torch.sigmoid((r_next - rs) / horizon_eps)
        alive = torch.where(active, alive * step_alive, alive)

        pos_list.append(next_pos)
        vel_list.append(next_vel)
        alive_list.append(alive)
        h_list.append(h_eff.squeeze(-1))
        pos, vel = next_pos, next_vel

    return (
        torch.stack(pos_list, dim=0),
        torch.stack(vel_list, dim=0),
        torch.stack(alive_list, dim=0),
        torch.stack(h_list, dim=0),
    )


def integrate_geodesics(
    pos0: torch.Tensor,
    vel0: torch.Tensor,
    mass: torch.Tensor | float = 0.5,
    num_steps: int = 80,
    step_coeff: float = 0.04,
    h_min: float = 0.02,
    h_max: float = 1.2,
    horizon_eps: float = 0.03,
    r_escape: float | None = None,
    r_capture_stop: float | None = None,
    use_checkpoint: bool = False,
    chunk_size: int = 20,
) -> dict[str, torch.Tensor]:
    """Integrate [N, 3] null geodesics with adaptive stepping and optional
    explicit event-based termination.

    When r_escape is provided, rays moving outward with r > r_escape are marked
    escaped and frozen; when r_capture_stop is provided (defaults to 0.85 * rs
    if r_escape is set), captured rays are frozen. The loop exits early once all
    rays in the batch have terminated.

    Returns dict with:
      - pos: [S_run+1, N, 3]
      - vel: [S_run+1, N, 3]
      - alive: [S_run+1, N] smooth survival probability (1 = not captured by horizon)
      - h: [S_run, N] step sizes (0 for already-terminated rays)
      - outcome: [N] int8 (0 = max_steps, 1 = captured, 2 = escaped)
      - steps_taken: [N] int64 number of active steps per ray
    """
    if not isinstance(mass, torch.Tensor):
        mass_t = torch.tensor(mass, dtype=pos0.dtype, device=pos0.device)
    else:
        mass_t = mass
    rs = 2.0 * mass_t

    if r_escape is not None and r_capture_stop is None:
        r_capture_stop = 0.85 * float(rs.detach().item())

    pos_chunks = [pos0.unsqueeze(0)]
    vel_chunks = [vel0.unsqueeze(0)]
    alive0 = torch.sigmoid((torch.linalg.norm(pos0, dim=-1) - rs) / horizon_eps)
    alive_chunks = [alive0.unsqueeze(0)]
    h_chunks = []

    n_rays = pos0.shape[0]
    outcome = torch.zeros(n_rays, dtype=torch.int8, device=pos0.device)
    steps_taken = torch.zeros(n_rays, dtype=torch.int64, device=pos0.device)

    cur_pos, cur_vel = pos0, vel0
    cur_alive = alive0
    steps_done = 0
    while steps_done < num_steps:
        n_sub = min(chunk_size, num_steps - steps_done)
        if use_checkpoint and torch.is_grad_enabled() and (
            cur_pos.requires_grad or cur_vel.requires_grad or rs.requires_grad
        ):
            p_c, v_c, a_c, h_c = checkpoint(
                _rk4_chunk,
                cur_pos,
                cur_vel,
                rs,
                n_sub,
                step_coeff,
                h_min,
                h_max,
                horizon_eps,
                r_escape,
                r_capture_stop,
                use_reentrant=False,
            )
        else:
            p_c, v_c, a_c, h_c = _rk4_chunk(
                cur_pos,
                cur_vel,
                rs,
                n_sub,
                step_coeff,
                h_min,
                h_max,
                horizon_eps,
                r_escape,
                r_capture_stop,
            )
        # Chain cumulative survival across chunks
        a_c = a_c * cur_alive.unsqueeze(0)
        pos_chunks.append(p_c)
        vel_chunks.append(v_c)
        alive_chunks.append(a_c)
        h_chunks.append(h_c)
        steps_taken = steps_taken + (h_c > 0.0).sum(dim=0)

        cur_pos = p_c[-1]
        cur_vel = v_c[-1]
        cur_alive = a_c[-1]
        steps_done += n_sub

        if r_escape is not None or r_capture_stop is not None:
            r_cur = torch.linalg.norm(cur_pos, dim=-1)
            radial_out = (cur_pos * cur_vel).sum(dim=-1) > 0.0
            still_active = torch.ones(n_rays, dtype=torch.bool, device=pos0.device)
            if r_escape is not None:
                escaped = (r_cur > r_escape) & radial_out
                outcome = torch.where((outcome == 0) & escaped, torch.tensor(2, dtype=torch.int8, device=pos0.device), outcome)
                still_active = still_active & ~escaped
            if r_capture_stop is not None:
                captured = r_cur < r_capture_stop
                outcome = torch.where((outcome == 0) & captured, torch.tensor(1, dtype=torch.int8, device=pos0.device), outcome)
                still_active = still_active & ~captured
            if not torch.any(still_active):
                break

    return {
        "pos": torch.cat(pos_chunks, dim=0),
        "vel": torch.cat(vel_chunks, dim=0),
        "alive": torch.cat(alive_chunks, dim=0),
        "h": torch.cat(h_chunks, dim=0),
        "outcome": outcome,
        "steps_taken": steps_taken,
    }


def compute_local_ray_transfer(
    pos: torch.Tensor, vel: torch.Tensor, h: torch.Tensor, rs: torch.Tensor | float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute local 1st-order ray-transfer Jacobian blocks (dx_next/dx, dx_next/dv)
    and tidal acceleration gradient da/dx for curvature-aware Gaussian splatting.

    Given a ray state (pos [..., 3], vel [..., 3]) and step h [...],
    returns:
      - acc: [..., 3] local geodesic acceleration d^2 x / dlambda^2
      - tidal_J: [..., 3, 3] local spatial Jacobian of the step mapping
                 dx(lambda + h) / dx(lambda) ≈ I + 0.5 * h^2 * (da/dx)
    """
    r2 = (pos * pos).sum(dim=-1, keepdim=True) + 1e-8  # [..., 1]
    r = torch.sqrt(r2)
    L = torch.cross(pos, vel, dim=-1)  # [..., 3]
    L2 = (L * L).sum(dim=-1, keepdim=True)  # [..., 1]
    coeff = -1.5 * rs / (r2 * r2 * r)  # [..., 1]
    acc = coeff * L2 * pos  # [..., 3]

    # Spatial derivative da_i / dx_j of a = coeff * L2 * x:
    # da/dx = coeff * L2 * I + (-5 * coeff * L2 / r^2) * (x x^T) + coeff * x * (dL2/dx)^T
    # where d(L^2)/dx = 2 * (v x L)
    dL2_dx = 2.0 * torch.cross(vel, L, dim=-1)  # [..., 3]
    eye = torch.eye(3, dtype=pos.dtype, device=pos.device)
    xxT = pos.unsqueeze(-1) * pos.unsqueeze(-2)  # [..., 3, 3]
    xdL2T = pos.unsqueeze(-1) * dL2_dx.unsqueeze(-2)  # [..., 3, 3]

    da_dx = (
        (coeff * L2).unsqueeze(-1) * eye
        - (5.0 * coeff * L2 / r2).unsqueeze(-1) * xxT
        + coeff.unsqueeze(-1) * xdL2T
    )
    h2 = (h * h).unsqueeze(-1).unsqueeze(-1)  # [..., 1, 1]
    tidal_J = eye + 0.5 * h2 * da_dx
    return acc, tidal_J

"""CPU Reference Schwarzschild Null-Geodesic Solver (Phase 1).

Physical conventions (matching the Singularity WebGPU engine):
- Geometric units: G = c = 1.
- Schwarzschild radius: r_s = 2 * M.
- State vector: position x in R^3, velocity v = dx/dlambda in R^3.
- Governing equation (exact 3D Cartesian form of the Schwarzschild null-geodesic
  orbital equation d^2 u / dphi^2 + u = (3/2) r_s u^2):
      d^2 x / dlambda^2 = -(3/2) * r_s * (|x x v|^2 / r^5) * x
- Termination conditions:
  - Captured: r < r_s (event horizon)
  - Escaped:  r > r_escape (asymptotically flat space, default 50.0)
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.integrate import solve_ivp


@dataclass(frozen=True)
class TraceSummary:
    outcome: np.ndarray  # int8: 1 = captured, 2 = escaped, 0 = max_steps
    steps: np.ndarray
    final_pos: np.ndarray
    final_vel: np.ndarray
    min_radius: np.ndarray


def geodesic_acceleration(pos: np.ndarray, vel: np.ndarray, rs: float) -> np.ndarray:
    """Compute Schwarzschild null-geodesic acceleration for [..., 3] arrays."""
    r2 = np.sum(pos * pos, axis=-1, keepdims=True)
    r = np.sqrt(np.maximum(r2, 1e-12))
    L = np.cross(pos, vel)
    L2 = np.sum(L * L, axis=-1, keepdims=True)
    factor = -1.5 * rs * L2 / (r ** 5)
    # Guard origin singularity
    safe = r > 1e-6
    return np.where(safe, factor * pos, 0.0)


def rk4_step(
    pos: np.ndarray, vel: np.ndarray, h: np.ndarray | float, rs: float
) -> tuple[np.ndarray, np.ndarray]:
    """Single vectorized 4th-order Runge-Kutta step."""
    k1x = vel
    k1v = geodesic_acceleration(pos, vel, rs)

    p2 = pos + 0.5 * h * k1x
    v2 = vel + 0.5 * h * k1v
    k2x = v2
    k2v = geodesic_acceleration(p2, v2, rs)

    p3 = pos + 0.5 * h * k2x
    v3 = vel + 0.5 * h * k2v
    k3x = v3
    k3v = geodesic_acceleration(p3, v3, rs)

    p4 = pos + h * k3x
    v4 = vel + h * k3v
    k4x = v4
    k4v = geodesic_acceleration(p4, v4, rs)

    next_pos = pos + (h / 6.0) * (k1x + 2.0 * k2x + 2.0 * k3x + k4x)
    next_vel = vel + (h / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)
    return next_pos, next_vel


def trace_rays_rk4(
    init_pos: np.ndarray,
    init_vel: np.ndarray,
    mass: float = 0.5,
    max_steps: int = 2000,
    base_step: float = 0.05,
    r_escape: float = 50.0,
) -> TraceSummary:
    """Trace a batch of [N, 3] rays using adaptive-step RK4."""
    rs = 2.0 * mass
    pos = np.array(init_pos, dtype=np.float64, copy=True)
    vel = np.array(init_vel, dtype=np.float64, copy=True)
    if pos.ndim == 1:
        pos = pos[None, :]
        vel = vel[None, :]

    n = pos.shape[0]
    outcome = np.zeros(n, dtype=np.int8)
    steps = np.full(n, max_steps, dtype=np.int32)
    min_radius = np.linalg.norm(pos, axis=-1)
    active = np.ones(n, dtype=bool)
    step_scale = base_step / 0.05

    for i in range(max_steps):
        r = np.linalg.norm(pos, axis=-1)
        min_radius = np.minimum(min_radius, r)

        captured_now = active & (r < rs)
        escaped_now = active & (r > r_escape)
        if np.any(captured_now):
            outcome[captured_now] = 1
            steps[captured_now] = i
            active[captured_now] = False
        if np.any(escaped_now):
            outcome[escaped_now] = 2
            steps[escaped_now] = i
            active[escaped_now] = False

        if not np.any(active):
            break

        h = np.clip(0.02 * r[active] * step_scale, 0.01, 0.5)[:, None]
        next_p, next_v = rk4_step(pos[active], vel[active], h, rs)
        pos[active] = next_p
        vel[active] = next_v

    return TraceSummary(
        outcome=outcome,
        steps=steps,
        final_pos=pos,
        final_vel=vel,
        min_radius=min_radius,
    )


def trace_ray_dop853(
    init_pos: np.ndarray,
    init_vel: np.ndarray,
    mass: float = 0.5,
    r_escape: float = 50.0,
    rtol: float = 1e-10,
    atol: float = 1e-12,
) -> tuple[int, np.ndarray, np.ndarray]:
    """High-accuracy SciPy DOP853 reference for a single ray."""
    rs = 2.0 * mass

    def rhs(_t: float, y: np.ndarray) -> np.ndarray:
        p = y[:3]
        v = y[3:]
        a = geodesic_acceleration(p[None, :], v[None, :], rs)[0]
        return np.concatenate([v, a])

    def ev_capture(_t: float, y: np.ndarray) -> float:
        return float(np.linalg.norm(y[:3]) - rs)

    ev_capture.terminal = True
    ev_capture.direction = -1

    def ev_escape(_t: float, y: np.ndarray) -> float:
        return float(np.linalg.norm(y[:3]) - r_escape)

    ev_escape.terminal = True
    ev_escape.direction = 1

    y0 = np.concatenate([init_pos, init_vel]).astype(np.float64)
    sol = solve_ivp(
        rhs,
        (0.0, 500.0),
        y0,
        method="DOP853",
        events=[ev_capture, ev_escape],
        rtol=rtol,
        atol=atol,
    )
    if sol.t_events[0].size > 0:
        outcome = 1
    elif sol.t_events[1].size > 0:
        outcome = 2
    else:
        outcome = 0
    yf = sol.y[:, -1]
    return outcome, yf[:3], yf[3:]


def find_critical_impact_parameter(
    mass: float = 0.5, x_start: float = 40.0, iterations: int = 40
) -> float:
    """Binary-search critical impact parameter b_c separating capture vs escape."""
    rs = 2.0 * mass
    lo = 1.5 * rs
    hi = 4.0 * rs
    for _ in range(iterations):
        mid = 0.5 * (lo + hi)
        pos = np.array([[x_start, mid, 0.0]], dtype=np.float64)
        vel = np.array([[-1.0, 0.0, 0.0]], dtype=np.float64)
        res = trace_rays_rk4(pos, vel, mass=mass, max_steps=3000, base_step=0.03)
        if res.outcome[0] == 1:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)

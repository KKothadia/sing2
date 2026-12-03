"""Phase 3 Baseline 2: Curved-Ray Neural Field (Fourier-MLP).

Evaluates density and RGB emission via a lightweight sinusoidal-encoded MLP
along curved Schwarzschild RK4 trajectories.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.physics.diff_raytracer import integrate_geodesics


class FourierMLP(nn.Module):
    """Compact Fourier-feature MLP for 3D density and RGB emission."""

    def __init__(self, num_freqs: int = 6, hidden_dim: int = 64):
        super().__init__()
        self.num_freqs = num_freqs
        in_dim = 3 + 6 * num_freqs
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.sigma_head = nn.Linear(hidden_dim, 1)
        self.rgb_head = nn.Linear(hidden_dim, 3)

        freqs = (2.0 ** torch.arange(num_freqs, dtype=torch.float32)) * math.pi * 0.15
        self.register_buffer("freqs", freqs)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        # x: [..., 3]
        scaled = x.unsqueeze(-1) * self.freqs  # [..., 3, F]
        sin_f = torch.sin(scaled).flatten(-2)
        cos_f = torch.cos(scaled).flatten(-2)
        return torch.cat([x * 0.15, sin_f, cos_f], dim=-1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.net(self.encode(x))
        sigma = F.softplus(self.sigma_head(h).squeeze(-1) - 1.5)
        rgb = torch.sigmoid(self.rgb_head(h))
        return sigma, rgb


def render_neural_field(
    field: FourierMLP,
    origins: torch.Tensor,
    dirs: torch.Tensor,
    mass: torch.Tensor | float = 0.5,
    num_steps: int = 64,
    step_coeff: float = 0.04,
    r_bound: float = 10.0,
) -> torch.Tensor:
    """Volumetric rendering of a FourierMLP along curved Schwarzschild rays."""
    traj = integrate_geodesics(
        origins,
        dirs,
        mass=mass,
        num_steps=num_steps,
        step_coeff=step_coeff,
        h_min=0.02,
        h_max=1.4,
        horizon_eps=0.02,
        r_escape=14.0,
    )
    pos = traj["pos"]       # [S+1, N, 3]
    alive = traj["alive"]   # [S+1, N]
    h = traj["h"]           # [S, N]
    mid_pos = 0.5 * (pos[:-1] + pos[1:])
    ds = torch.linalg.norm(pos[1:] - pos[:-1], dim=-1)
    mid_alive = 0.5 * (alive[:-1] + alive[1:])

    r_mid = torch.linalg.norm(mid_pos, dim=-1)
    in_bounds = (r_mid < r_bound) & (r_mid > 0.5) & (h > 0.0)

    sigma = torch.zeros_like(ds)
    rgb = torch.zeros((*ds.shape, 3), dtype=ds.dtype, device=ds.device)
    if torch.any(in_bounds):
        pts_active = mid_pos[in_bounds]
        s_act, c_act = field(pts_active)
        sigma[in_bounds] = s_act
        rgb[in_bounds] = c_act

    sigma = sigma * mid_alive
    alpha = 1.0 - torch.exp(-sigma * ds)
    ones = torch.ones((1, alpha.shape[1]), dtype=alpha.dtype, device=alpha.device)
    trans = torch.cumprod(torch.cat([ones, 1.0 - alpha[:-1] + 1e-8], dim=0), dim=0)
    weights = trans * alpha
    return (weights.unsqueeze(-1) * rgb).sum(dim=0)

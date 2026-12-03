"""Training & Fast Cached-Ray Optimization Loops (Phases 5 & 6)."""

from __future__ import annotations

import time
import torch
import torch.nn.functional as F

from src.baselines.neural_field import FourierMLP
from src.data.synthetic import generate_camera_rays
from src.models.gaussian_field import (
    GaussianScene,
    _analytic_segment_gaussian_integral,
    _curvature_aware_segment_eval,
    render_gaussians_curved,
    render_gaussians_straight,
)
from src.physics.diff_raytracer import (
    compute_local_ray_transfer,
    integrate_geodesics,
)


def _precompute_curved_rays(
    cams: list,
    mass: float,
    num_steps: int,
    step_coeff: float,
    h_max: float = 1.4,
    r_escape: float = 14.0,
) -> dict[str, torch.Tensor]:
    """Precompute curved ray trajectories for all training cameras when mass is fixed."""
    origins_list, dirs_list = [], []
    for cam in cams:
        o, d = generate_camera_rays(cam)
        origins_list.append(o)
        dirs_list.append(d)
    origins = torch.cat(origins_list, dim=0)
    dirs = torch.cat(dirs_list, dim=0)

    with torch.no_grad():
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
        )
        pos = traj["pos"]
        vel = traj["vel"]
        alive = traj["alive"]
        h = traj["h"]
        p0 = pos[:-1]
        p1 = pos[1:]
        mid_alive = 0.5 * (alive[:-1] + alive[1:])
        r_mid = torch.linalg.norm(0.5 * (p0 + p1), dim=-1)
        active = (r_mid < 10.5) & (mid_alive > 1e-3) & (h > 0.0)
        # Precompute osculating acc_mid, tidal_J, and jac_w once for fixed-mass runs
        acc_mid, tidal_J = compute_local_ray_transfer(
            0.5 * (p0 + p1), vel[:-1], h, 2.0 * mass
        )
        jac_w = torch.clamp(torch.abs(torch.linalg.det(tidal_J)), 0.25, 4.0).pow(-0.5)
    return {
        "p0": p0,
        "p1": p1,
        "vel0": vel[:-1],
        "h": h,
        "mid_alive": mid_alive,
        "active": active,
        "acc_mid": acc_mid,
        "tidal_J": tidal_J,
        "jac_w": jac_w,
    }


def _precompute_straight_rays(
    cams: list,
    num_steps: int = 32,
    t_max: float = 22.0,
) -> dict[str, torch.Tensor]:
    """Precompute active straight-ray segments for Baseline 1."""
    origins_all = torch.cat([generate_camera_rays(c)[0] for c in cams], dim=0)
    dirs_all = torch.cat([generate_camera_rays(c)[1] for c in cams], dim=0)
    with torch.no_grad():
        ts = torch.linspace(0.0, t_max, num_steps + 1, dtype=origins_all.dtype, device=origins_all.device)
        pts = origins_all.unsqueeze(0) + ts.view(-1, 1, 1) * dirs_all.unsqueeze(0)
        p0 = pts[:-1]
        p1 = pts[1:]
        r_mid = torch.linalg.norm(0.5 * (p0 + p1), dim=-1)
        active = r_mid < 10.5
        mid_alive = torch.ones_like(r_mid)
    return {
        "p0": p0,
        "p1": p1,
        "mid_alive": mid_alive,
        "active": active,
    }


def _render_cached_gaussians(
    scene: GaussianScene,
    cache: dict[str, torch.Tensor],
    ray_idx: torch.Tensor,
    use_curvature_correction: bool = True,
) -> torch.Tensor:
    """Fast single-pass BLAS-vectorized rendering of a ray batch."""
    p0 = cache["p0"][:, ray_idx]            # [S, B, 3]
    p1 = cache["p1"][:, ray_idx]            # [S, B, 3]
    mid_alive = cache["mid_alive"][:, ray_idx]  # [S, B]
    active = cache["active"][:, ray_idx]    # [S, B]

    S, B, _ = p0.shape
    R, inv_s = scene.precision_factors()
    opac, cols = scene.opacities, scene.colors

    tau = torch.zeros((S, B), dtype=p0.dtype, device=p0.device)
    rgb = torch.zeros((S, B, 3), dtype=p0.dtype, device=p0.device)

    if torch.any(active):
        p0_a = p0[active]  # [M, 3]
        p1_a = p1[active]  # [M, 3]
        if use_curvature_correction:
            import math
            h = cache["h"][:, ray_idx]
            acc_mid = cache["acc_mid"][:, ray_idx]
            tidal_J = cache["tidal_J"][:, ray_idx]
            jac_w_all = cache["jac_w"][:, ray_idx]

            d_a = p1_a - p0_a
            ds_a = torch.linalg.norm(d_a, dim=-1) + 1e-8
            h2_a = (h[active] ** 2).unsqueeze(-1)
            acc_a = acc_mid[active]
            J_a_T = tidal_J[active].transpose(-1, -2)  # [M, 3, 3]
            jac_w = jac_w_all[active]

            inv_2sqrt3 = 0.5 / math.sqrt(3.0)
            t1 = 0.5 - inv_2sqrt3
            t2 = 0.5 + inv_2sqrt3
            sag = 0.5 * t1 * (1.0 - t1)
            x1 = p0_a + t1 * d_a - sag * h2_a * acc_a
            x2 = p0_a + t2 * d_a - sag * h2_a * acc_a

            W = R * inv_s.unsqueeze(1)  # [K, 3, 3]
            t_act = torch.zeros_like(ds_a)
            c_num = torch.zeros((p0_a.shape[0], 3), dtype=p0.dtype, device=p0.device)
            for x_q in (x1, x2):
                diff = x_q.unsqueeze(1) - scene.means.unsqueeze(0)  # [M, K, 3]
                diff_w = torch.matmul(diff, J_a_T)  # [M, K, 3]
                loc = torch.bmm(diff_w.permute(1, 0, 2), W).permute(1, 0, 2)
                q = (loc * loc).sum(dim=-1)
                g = torch.exp(-0.5 * torch.clamp(q, max=24.0)) * opac.unsqueeze(0)
                g = g * (q < 14.0).to(g.dtype)
                tau_k = 0.5 * ds_a.unsqueeze(-1) * jac_w.unsqueeze(-1) * g
                t_act = t_act + tau_k.sum(dim=-1)
                c_num = c_num + (tau_k.unsqueeze(-1) * cols.unsqueeze(0)).sum(dim=1)
            c_act = c_num / (t_act.unsqueeze(-1) + 1e-6)
        else:
            t_act, c_act = _analytic_segment_gaussian_integral(
                p0_a, p1_a, scene.means, R, inv_s, opac, cols
            )
        tau[active] = t_act * mid_alive[active]
        rgb[active] = c_act

    alpha = 1.0 - torch.exp(-tau)
    ones = torch.ones((1, B), dtype=alpha.dtype, device=alpha.device)
    trans = torch.cumprod(torch.cat([ones, 1.0 - alpha[:-1] + 1e-8], dim=0), dim=0)
    return ((trans * alpha).unsqueeze(-1) * rgb).sum(dim=0)


def train_gaussian_model(
    dataset: dict,
    num_gaussians: int = 192,
    iters: int = 220,
    batch_rays: int = 1024,
    lr: float = 0.03,
    mode: str = "curved_aware",  # "straight", "curved_no_corr", "curved_aware"
    num_steps: int = 80,
    step_coeff: float = 0.045,
    seed: int = 42,
    precomputed_cache: dict | None = None,
) -> tuple[GaussianScene, float]:
    """Train a 3D Gaussian model and return (trained_scene, elapsed_seconds)."""
    torch.manual_seed(seed)
    mass = dataset["mass"]
    train_cams = dataset["train_cams"]
    gt_flat = dataset["train_imgs"].reshape(-1, 3)
    n_total_rays = gt_flat.shape[0]

    scene = GaussianScene(
        num_gaussians=num_gaussians,
        init_radius=4.5,
        init_scale=0.45,
        init_mass=mass,
        learn_mass=False,
    )
    opt = torch.optim.Adam(scene.parameters(), lr=lr)

    t0 = time.perf_counter()
    if mode == "straight":
        cache = (
            precomputed_cache
            if precomputed_cache is not None
            else _precompute_straight_rays(train_cams, num_steps=32)
        )
        use_corr = False
    else:
        cache = (
            precomputed_cache
            if precomputed_cache is not None
            else _precompute_curved_rays(train_cams, mass, num_steps, step_coeff)
        )
        use_corr = mode == "curved_aware"

    for _ in range(iters):
        idx = torch.randint(0, n_total_rays, (batch_rays,))
        target = gt_flat[idx]
        pred = _render_cached_gaussians(
            scene, cache, idx, use_curvature_correction=use_corr
        )

        loss = F.mse_loss(pred, target) + 0.15 * F.l1_loss(pred, target)
        # Mild opacity sparsity regularizer
        loss = loss + 1e-4 * scene.opacities.mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

    elapsed = time.perf_counter() - t0
    return scene, elapsed


def train_neural_field_baseline(
    dataset: dict,
    iters: int = 450,
    batch_rays: int = 512,
    lr: float = 4e-3,
    num_freqs: int = 8,
    hidden_dim: int = 96,
    num_steps: int = 72,
    step_coeff: float = 0.065,
    seed: int = 42,
    precomputed_cache: dict | None = None,
) -> tuple[FourierMLP, float]:
    """Train the Curved-Ray Neural Field baseline using cached geodesic points."""
    torch.manual_seed(seed)
    mass = dataset["mass"]
    train_cams = dataset["train_cams"]
    gt_flat = dataset["train_imgs"].reshape(-1, 3)
    n_total_rays = gt_flat.shape[0]

    field = FourierMLP(num_freqs=num_freqs, hidden_dim=hidden_dim)
    opt = torch.optim.Adam(field.parameters(), lr=lr)

    t0 = time.perf_counter()
    cache = (
        precomputed_cache
        if precomputed_cache is not None
        else _precompute_curved_rays(train_cams, mass, num_steps, step_coeff)
    )
    mid_pos = 0.5 * (cache["p0"] + cache["p1"])  # [S, N, 3]
    ds = torch.linalg.norm(cache["p1"] - cache["p0"], dim=-1)  # [S, N]
    mid_alive = cache["mid_alive"]
    active = cache["active"]

    for _ in range(iters):
        idx = torch.randint(0, n_total_rays, (batch_rays,))
        target = gt_flat[idx]

        pts_b = mid_pos[:, idx]
        ds_b = ds[:, idx]
        alive_b = mid_alive[:, idx]
        act_b = active[:, idx]

        sigma = torch.zeros_like(ds_b)
        rgb = torch.zeros((*ds_b.shape, 3), dtype=ds_b.dtype, device=ds_b.device)
        if torch.any(act_b):
            s_a, c_a = field(pts_b[act_b])
            sigma[act_b] = s_a
            rgb[act_b] = c_a
        sigma = sigma * alive_b

        alpha = 1.0 - torch.exp(-sigma * ds_b)
        ones = torch.ones((1, alpha.shape[1]), dtype=alpha.dtype, device=alpha.device)
        trans = torch.cumprod(torch.cat([ones, 1.0 - alpha[:-1] + 1e-8], dim=0), dim=0)
        pred = ((trans * alpha).unsqueeze(-1) * rgb).sum(dim=0)

        loss = F.mse_loss(pred, target) + 0.15 * F.l1_loss(pred, target)
        opt.zero_grad()
        loss.backward()
        opt.step()

    elapsed = time.perf_counter() - t0
    return field, elapsed


def recover_mass_jointly(
    dataset: dict,
    scene_pretrained: GaussianScene,
    init_mass: float = 0.35,
    iters: int = 60,
    batch_rays: int = 384,
    num_steps: int = 44,
    step_coeff: float = 0.055,
) -> tuple[float, float]:
    """Phase 5: Jointly refine black-hole mass M from a perturbed initial guess."""
    import math
    # Copy scene parameters and enable learnable mass
    scene = GaussianScene(
        num_gaussians=scene_pretrained.means.shape[0],
        init_mass=init_mass,
        learn_mass=True,
    )
    with torch.no_grad():
        scene.means.copy_(scene_pretrained.means)
        scene.log_scales.copy_(scene_pretrained.log_scales)
        scene.quats.copy_(scene_pretrained.quats)
        scene.raw_opacity.copy_(scene_pretrained.raw_opacity)
        scene.raw_color.copy_(scene_pretrained.raw_color)
        scene.log_mass.fill_(math.log(init_mass))

    train_cams = dataset["train_cams"]
    gt_flat = dataset["train_imgs"].reshape(-1, 3)
    origins_all = torch.cat([generate_camera_rays(c)[0] for c in train_cams], dim=0)
    dirs_all = torch.cat([generate_camera_rays(c)[1] for c in train_cams], dim=0)
    n_total = gt_flat.shape[0]

    opt = torch.optim.Adam(
        [
            {"params": [scene.log_mass], "lr": 0.04},
            {"params": [scene.means, scene.log_scales, scene.quats, scene.raw_opacity, scene.raw_color], "lr": 0.01},
        ]
    )

    t0 = time.perf_counter()
    for _ in range(iters):
        idx = torch.randint(0, n_total, (batch_rays,))
        pred = render_gaussians_curved(
            scene,
            origins_all[idx],
            dirs_all[idx],
            num_steps=num_steps,
            step_coeff=step_coeff,
            use_curvature_correction=True,
            use_checkpoint=False,
        )
        loss = F.mse_loss(pred, gt_flat[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()

    elapsed = time.perf_counter() - t0
    return float(scene.mass.item()), elapsed

"""Stage E: Unified Curved-Ray 3D Gaussian Splatting Variants (A–F).

Implements:
  A: 'central_ray'         - Central-ray curved Gaussian (1 geodesic/pixel, analytic erf)
  B: 'explicit_subray_3x3' - Explicit 3x3 curved subrays (9 geodesics/pixel, erf + quadrature)
  C: 'explicit_subray_5x5' - Explicit 5x5 curved subrays (25 geodesics/pixel, erf + quadrature)
  D: 'isotropic_ewa'       - Trace-matched isotropic EWA (1 geodesic + variational/pixel)
  E: 'sachs_ewa'           - Accumulated 2x2 Sachs-Jacobi anisotropic EWA (1 geodesic + var)
  F: 'stage_c_local'       - Historical Stage C local 3x3 tidal_J + |det J|^(-1/2) ablation
"""

from __future__ import annotations

import math
import time
import tracemalloc
import torch
import torch.nn.functional as F

from src.audit.isolated_variants import (
    _eval_points_blended,
    _inv_det_3x3_sym,
    precompute_audit_cache,
)
from src.data.synthetic import Camera
from src.metrics import compute_3d_metrics, compute_psnr, compute_ssim
from src.models.gaussian_field import (
    GaussianScene,
    _analytic_segment_gaussian_integral,
)
from src.physics.diff_raytracer import integrate_geodesics


ALL_VARIANTS = (
    "central_ray",
    "explicit_subray_3x3",
    "explicit_subray_5x5",
    "isotropic_ewa",
    "sachs_ewa",
    "stage_c_local",
)


def generate_subpixel_rays(
    cam: Camera, grid_n: int = 1
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate cell-centered subpixel rays for a pinhole camera.

    For `grid_n = 1`, returns the exact pixel-center rays matching `generate_camera_rays`.
    For `grid_n > 1`, divides each pixel cell of width (2*half_w/W, 2*half_h/H) into
    a uniform `grid_n x grid_n` midpoint quadrature grid.

    Returns:
      - origins: [H*W, grid_n^2, 3]
      - dirs:    [H*W, grid_n^2, 3] (unit vectors)
      - weights: [grid_n^2] uniform quadrature weights summing to 1.0
    """
    h, w = cam.height, cam.width
    aspect = w / float(h)
    half_h = math.tan(0.5 * cam.fov_rad)
    half_w = half_h * aspect

    ys = torch.linspace(1.0, -1.0, h, dtype=cam.pos.dtype, device=cam.pos.device)
    xs = torch.linspace(-1.0, 1.0, w, dtype=cam.pos.dtype, device=cam.pos.device)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")  # [H, W]

    if grid_n == 1:
        ox = torch.zeros(1, dtype=cam.pos.dtype, device=cam.pos.device)
        oy = torch.zeros(1, dtype=cam.pos.dtype, device=cam.pos.device)
    else:
        pix_w = 2.0 / max(w - 1, 1)
        pix_h = 2.0 / max(h - 1, 1)
        sub = (torch.arange(grid_n, dtype=cam.pos.dtype, device=cam.pos.device) + 0.5) / grid_n - 0.5
        sy, sx = torch.meshgrid(-sub * pix_h, sub * pix_w, indexing="ij")
        ox = sx.reshape(-1)
        oy = sy.reshape(-1)

    # Broadcast [H*W, 1] + [1, S^2]
    px = (gx.reshape(-1, 1) + ox.unsqueeze(0)) * half_w
    py = (gy.reshape(-1, 1) + oy.unsqueeze(0)) * half_h

    dirs = (
        cam.forward.view(1, 1, 3)
        + px.unsqueeze(-1) * cam.right.view(1, 1, 3)
        + py.unsqueeze(-1) * cam.up.view(1, 1, 3)
    )
    dirs = dirs / torch.linalg.norm(dirs, dim=-1, keepdim=True)
    origins = cam.pos.view(1, 1, 3).expand(dirs.shape).clone()
    weights = torch.full((grid_n * grid_n,), 1.0 / (grid_n * grid_n), dtype=cam.pos.dtype, device=cam.pos.device)
    return origins, dirs, weights


def precompute_subray_cache(
    cams: list[Camera],
    mass: float,
    grid_n: int,
    num_steps: int,
    step_coeff: float,
    h_max: float = 1.6,
    r_escape: float = 14.0,
) -> dict[str, torch.Tensor]:
    """Precompute curved RK4 trajectories for `grid_n x grid_n` subrays per pixel."""
    origins_l, dirs_l = [], []
    weights = None
    for cam in cams:
        o, d, w = generate_subpixel_rays(cam, grid_n=grid_n)
        origins_l.append(o.reshape(-1, 3))
        dirs_l.append(d.reshape(-1, 3))
        weights = w

    origins = torch.cat(origins_l, dim=0)
    dirs = torch.cat(dirs_l, dim=0)
    n_pix = origins.shape[0] // (grid_n * grid_n)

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
        alive = traj["alive"]
        h = traj["h"]
        p0 = pos[:-1]
        p1 = pos[1:]
        mid_alive = 0.5 * (alive[:-1] + alive[1:])
        r_mid = torch.linalg.norm(0.5 * (p0 + p1), dim=-1)
        active = (r_mid < 10.5) & (mid_alive > 1e-3) & (h > 0.0)

    s_len = p0.shape[0]
    g2 = grid_n * grid_n
    return {
        "p0": p0.reshape(s_len, n_pix, g2, 3),
        "p1": p1.reshape(s_len, n_pix, g2, 3),
        "mid_alive": mid_alive.reshape(s_len, n_pix, g2),
        "active": active.reshape(s_len, n_pix, g2),
        "weights": weights,
        "grid_n": grid_n,
    }


def _eval_ewa_2d_beam(
    x1: torch.Tensor,
    x2: torch.Tensor,
    ds_a: torch.Tensor,
    D_a: torch.Tensor,
    E_a: torch.Tensor,
    sigma_pix_rad: float,
    means: torch.Tensor,
    R: torch.Tensor,
    scales: torch.Tensor,
    opac: torch.Tensor,
    cols: torch.Tensor,
    isotropic: bool = False,
    max_beam_radius: float = 25.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate 2-pt GL along osculating arc with either:
      - isotropic=False: Anisotropic Sachs-Jacobi EWA:
            Sigma_beam_2d = sigma_pix^2 * D_safe @ D_safe^T
      - isotropic=True:  Trace-matched Isotropic EWA:
            Sigma_beam_2d = 0.5 * tr(sigma_pix^2 * D_safe @ D_safe^T) * I_2
    """
    M = ds_a.shape[0]
    Sigma_k = torch.einsum("kij,kj,klj->kil", R, scales * scales, R)  # [K, 3, 3]
    det_k = (scales[:, 0] * scales[:, 1] * scales[:, 2]) ** 2         # [K]

    d_norm = torch.linalg.norm(D_a, dim=(-2, -1), keepdim=True) + 1e-8
    max_d = max_beam_radius / max(sigma_pix_rad, 1e-4)
    D_safe = D_a * torch.clamp(max_d / d_norm, max=1.0)

    Sigma_beam_2d = (sigma_pix_rad ** 2) * torch.matmul(D_safe, D_safe.transpose(-1, -2))
    if isotropic:
        # Trace-matched isotropic 2D variance: 0.5 * tr(Sigma_beam_2d) * I_2
        half_tr = 0.5 * (Sigma_beam_2d[..., 0, 0] + Sigma_beam_2d[..., 1, 1])
        eye2 = torch.eye(2, dtype=D_a.dtype, device=D_a.device)
        Sigma_beam_2d = half_tr.unsqueeze(-1).unsqueeze(-1) * eye2

    Sigma_beam_3d = torch.matmul(
        torch.matmul(E_a, Sigma_beam_2d), E_a.transpose(-1, -2)
    )

    t_act = torch.zeros_like(ds_a)
    c_num = torch.zeros((M, 3), dtype=ds_a.dtype, device=ds_a.device)
    chunk = 1024
    for s0 in range(0, M, chunk):
        s1 = min(M, s0 + chunk)
        Sig_eff = Sigma_k.unsqueeze(0) + Sigma_beam_3d[s0:s1].unsqueeze(1)
        det_eff, inv_Sig = _inv_det_3x3_sym(Sig_eff)
        norm_f = torch.sqrt(torch.clamp(det_k.unsqueeze(0) / torch.clamp(det_eff, min=1e-12), max=1.0))

        for x_q in (x1[s0:s1], x2[s0:s1]):
            diff = x_q.unsqueeze(1) - means.unsqueeze(0)
            q = (diff * torch.matmul(inv_Sig, diff.unsqueeze(-1)).squeeze(-1)).sum(dim=-1)
            g = norm_f * torch.exp(-0.5 * torch.clamp(q, max=24.0)) * opac.unsqueeze(0)
            g = g * (q < 14.0).to(g.dtype)
            tau_k = 0.5 * ds_a[s0:s1].unsqueeze(-1) * g
            t_act[s0:s1] = t_act[s0:s1] + tau_k.sum(dim=-1)
            c_num[s0:s1] = c_num[s0:s1] + (tau_k.unsqueeze(-1) * cols.unsqueeze(0)).sum(dim=1)

    c_act = c_num / (t_act.unsqueeze(-1) + 1e-6)
    return t_act, c_act


def render_variant(
    scene: GaussianScene,
    cache: dict[str, torch.Tensor],
    pix_idx: torch.Tensor,
    variant: str,
    sigma_pix_rad: float = 0.02,
    max_beam_radius: float = 25.0,
) -> torch.Tensor:
    """Render pixel batch `pix_idx` under any of Variants A–F."""
    R, inv_s = scene.precision_factors()
    W = R * inv_s.unsqueeze(1)
    opac, cols = scene.opacities, scene.colors

    if variant in ("explicit_subray_3x3", "explicit_subray_5x5"):
        p0 = cache["p0"][:, pix_idx]          # [S, B, G2, 3]
        p1 = cache["p1"][:, pix_idx]          # [S, B, G2, 3]
        mid_alive = cache["mid_alive"][:, pix_idx]
        active = cache["active"][:, pix_idx]
        w_sub = cache["weights"]              # [G2]

        S, B, G2, _ = p0.shape
        tau = torch.zeros((S, B * G2), dtype=p0.dtype, device=p0.device)
        rgb = torch.zeros((S, B * G2, 3), dtype=p0.dtype, device=p0.device)
        act_flat = active.reshape(S, B * G2)
        if torch.any(act_flat):
            p0_a = p0.reshape(S, B * G2, 3)[act_flat]
            p1_a = p1.reshape(S, B * G2, 3)[act_flat]
            t_act, c_act = _analytic_segment_gaussian_integral(
                p0_a, p1_a, scene.means, R, inv_s, opac, cols
            )
            tau[act_flat] = t_act * mid_alive.reshape(S, B * G2)[act_flat]
            rgb[act_flat] = c_act

        alpha = 1.0 - torch.exp(-tau)
        ones = torch.ones((1, B * G2), dtype=alpha.dtype, device=alpha.device)
        trans = torch.cumprod(torch.cat([ones, 1.0 - alpha[:-1] + 1e-8], dim=0), dim=0)
        sub_imgs = ((trans * alpha).unsqueeze(-1) * rgb).sum(dim=0).reshape(B, G2, 3)
        return (sub_imgs * w_sub.view(1, G2, 1)).sum(dim=1)

    # Single-ray-per-pixel variants (central_ray, isotropic_ewa, sachs_ewa, stage_c_local)
    p0 = cache["p0"][:, pix_idx]
    p1 = cache["p1"][:, pix_idx]
    mid_alive = cache["mid_alive"][:, pix_idx]
    active = cache["active"][:, pix_idx]
    S, B, _ = p0.shape

    tau = torch.zeros((S, B), dtype=p0.dtype, device=p0.device)
    rgb = torch.zeros((S, B, 3), dtype=p0.dtype, device=p0.device)

    if torch.any(active):
        p0_a = p0[active]
        p1_a = p1[active]
        if variant == "central_ray":
            t_act, c_act = _analytic_segment_gaussian_integral(
                p0_a, p1_a, scene.means, R, inv_s, opac, cols
            )
        else:
            d_a = p1_a - p0_a
            ds_a = torch.linalg.norm(d_a, dim=-1) + 1e-8
            h_a = cache["h"][:, pix_idx][active]
            h2_a = (h_a * h_a).unsqueeze(-1)
            acc_a = cache["acc_mid"][:, pix_idx][active]
            off = 0.5 / math.sqrt(3.0)
            t1, t2 = 0.5 - off, 0.5 + off
            sag = 0.5 * t1 * (1.0 - t1)
            x1 = p0_a + t1 * d_a - sag * h2_a * acc_a
            x2 = p0_a + t2 * d_a - sag * h2_a * acc_a

            if variant == "stage_c_local":
                J_a_T = cache["tidal_J"][:, pix_idx][active].transpose(-1, -2)
                jac_w = cache["jac_w"][:, pix_idx][active]
                t_act, c_act = _eval_points_blended(
                    [x1, x2], [0.5, 0.5], ds_a, scene.means, W, opac, cols,
                    J_a_T=J_a_T, jac_w=jac_w,
                )
            elif variant in ("isotropic_ewa", "sachs_ewa"):
                D_a = cache["D_mid"][:, pix_idx][active]
                E_a = cache["E_mid"][:, pix_idx][active]
                t_act, c_act = _eval_ewa_2d_beam(
                    x1, x2, ds_a, D_a, E_a, sigma_pix_rad,
                    scene.means, R, scene.scales, opac, cols,
                    isotropic=(variant == "isotropic_ewa"),
                    max_beam_radius=max_beam_radius,
                )
            else:
                raise ValueError(f"Unknown variant: {variant}")

        tau[active] = t_act * mid_alive[active]
        rgb[active] = c_act

    alpha = 1.0 - torch.exp(-tau)
    ones = torch.ones((1, B), dtype=alpha.dtype, device=alpha.device)
    trans = torch.cumprod(torch.cat([ones, 1.0 - alpha[:-1] + 1e-8], dim=0), dim=0)
    return ((trans * alpha).unsqueeze(-1) * rgb).sum(dim=0)


def train_and_eval_variant(
    dataset: dict,
    train_cache: dict,
    test_cache: dict,
    variant: str,
    seed: int,
    num_gaussians: int = 96,
    iters: int = 180,
    batch_pixels: int = 192,
    lr: float = 0.035,
    sigma_pix_rad: float = 0.02,
    max_beam_radius: float = 25.0,
) -> dict:
    """Train and evaluate one Stage E variant with runtime & peak memory profiling."""
    torch.manual_seed(seed)
    gt_flat = dataset["train_imgs"].reshape(-1, 3)
    n_total = gt_flat.shape[0]

    scene = GaussianScene(
        num_gaussians=num_gaussians,
        init_radius=4.5,
        init_scale=0.45,
        init_mass=dataset["mass"],
        learn_mass=False,
    )
    opt = torch.optim.Adam(scene.parameters(), lr=lr)

    use_trace = seed == 0
    if use_trace:
        tracemalloc.start()
    t0 = time.perf_counter()
    for _ in range(iters):
        idx = torch.randint(0, n_total, (batch_pixels,))
        pred = render_variant(
            scene, train_cache, idx, variant, sigma_pix_rad, max_beam_radius
        )
        loss = F.mse_loss(pred, gt_flat[idx]) + 0.15 * F.l1_loss(pred, gt_flat[idx])
        loss = loss + 1e-4 * scene.opacities.mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    train_sec = time.perf_counter() - t0
    if use_trace:
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
    else:
        peak_bytes = 0

    with torch.no_grad():
        test_imgs = dataset["test_imgs"]
        n_test_pix = test_imgs.reshape(-1, 3).shape[0]
        eval_chunk = 256 if "subray" in variant else 1024
        preds = []
        t_eval0 = time.perf_counter()
        for s0 in range(0, n_test_pix, eval_chunk):
            s1 = min(n_test_pix, s0 + eval_chunk)
            idx_e = torch.arange(s0, s1)
            preds.append(
                render_variant(
                    scene, test_cache, idx_e, variant, sigma_pix_rad, max_beam_radius
                )
            )
        render_ms_per_view = 1000.0 * (time.perf_counter() - t_eval0) / max(len(dataset["test_cams"]), 1)
        pred_stack = torch.clamp(torch.cat(preds, dim=0).reshape(test_imgs.shape), 0.0, 1.0)
        psnr = compute_psnr(pred_stack, test_imgs)
        ssim = compute_ssim(pred_stack, test_imgs)
        pred_sigma, _ = scene.eval_field(dataset["grid_pts"])
        m3d = compute_3d_metrics(pred_sigma, dataset["gt_sigma"])

    geodesics_per_pixel = 9 if variant == "explicit_subray_3x3" else (25 if variant == "explicit_subray_5x5" else 1)
    return {
        "psnr": round(psnr, 4),
        "ssim": round(ssim, 5),
        "density_mse_3d": round(m3d["density_mse_3d"], 6),
        "iou_3d": round(m3d["iou_3d"], 4),
        "train_sec": round(train_sec, 2),
        "render_ms_per_view": round(render_ms_per_view, 1),
        "peak_mem_mb": round(peak_bytes / (1024.0 * 1024.0), 2),
        "geodesics_per_pixel": geodesics_per_pixel,
        "seed": seed,
    }

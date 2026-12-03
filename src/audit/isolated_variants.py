"""Stage D Task 3: Isolated Contribution Variants for Curved-Ray 3DGS.

Isolates each mathematical piece cleanly on identical precomputed ray caches:
  - 'uncorrected_erf':       Straight chord + exact erf segment integral
  - 'uncorrected_gl2':       Straight chord + 2-pt Gauss-Legendre quadrature
  - 'osculating_gl2':        Osculating curved arc + 2-pt GL (no Jacobian, no det)
  - 'osculating_gl3':        Osculating curved arc + 3-pt GL (no Jacobian, no det)
  - 'stage_c_no_det':        Osculating 2-pt GL + local tidal_J (no det weight)
  - 'stage_c_full':          Osculating 2-pt GL + local tidal_J + |det J_local|^(-1/2)
  - 'sachs_ewa_jacobi':      Osculating 2-pt GL + accumulated 2x2 Sachs Jacobi EWA beam
"""

from __future__ import annotations

import math
import time
import torch
import torch.nn.functional as F

from src.audit.variational import integrate_variational_rk4
from src.data.synthetic import generate_camera_rays
from src.models.gaussian_field import (
    GaussianScene,
    _analytic_segment_gaussian_integral,
)
from src.physics.diff_raytracer import compute_local_ray_transfer, integrate_geodesics


def precompute_audit_cache(
    cams: list,
    mass: float,
    num_steps: int,
    step_coeff: float,
    h_max: float = 1.6,
    r_escape: float = 14.0,
) -> dict[str, torch.Tensor]:
    """Precompute both standard RK4 quantities and full accumulated Sachs Jacobi maps."""
    origins = torch.cat([generate_camera_rays(c)[0] for c in cams], dim=0)
    dirs = torch.cat([generate_camera_rays(c)[1] for c in cams], dim=0)

    with torch.no_grad():
        traj = integrate_variational_rk4(
            origins,
            dirs,
            mass=mass,
            num_steps=num_steps,
            step_coeff=step_coeff,
            h_min=0.02,
            h_max=h_max,
            r_escape=r_escape,
        )
        pos = traj["pos"]
        vel = traj["vel"]
        h = traj["h"]
        D = traj["D"]
        E = traj["E"]

        rs = 2.0 * mass
        # Smooth horizon absorption along trajectory
        step_alive = torch.sigmoid((torch.linalg.norm(pos, dim=-1) - rs) / 0.02)
        alive = torch.cumprod(step_alive, dim=0)

        p0 = pos[:-1]
        p1 = pos[1:]
        mid_alive = 0.5 * (alive[:-1] + alive[1:])
        r_mid = torch.linalg.norm(0.5 * (p0 + p1), dim=-1)
        active = (r_mid < 10.5) & (mid_alive > 1e-3) & (h > 0.0)

        acc_mid, tidal_J = compute_local_ray_transfer(0.5 * (p0 + p1), vel[:-1], h, rs)
        jac_w = torch.clamp(torch.abs(torch.linalg.det(tidal_J)), 0.25, 4.0).pow(-0.5)

        D_mid = 0.5 * (D[:-1] + D[1:])
        E_mid = 0.5 * (E[:-1] + E[1:])

    return {
        "p0": p0,
        "p1": p1,
        "h": h,
        "mid_alive": mid_alive,
        "active": active,
        "acc_mid": acc_mid,
        "tidal_J": tidal_J,
        "jac_w": jac_w,
        "D_mid": D_mid,
        "E_mid": E_mid,
    }


def _eval_points_blended(
    pts_list: list[torch.Tensor],
    weights: list[float],
    ds_a: torch.Tensor,
    means: torch.Tensor,
    W: torch.Tensor,
    opac: torch.Tensor,
    cols: torch.Tensor,
    J_a_T: torch.Tensor | None = None,
    jac_w: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate 3D Gaussians at weighted quadrature nodes along active segments."""
    t_act = torch.zeros_like(ds_a)
    c_num = torch.zeros((ds_a.shape[0], 3), dtype=ds_a.dtype, device=ds_a.device)
    jw = ds_a.unsqueeze(-1) if jac_w is None else (ds_a * jac_w).unsqueeze(-1)

    for x_q, w_q in zip(pts_list, weights):
        diff = x_q.unsqueeze(1) - means.unsqueeze(0)  # [M, K, 3]
        if J_a_T is not None:
            diff = torch.matmul(diff, J_a_T)
        loc = torch.bmm(diff.permute(1, 0, 2), W).permute(1, 0, 2)
        q = (loc * loc).sum(dim=-1)
        g = torch.exp(-0.5 * torch.clamp(q, max=24.0)) * opac.unsqueeze(0)
        g = g * (q < 14.0).to(g.dtype)
        tau_k = w_q * jw * g
        t_act = t_act + tau_k.sum(dim=-1)
        c_num = c_num + (tau_k.unsqueeze(-1) * cols.unsqueeze(0)).sum(dim=1)
    c_act = c_num / (t_act.unsqueeze(-1) + 1e-6)
    return t_act, c_act


def _inv_det_3x3_sym(A: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Closed-form exact determinant and inverse for [..., 3, 3] symmetric SPD matrices."""
    a00, a01, a02 = A[..., 0, 0], A[..., 0, 1], A[..., 0, 2]
    a11, a12, a22 = A[..., 1, 1], A[..., 1, 2], A[..., 2, 2]

    c00 = a11 * a22 - a12 * a12
    c01 = a02 * a12 - a01 * a22
    c02 = a01 * a12 - a02 * a11
    c11 = a00 * a22 - a02 * a02
    c12 = a01 * a02 - a00 * a12
    c22 = a00 * a11 - a01 * a01

    det = a00 * c00 + a01 * c01 + a02 * c02
    inv_det = 1.0 / torch.clamp(det, min=1e-12)

    row0 = torch.stack([c00, c01, c02], dim=-1)
    row1 = torch.stack([c01, c11, c12], dim=-1)
    row2 = torch.stack([c02, c12, c22], dim=-1)
    inv_A = torch.stack([row0, row1, row2], dim=-2) * inv_det.unsqueeze(-1).unsqueeze(-1)
    return det, inv_A


def _eval_sachs_ewa_gl2(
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
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate 2-point Gauss-Legendre along osculating arc with physically consistent
    accumulated 2x2 Sachs Jacobi EWA beam convolution:
        Sigma_eff = Sigma_k + E * (D * Sigma_pix * D^T) * E^T
    Uses closed-form 3x3 cofactor inverse & determinant (no Cholesky overhead).
    """
    M = ds_a.shape[0]
    Sigma_k = torch.einsum("kij,kj,klj->kil", R, scales * scales, R)  # [K, 3, 3]
    det_k = (scales[:, 0] * scales[:, 1] * scales[:, 2]) ** 2         # [K]

    # Guard against near-critical photon-sphere exponential growth overflowing float32 det()
    d_norm = torch.linalg.norm(D_a, dim=(-2, -1), keepdim=True) + 1e-8
    max_d = 1.5 / max(sigma_pix_rad, 1e-4)
    D_safe = D_a * torch.clamp(max_d / d_norm, max=1.0)

    Sigma_beam_2d = (sigma_pix_rad ** 2) * torch.matmul(D_safe, D_safe.transpose(-1, -2))  # [M, 2, 2]
    Sigma_beam_3d = torch.matmul(
        torch.matmul(E_a, Sigma_beam_2d), E_a.transpose(-1, -2)
    )  # [M, 3, 3]

    t_act = torch.zeros_like(ds_a)
    c_num = torch.zeros((M, 3), dtype=ds_a.dtype, device=ds_a.device)
    chunk = 1024
    for s0 in range(0, M, chunk):
        s1 = min(M, s0 + chunk)
        Sig_eff = Sigma_k.unsqueeze(0) + Sigma_beam_3d[s0:s1].unsqueeze(1)  # [m, K, 3, 3]
        det_eff, inv_Sig = _inv_det_3x3_sym(Sig_eff)
        norm_f = torch.sqrt(torch.clamp(det_k.unsqueeze(0) / torch.clamp(det_eff, min=1e-12), max=1.0))

        for x_q in (x1[s0:s1], x2[s0:s1]):
            diff = x_q.unsqueeze(1) - means.unsqueeze(0)  # [m, K, 3]
            q = (diff * torch.matmul(inv_Sig, diff.unsqueeze(-1)).squeeze(-1)).sum(dim=-1)
            g = norm_f * torch.exp(-0.5 * torch.clamp(q, max=24.0)) * opac.unsqueeze(0)
            g = g * (q < 14.0).to(g.dtype)
            tau_k = 0.5 * ds_a[s0:s1].unsqueeze(-1) * g
            t_act[s0:s1] = t_act[s0:s1] + tau_k.sum(dim=-1)
            c_num[s0:s1] = c_num[s0:s1] + (tau_k.unsqueeze(-1) * cols.unsqueeze(0)).sum(dim=1)

    c_act = c_num / (t_act.unsqueeze(-1) + 1e-6)
    return t_act, c_act


def render_isolated_variant(
    scene: GaussianScene,
    cache: dict[str, torch.Tensor],
    ray_idx: torch.Tensor,
    variant: str,
    sigma_pix_rad: float = 0.02,
) -> torch.Tensor:
    """Render ray batch `ray_idx` under a specific isolated mathematical variant."""
    p0 = cache["p0"][:, ray_idx]
    p1 = cache["p1"][:, ray_idx]
    mid_alive = cache["mid_alive"][:, ray_idx]
    active = cache["active"][:, ray_idx]

    S, B, _ = p0.shape
    R, inv_s = scene.precision_factors()
    W = R * inv_s.unsqueeze(1)
    opac, cols = scene.opacities, scene.colors

    tau = torch.zeros((S, B), dtype=p0.dtype, device=p0.device)
    rgb = torch.zeros((S, B, 3), dtype=p0.dtype, device=p0.device)

    if torch.any(active):
        p0_a = p0[active]
        p1_a = p1[active]
        d_a = p1_a - p0_a
        ds_a = torch.linalg.norm(d_a, dim=-1) + 1e-8

        if variant == "uncorrected_erf":
            t_act, c_act = _analytic_segment_gaussian_integral(
                p0_a, p1_a, scene.means, R, inv_s, opac, cols
            )
        elif variant == "uncorrected_gl2":
            off = 0.5 / math.sqrt(3.0)
            x1 = p0_a + (0.5 - off) * d_a
            x2 = p0_a + (0.5 + off) * d_a
            t_act, c_act = _eval_points_blended(
                [x1, x2], [0.5, 0.5], ds_a, scene.means, W, opac, cols
            )
        else:
            h_a = cache["h"][:, ray_idx][active]
            h2_a = (h_a * h_a).unsqueeze(-1)
            acc_a = cache["acc_mid"][:, ray_idx][active]

            if variant == "osculating_gl3":
                # 3-point Gauss-Legendre on [0, 1]
                s35 = 0.5 * math.sqrt(3.0 / 5.0)
                nodes = [0.5 - s35, 0.5, 0.5 + s35]
                wts = [5.0 / 18.0, 8.0 / 18.0, 5.0 / 18.0]
                pts = [p0_a + t * d_a - 0.5 * t * (1.0 - t) * h2_a * acc_a for t in nodes]
                t_act, c_act = _eval_points_blended(
                    pts, wts, ds_a, scene.means, W, opac, cols
                )
            else:
                off = 0.5 / math.sqrt(3.0)
                t1, t2 = 0.5 - off, 0.5 + off
                sag = 0.5 * t1 * (1.0 - t1)
                x1 = p0_a + t1 * d_a - sag * h2_a * acc_a
                x2 = p0_a + t2 * d_a - sag * h2_a * acc_a

                if variant == "osculating_gl2":
                    t_act, c_act = _eval_points_blended(
                        [x1, x2], [0.5, 0.5], ds_a, scene.means, W, opac, cols
                    )
                elif variant == "stage_c_no_det":
                    J_a_T = cache["tidal_J"][:, ray_idx][active].transpose(-1, -2)
                    t_act, c_act = _eval_points_blended(
                        [x1, x2], [0.5, 0.5], ds_a, scene.means, W, opac, cols, J_a_T=J_a_T
                    )
                elif variant == "stage_c_full":
                    J_a_T = cache["tidal_J"][:, ray_idx][active].transpose(-1, -2)
                    jac_w = cache["jac_w"][:, ray_idx][active]
                    t_act, c_act = _eval_points_blended(
                        [x1, x2], [0.5, 0.5], ds_a, scene.means, W, opac, cols,
                        J_a_T=J_a_T, jac_w=jac_w
                    )
                elif variant == "sachs_ewa_jacobi":
                    D_a = cache["D_mid"][:, ray_idx][active]
                    E_a = cache["E_mid"][:, ray_idx][active]
                    t_act, c_act = _eval_sachs_ewa_gl2(
                        x1, x2, ds_a, D_a, E_a, sigma_pix_rad,
                        scene.means, R, scene.scales, opac, cols
                    )
                else:
                    raise ValueError(f"Unknown variant: {variant}")

        tau[active] = t_act * mid_alive[active]
        rgb[active] = c_act

    alpha = 1.0 - torch.exp(-tau)
    ones = torch.ones((1, B), dtype=alpha.dtype, device=alpha.device)
    trans = torch.cumprod(torch.cat([ones, 1.0 - alpha[:-1] + 1e-8], dim=0), dim=0)
    return ((trans * alpha).unsqueeze(-1) * rgb).sum(dim=0)


def train_and_eval_isolated(
    dataset: dict,
    train_cache: dict,
    test_cache: dict,
    variant: str,
    seed: int,
    num_gaussians: int = 96,
    iters: int = 180,
    batch_rays: int = 256,
    lr: float = 0.035,
    sigma_pix_rad: float = 0.015,
) -> dict:
    """Train one isolated variant with fixed seed and evaluate on held-out views & 3D grid."""
    from src.metrics import compute_3d_metrics, compute_psnr, compute_ssim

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

    t0 = time.perf_counter()
    for _ in range(iters):
        idx = torch.randint(0, n_total, (batch_rays,))
        pred = render_isolated_variant(scene, train_cache, idx, variant, sigma_pix_rad)
        loss = F.mse_loss(pred, gt_flat[idx]) + 0.15 * F.l1_loss(pred, gt_flat[idx])
        loss = loss + 1e-4 * scene.opacities.mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    train_sec = time.perf_counter() - t0

    with torch.no_grad():
        test_imgs = dataset["test_imgs"]
        n_test_rays = test_imgs.reshape(-1, 3).shape[0]
        preds = []
        for s0 in range(0, n_test_rays, 1024):
            s1 = min(n_test_rays, s0 + 1024)
            idx_eval = torch.arange(s0, s1)
            preds.append(render_isolated_variant(scene, test_cache, idx_eval, variant, sigma_pix_rad))
        pred_stack = torch.clamp(torch.cat(preds, dim=0).reshape(test_imgs.shape), 0.0, 1.0)
        psnr = compute_psnr(pred_stack, test_imgs)
        ssim = compute_ssim(pred_stack, test_imgs)
        pred_sigma, _ = scene.eval_field(dataset["grid_pts"])
        m3d = compute_3d_metrics(pred_sigma, dataset["gt_sigma"])

    return {
        "psnr": round(psnr, 4),
        "ssim": round(ssim, 5),
        "density_mse_3d": round(m3d["density_mse_3d"], 6),
        "iou_3d": round(m3d["iou_3d"], 4),
        "train_sec": round(train_sec, 2),
        "seed": seed,
    }

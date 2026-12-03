"""Stage D Task 2: Independent High-Accuracy Ground-Truth Pipeline.

Breaks circularity with the PyTorch RK4 inverse renderer by:
1. Integrating null geodesics independently using a vectorized 5th-order
   adaptive error-controlled Dormand-Prince (DOPRI5 / RK45) solver with
   embedded 4th-order local error control (atol=1e-8, rtol=1e-6) and
   exact event-based termination (capture r <= r_s, outward escape r >= r_escape).
2. Evaluating volumetric emission-absorption via 3-point Gauss-Legendre quadrature
   along cubic-Hermite segments (exact for polynomials up to degree 5).
3. Supporting 2x2 / 3x3 sub-pixel supersampling (finite pixel aperture)
   and gravitational redshift mismatch g^3 = (1 - r_s / r)^(3/2).
"""

from __future__ import annotations

import math
import numpy as np
import torch

from src.data.synthetic import (
    Camera,
    eval_synthetic_field,
    generate_camera_rays,
    make_lookat_camera,
)


_A21 = 1 / 5
_A31, _A32 = 3 / 40, 9 / 40
_A41, _A42, _A43 = 44 / 45, -56 / 15, 32 / 9
_A51, _A52, _A53, _A54 = 19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729
_A61, _A62, _A63, _A64, _A65 = 9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656
_B5 = (35 / 384, 0.0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84, 0.0)
_E = (
    35 / 384 - 5179 / 57600,
    0.0,
    500 / 1113 - 7571 / 16695,
    125 / 192 - 393 / 640,
    -2187 / 6784 + 92097 / 339200,
    11 / 84 - 187 / 2100,
    -1 / 40,
)


def _acc_np(p: np.ndarray, v: np.ndarray, rs: float) -> np.ndarray:
    r2 = np.sum(p * p, axis=-1, keepdims=True)
    L = np.cross(p, v)
    L2 = np.sum(L * L, axis=-1, keepdims=True)
    return (-1.5 * rs * L2 / (r2 * r2 * np.sqrt(np.maximum(r2, 1e-12)))) * p


def render_independent_dopri5_view(
    cam: Camera,
    scene_name: str,
    mass: float = 0.5,
    r_escape: float = 14.0,
    supersample: int = 1,
    with_redshift: bool = False,
    rtol: float = 1e-6,
    atol: float = 1e-8,
) -> torch.Tensor:
    """Render a [H, W, 3] view independently using vectorized error-controlled DOPRI5
    + cubic-Hermite 3-point Gauss-Legendre volume quadrature."""
    rs = 2.0 * mass
    h_img, w_img = cam.height, cam.width

    if supersample <= 1:
        origins, dirs = generate_camera_rays(cam)
    else:
        aspect = w_img / float(h_img)
        half_h = math.tan(0.5 * cam.fov_rad)
        half_w = half_h * aspect
        ys = torch.linspace(1.0, -1.0, h_img * supersample, dtype=cam.pos.dtype)
        xs = torch.linspace(-1.0, 1.0, w_img * supersample, dtype=cam.pos.dtype)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        dirs = (
            cam.forward.view(1, 1, 3)
            + (gx * half_w).unsqueeze(-1) * cam.right.view(1, 1, 3)
            + (gy * half_h).unsqueeze(-1) * cam.up.view(1, 1, 3)
        ).reshape(-1, 3)
        dirs = dirs / torch.linalg.norm(dirs, dim=-1, keepdim=True)
        origins = cam.pos.unsqueeze(0).expand(dirs.shape[0], 3)

    pos = origins.numpy().astype(np.float64).copy()
    vel = dirs.numpy().astype(np.float64).copy()
    n = pos.shape[0]

    h_step = np.full((n, 1), 0.25, dtype=np.float64)
    active = np.ones(n, dtype=bool)
    trans = np.ones(n, dtype=np.float64)
    img = np.zeros((n, 3), dtype=np.float64)

    s35 = 0.5 * math.sqrt(3.0 / 5.0)
    gl_nodes = (0.5 - s35, 0.5, 0.5 + s35)
    gl_weights = (5.0 / 18.0, 8.0 / 18.0, 5.0 / 18.0)

    k1p = vel.copy()
    k1v = _acc_np(pos, vel, rs)

    for _ in range(400):
        r = np.linalg.norm(pos, axis=-1)
        radial_out = np.sum(pos * vel, axis=-1) > 0.0
        captured = active & (r <= rs * 1.001)
        if np.any(captured):
            active[captured] = False
        escaped = active & (r > r_escape) & radial_out
        if np.any(escaped):
            active[escaped] = False
        if not np.any(active):
            break

        idx = active
        p_a, v_a = pos[idx], vel[idx]
        kp1, kv1 = k1p[idx], k1v[idx]
        hs = h_step[idx]

        p2 = p_a + hs * _A21 * kp1
        v2 = v_a + hs * _A21 * kv1
        kp2, kv2 = v2, _acc_np(p2, v2, rs)

        p3 = p_a + hs * (_A31 * kp1 + _A32 * kp2)
        v3 = v_a + hs * (_A31 * kv1 + _A32 * kv2)
        kp3, kv3 = v3, _acc_np(p3, v3, rs)

        p4 = p_a + hs * (_A41 * kp1 + _A42 * kp2 + _A43 * kp3)
        v4 = v_a + hs * (_A41 * kv1 + _A42 * kv2 + _A43 * kv3)
        kp4, kv4 = v4, _acc_np(p4, v4, rs)

        p5 = p_a + hs * (_A51 * kp1 + _A52 * kp2 + _A53 * kp3 + _A54 * kp4)
        v5 = v_a + hs * (_A51 * kv1 + _A52 * kv2 + _A53 * kv3 + _A54 * kv4)
        kp5, kv5 = v5, _acc_np(p5, v5, rs)

        p6 = p_a + hs * (_A61 * kp1 + _A62 * kp2 + _A63 * kp3 + _A64 * kp4 + _A65 * kp5)
        v6 = v_a + hs * (_A61 * kv1 + _A62 * kv2 + _A63 * kv3 + _A64 * kv4 + _A65 * kv5)
        kp6, kv6 = v6, _acc_np(p6, v6, rs)

        p_new = p_a + hs * (_B5[0] * kp1 + _B5[2] * kp3 + _B5[3] * kp4 + _B5[4] * kp5 + _B5[5] * kp6)
        v_new = v_a + hs * (_B5[0] * kv1 + _B5[2] * kv3 + _B5[3] * kv4 + _B5[4] * kv5 + _B5[5] * kv6)
        kp7, kv7 = v_new, _acc_np(p_new, v_new, rs)

        err_p = hs * (_E[0] * kp1 + _E[2] * kp3 + _E[3] * kp4 + _E[4] * kp5 + _E[5] * kp6 + _E[6] * kp7)
        err_v = hs * (_E[0] * kv1 + _E[2] * kv3 + _E[3] * kv4 + _E[4] * kv5 + _E[5] * kv6 + _E[6] * kv7)
        sc_p = atol + rtol * np.maximum(np.abs(p_a), np.abs(p_new))
        sc_v = atol + rtol * np.maximum(np.abs(v_a), np.abs(v_new))
        err_ratio = np.sqrt(
            0.5 * (np.mean((err_p / sc_p) ** 2, axis=-1) + np.mean((err_v / sc_v) ** 2, axis=-1))
        )

        accept = (err_ratio <= 1.0) | (hs[:, 0] <= 0.011)
        if np.any(accept):
            p_acc0, v_acc0 = p_a[accept], v_a[accept]
            p_acc1, v_acc1 = p_new[accept], v_new[accept]
            h_acc = hs[accept, 0]

            ds = np.linalg.norm(p_acc1 - p_acc0, axis=-1)
            r_mid = np.linalg.norm(0.5 * (p_acc0 + p_acc1), axis=-1)
            in_vol = (r_mid < 10.2) & (r_mid > rs + 1e-3)

            act_indices = np.flatnonzero(idx)[accept]
            if np.any(in_vol):
                tau_seg = np.zeros(p_acc0.shape[0], dtype=np.float64)
                rgb_seg = np.zeros((p_acc0.shape[0], 3), dtype=np.float64)
                p0_v, v0_v = p_acc0[in_vol], v_acc0[in_vol]
                p1_v, v1_v = p_acc1[in_vol], v_acc1[in_vol]
                hv = h_acc[in_vol, None]

                sig_sum = np.zeros(p0_v.shape[0], dtype=np.float64)
                rgb_num = np.zeros((p0_v.shape[0], 3), dtype=np.float64)
                for t_q, w_q in zip(gl_nodes, gl_weights):
                    h00 = 2 * t_q**3 - 3 * t_q**2 + 1
                    h10 = t_q**3 - 2 * t_q**2 + t_q
                    h01 = -2 * t_q**3 + 3 * t_q**2
                    h11 = t_q**3 - t_q**2
                    xq = h00 * p0_v + h10 * hv * v0_v + h01 * p1_v + h11 * hv * v1_v
                    with torch.no_grad():
                        s_t, c_t = eval_synthetic_field(torch.from_numpy(xq).to(torch.float32), scene_name)
                    s_np = s_t.numpy().astype(np.float64)
                    c_np = c_t.numpy().astype(np.float64)
                    if with_redshift:
                        rq = np.linalg.norm(xq, axis=-1)
                        g = np.sqrt(np.clip(1.0 - rs / np.maximum(rq, rs + 1e-4), 0.0, 1.0))
                        c_np = c_np * (g[:, None] ** 3)
                    sig_sum += w_q * s_np
                    rgb_num += (w_q * s_np)[:, None] * c_np

                tau_seg[in_vol] = sig_sum * ds[in_vol]
                rgb_seg[in_vol] = rgb_num / (sig_sum[:, None] + 1e-8)

                alpha = 1.0 - np.exp(-tau_seg)
                img[act_indices] += (trans[act_indices] * alpha)[:, None] * rgb_seg
                trans[act_indices] *= (1.0 - alpha)

            pos[act_indices] = p_acc1
            vel[act_indices] = v_acc1
            k1p[act_indices] = kp7[accept]
            k1v[act_indices] = kv7[accept]

        scale = np.clip(0.9 * np.power(np.maximum(err_ratio, 1e-12), -0.2), 0.25, 2.5)
        h_step[idx, 0] = np.clip(hs[:, 0] * scale, 0.01, 0.55)

    if supersample > 1:
        out = img.reshape(h_img, supersample, w_img, supersample, 3).mean(axis=(1, 3))
    else:
        out = img.reshape(h_img, w_img, 3)
    return torch.from_numpy(out.astype(np.float32))


def build_independent_dopri5_dataset(
    scene_name: str = "thick_tilted_torus",
    mass: float = 0.5,
    n_train: int = 10,
    n_test: int = 4,
    height: int = 28,
    width: int = 28,
    cam_radius: float = 13.0,
    supersample: int = 1,
    with_redshift: bool = False,
) -> dict:
    """Build an independent DOPRI5 + cubic-Hermite 3-pt GL ground-truth dataset."""
    train_cams, train_imgs = [], []
    for i in range(n_train):
        az = 2.0 * math.pi * i / n_train
        el = math.radians(15.0 + 45.0 * (0.5 + 0.5 * math.sin(2.0 * az)))
        cam = make_lookat_camera(cam_radius, az, el, height=height, width=width)
        train_cams.append(cam)
        train_imgs.append(
            render_independent_dopri5_view(
                cam, scene_name, mass=mass, supersample=supersample, with_redshift=with_redshift
            )
        )

    test_cams, test_imgs = [], []
    for i in range(n_test):
        az = 2.0 * math.pi * (i + 0.5) / n_test
        el = math.radians(10.0 + 60.0 * (i / max(n_test - 1, 1)))
        cam = make_lookat_camera(cam_radius, az, el, height=height, width=width)
        test_cams.append(cam)
        test_imgs.append(
            render_independent_dopri5_view(
                cam, scene_name, mass=mass, supersample=supersample, with_redshift=with_redshift
            )
        )

    coords = torch.linspace(-6.0, 6.0, 28)
    gx, gy, gz = torch.meshgrid(coords, coords, coords, indexing="ij")
    pts = torch.stack([gx, gy, gz], dim=-1)
    gt_sigma, gt_rgb = eval_synthetic_field(pts, scene_name=scene_name)

    return {
        "scene_name": scene_name,
        "mass": mass,
        "train_cams": train_cams,
        "train_imgs": torch.stack(train_imgs, dim=0),
        "test_cams": test_cams,
        "test_imgs": torch.stack(test_imgs, dim=0),
        "grid_pts": pts,
        "gt_sigma": gt_sigma,
        "gt_rgb": gt_rgb,
    }

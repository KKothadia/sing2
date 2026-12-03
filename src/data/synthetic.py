"""Synthetic Schwarzschild 3D Ground-Truth Scene & Multi-View Dataset Generator (Phase 3).

Generates reproducible multi-view lensed observations using fine-step curved-ray
volumetric emission-absorption integration, plus 3D ground-truth density/emission grids
for quantitative 3D evaluation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
import torch

from src.physics.diff_raytracer import integrate_geodesics


@dataclass
class Camera:
    pos: torch.Tensor      # [3]
    forward: torch.Tensor  # [3]
    right: torch.Tensor    # [3]
    up: torch.Tensor       # [3]
    fov_rad: float
    height: int
    width: int


def make_lookat_camera(
    radius: float,
    azimuth_rad: float,
    elevation_rad: float,
    fov_deg: float = 50.0,
    height: int = 64,
    width: int = 64,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> Camera:
    """Create a pinhole camera on a sphere of given radius looking at the origin."""
    ce = math.cos(elevation_rad)
    pos = torch.tensor(
        [
            radius * ce * math.cos(azimuth_rad),
            radius * math.sin(elevation_rad),
            radius * ce * math.sin(azimuth_rad),
        ],
        dtype=dtype,
        device=device,
    )
    forward = -pos / torch.linalg.norm(pos)
    world_up = torch.tensor([0.0, 1.0, 0.0], dtype=dtype, device=device)
    if abs(float(torch.dot(forward, world_up))) > 0.99:
        world_up = torch.tensor([0.0, 0.0, 1.0], dtype=dtype, device=device)
    right = torch.cross(forward, world_up, dim=-1)
    right = right / torch.linalg.norm(right)
    up = torch.cross(right, forward, dim=-1)
    up = up / torch.linalg.norm(up)
    return Camera(
        pos=pos,
        forward=forward,
        right=right,
        up=up,
        fov_rad=math.radians(fov_deg),
        height=height,
        width=width,
    )


def generate_camera_rays(cam: Camera) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (origins [H*W, 3], unit_dirs [H*W, 3]) for a pinhole camera."""
    h, w = cam.height, cam.width
    aspect = w / float(h)
    half_h = math.tan(0.5 * cam.fov_rad)
    half_w = half_h * aspect

    ys = torch.linspace(1.0, -1.0, h, dtype=cam.pos.dtype, device=cam.pos.device)
    xs = torch.linspace(-1.0, 1.0, w, dtype=cam.pos.dtype, device=cam.pos.device)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")

    dirs = (
        cam.forward.view(1, 1, 3)
        + (grid_x * half_w).unsqueeze(-1) * cam.right.view(1, 1, 3)
        + (grid_y * half_h).unsqueeze(-1) * cam.up.view(1, 1, 3)
    )
    dirs = dirs.reshape(-1, 3)
    dirs = dirs / torch.linalg.norm(dirs, dim=-1, keepdim=True)
    origins = cam.pos.unsqueeze(0).expand(dirs.shape[0], 3).clone()
    return origins, dirs


def eval_synthetic_field(
    x: torch.Tensor, scene_name: str = "warped_torus"
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate analytical ground-truth 3D (density [...], rgb [..., 3]) at points x [..., 3]."""
    px, py, pz = x[..., 0], x[..., 1], x[..., 2]
    r_xz = torch.sqrt(px * px + pz * pz + 1e-8)
    phi = torch.atan2(pz, px)

    if scene_name == "warped_torus":
        # Gently warped accretion torus (r_major=3.8) + asymmetric hotspot + 3 off-plane clumps
        warp_y = 0.35 * torch.sin(phi)
        d_torus2 = (r_xz - 3.8) ** 2 / (0.75 ** 2) + (py - warp_y) ** 2 / (0.28 ** 2)
        hotspot = 1.0 + 0.65 * torch.cos(phi - 0.6)
        sigma_torus = 1.2 * hotspot * torch.exp(-0.5 * d_torus2)

        # Off-plane volumetric plasma clumps to test true 3D recovery
        clumps = [
            (torch.tensor([2.6, 1.1, 2.2], dtype=x.dtype, device=x.device), 0.55, 1.4),
            (torch.tensor([-3.0, -0.9, 1.8], dtype=x.dtype, device=x.device), 0.60, 1.2),
            (torch.tensor([0.5, 1.4, -3.3], dtype=x.dtype, device=x.device), 0.50, 1.3),
        ]
        sigma_clumps = torch.zeros_like(sigma_torus)
        for center, rad, amp in clumps:
            d2 = ((x - center) ** 2).sum(dim=-1) / (rad ** 2)
            sigma_clumps = sigma_clumps + amp * torch.exp(-0.5 * d2)

        sigma = sigma_torus + sigma_clumps
        # Blackbody-inspired radial + clump coloring
        t = torch.clamp((r_xz - 2.2) / 3.5, 0.0, 1.0)
        col_torus = torch.stack(
            [
                1.0 - 0.25 * t,
                0.78 - 0.45 * t,
                0.35 - 0.28 * t,
            ],
            dim=-1,
        )
        col_clump = torch.tensor([0.35, 0.72, 1.0], dtype=x.dtype, device=x.device)
        w_c = sigma_clumps / (sigma + 1e-6)
        rgb = (1.0 - w_c.unsqueeze(-1)) * col_torus + w_c.unsqueeze(-1) * col_clump
        return sigma, torch.clamp(rgb, 0.0, 1.0)

    elif scene_name == "binary_spiral":
        # Two-arm 3D spiral + polar knots
        spiral_phase = 2.0 * (phi - 0.65 * r_xz)
        arm = 0.5 * (1.0 + torch.cos(spiral_phase))
        radial_env = torch.exp(-0.5 * ((r_xz - 3.6) / 1.1) ** 2)
        vert_env = torch.exp(-0.5 * (py / 0.35) ** 2)
        sigma = 1.6 * arm * radial_env * vert_env

        # Polar knots
        for y_sign in (-1.0, 1.0):
            c = torch.tensor([0.0, y_sign * 2.6, 0.0], dtype=x.dtype, device=x.device)
            d2 = ((x - c) ** 2).sum(dim=-1) / (0.55 ** 2)
            sigma = sigma + 1.4 * torch.exp(-0.5 * d2)

        rgb = torch.stack(
            [
                0.95 * torch.ones_like(sigma),
                0.45 + 0.4 * arm,
                0.25 + 0.65 * (py.abs() / (py.abs() + 1.0)),
            ],
            dim=-1,
        )
        return sigma, torch.clamp(rgb, 0.0, 1.0)

    elif scene_name == "double_helix_spiral":
        # 3D twin helical filaments spiraling vertically around the black hole
        helix_y = 1.45 * torch.sin(phi - 0.55 * r_xz)
        d1 = ((r_xz - 3.5) ** 2) / (0.65 ** 2) + ((py - helix_y) ** 2) / (0.38 ** 2)
        d2 = ((r_xz - 3.5) ** 2) / (0.65 ** 2) + ((py + helix_y) ** 2) / (0.38 ** 2)
        sigma = 1.45 * torch.exp(-0.5 * d1) + 1.35 * torch.exp(-0.5 * d2)

        # Asymmetric bright knot to break azimuthal symmetry
        knot = torch.tensor([-2.8, 0.9, -2.4], dtype=x.dtype, device=x.device)
        sigma = sigma + 1.5 * torch.exp(-0.5 * ((x - knot) ** 2).sum(dim=-1) / (0.55 ** 2))

        w1 = torch.exp(-0.5 * d1)
        w2 = torch.exp(-0.5 * d2)
        c1 = torch.tensor([1.0, 0.58, 0.22], dtype=x.dtype, device=x.device)
        c2 = torch.tensor([0.30, 0.85, 0.95], dtype=x.dtype, device=x.device)
        rgb = (w1.unsqueeze(-1) * c1 + w2.unsqueeze(-1) * c2) / (w1 + w2 + 1e-6).unsqueeze(-1)
        return sigma, torch.clamp(rgb, 0.0, 1.0)

    elif scene_name == "thick_tilted_torus":
        # Held-out test geometry: 25-degree tilted double-ring torus + polar halo knots
        tilt = math.radians(25.0)
        ct, st = math.cos(tilt), math.sin(tilt)
        ty = ct * py - st * pz
        tz = st * py + ct * pz
        r_tilt = torch.sqrt(px * px + tz * tz + 1e-8)
        phi_tilt = torch.atan2(tz, px)

        ring1 = ((r_tilt - 3.3) ** 2) / (0.55 ** 2) + (ty ** 2) / (0.32 ** 2)
        ring2 = ((r_tilt - 5.0) ** 2) / (0.65 ** 2) + ((ty - 0.35 * torch.cos(2.0 * phi_tilt)) ** 2) / (0.30 ** 2)
        mod = 1.0 + 0.5 * torch.sin(phi_tilt + 0.4)
        sigma = 1.35 * mod * torch.exp(-0.5 * ring1) + 1.05 * torch.exp(-0.5 * ring2)

        knot_a = torch.tensor([2.2, -1.6, -2.1], dtype=x.dtype, device=x.device)
        knot_b = torch.tensor([-2.0, 1.7, 2.3], dtype=x.dtype, device=x.device)
        sigma = sigma + 1.3 * torch.exp(-0.5 * ((x - knot_a) ** 2).sum(dim=-1) / (0.5 ** 2))
        sigma = sigma + 1.3 * torch.exp(-0.5 * ((x - knot_b) ** 2).sum(dim=-1) / (0.5 ** 2))

        t = torch.clamp((r_tilt - 2.4) / 3.2, 0.0, 1.0)
        rgb = torch.stack(
            [1.0 - 0.35 * t, 0.65 - 0.15 * t, 0.25 + 0.65 * t],
            dim=-1,
        )
        return sigma, torch.clamp(rgb, 0.0, 1.0)

    else:
        raise ValueError(f"Unknown synthetic scene: {scene_name}")


@torch.no_grad()
def render_ground_truth_view(
    cam: Camera,
    scene_name: str = "warped_torus",
    mass: float = 0.5,
    num_steps: int = 180,
    step_coeff: float = 0.025,
) -> torch.Tensor:
    """Render a [H, W, 3] ground-truth image using fine-step curved-ray integration."""
    origins, dirs = generate_camera_rays(cam)
    traj = integrate_geodesics(
        origins,
        dirs,
        mass=mass,
        num_steps=num_steps,
        step_coeff=step_coeff,
        h_min=0.015,
        h_max=0.5,
        horizon_eps=0.015,
        r_escape=14.0,
        use_checkpoint=False,
    )
    pos = traj["pos"]       # [S+1, N, 3]
    alive = traj["alive"]   # [S+1, N]
    h = traj["h"]           # [S, N]
    mid_pos = 0.5 * (pos[:-1] + pos[1:])  # [S, N, 3]
    ds = torch.linalg.norm(pos[1:] - pos[:-1], dim=-1)  # [S, N]
    mid_alive = 0.5 * (alive[:-1] + alive[1:])

    sigma, rgb = eval_synthetic_field(mid_pos, scene_name=scene_name)
    # Mask outside active volume, inside horizon, and frozen steps
    r_mid = torch.linalg.norm(mid_pos, dim=-1)
    sigma = sigma * mid_alive * ((r_mid < 10.0) & (h > 0.0)).to(sigma.dtype)

    alpha = 1.0 - torch.exp(-sigma * ds)  # [S, N]
    # Transmittance T_i = prod_{j<i} (1 - alpha_j)
    ones = torch.ones((1, alpha.shape[1]), dtype=alpha.dtype, device=alpha.device)
    trans = torch.cumprod(torch.cat([ones, 1.0 - alpha[:-1] + 1e-8], dim=0), dim=0)
    weights = trans * alpha  # [S, N]
    img = (weights.unsqueeze(-1) * rgb).sum(dim=0)  # [N, 3]
    return img.reshape(cam.height, cam.width, 3)


def build_synthetic_dataset(
    scene_name: str = "warped_torus",
    mass: float = 0.5,
    n_train: int = 12,
    n_test: int = 6,
    height: int = 64,
    width: int = 64,
    cam_radius: float = 13.0,
    noise_std: float = 0.0,
    noise_seed: int = 123,
) -> dict:
    """Create train/test multi-view dataset + 3D ground-truth voxel grid.

    Optional Gaussian RGB noise (`noise_std`) is added only to training observations;
    held-out test views remain clean ground truth.
    """
    gen = torch.Generator().manual_seed(noise_seed)
    train_cams = []
    train_imgs = []
    for i in range(n_train):
        az = 2.0 * math.pi * i / n_train
        el = math.radians(15.0 + 45.0 * (0.5 + 0.5 * math.sin(2.0 * az)))
        cam = make_lookat_camera(cam_radius, az, el, height=height, width=width)
        train_cams.append(cam)
        img = render_ground_truth_view(cam, scene_name=scene_name, mass=mass)
        if noise_std > 0.0:
            noise = torch.randn(img.shape, generator=gen, dtype=img.dtype) * noise_std
            img = torch.clamp(img + noise, 0.0, 1.0)
        train_imgs.append(img)

    test_cams = []
    test_imgs = []
    for i in range(n_test):
        az = 2.0 * math.pi * (i + 0.5) / n_test
        el = math.radians(10.0 + 60.0 * (i / max(n_test - 1, 1)))
        cam = make_lookat_camera(cam_radius, az, el, height=height, width=width)
        test_cams.append(cam)
        test_imgs.append(render_ground_truth_view(cam, scene_name=scene_name, mass=mass))

    # 3D ground-truth density grid in [-6, 6]^3 for volumetric evaluation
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

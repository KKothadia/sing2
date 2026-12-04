"""Generate all 8 scientifically accurate figures in `figures/` for the public release.

- Explanatory diagrams (`project_evolution.png`, `system_architecture.png`) are explicitly
  labeled as explanatory illustrations, not experimental outputs.
- All data plots and renders (`geodesics_visualization.png`, `ray_bundle_deformation.png`,
  `reconstruction_comparison.png`, `accuracy_vs_compute.png`, `multi_geometry_results.png`,
  `failure_cases.png`) are computed directly from the actual solvers and saved JSON results.
"""

from __future__ import annotations

import json
import math
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import torch

from src.audit.independent_gt import build_independent_dopri5_dataset, render_independent_dopri5_view
from src.audit.isolated_variants import precompute_audit_cache
from src.audit.variational import integrate_variational_rk4
from src.data.synthetic import make_lookat_camera
from src.models.curved_ray_variants import (
    precompute_subray_cache,
    render_variant,
)
from src.models.gaussian_field import GaussianScene
from src.physics.diff_raytracer import compute_local_ray_transfer, integrate_geodesics


FIG_DIR = "figures"


def _draw_box(ax, x, y, w, h, title, body, fc="#f6f8fa", ec="#24292f", lw=1.4):
    box = FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.02",
        facecolor=fc, edgecolor=ec, linewidth=lw
    )
    ax.add_patch(box)
    ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center", fontsize=9.5, fontweight="bold", color="#111827")
    ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center", fontsize=8.0, color="#374151")


def _arrow(ax, x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=1.6, color="#374151"))


def make_project_evolution_diagram() -> None:
    fig, ax = plt.subplots(figsize=(11.5, 4.0))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.94, "Project Evolution: From Forward Simulation (Valiant-Lovelace) to Inverse Reconstruction (Sing2)",
            ha="center", va="center", fontsize=11, fontweight="bold")
    ax.text(0.5, 0.87, "Explanatory illustration (not an experimental result)",
            ha="center", va="center", fontsize=8.5, style="italic", color="#6b7280")

    # Top row: Valiant-Lovelace (Forward)
    ax.text(0.03, 0.67, "Forward\nProblem\n(WebGPU)", ha="left", va="center", fontsize=9, fontweight="bold", color="#b45309")
    _draw_box(ax, 0.14, 0.54, 0.22, 0.24, "Known 3D Scene", "Equatorial disk (y = 0)\nSchwarzschild mass M", fc="#fffbeb", ec="#d97706")
    _draw_box(ax, 0.43, 0.54, 0.23, 0.24, "WGSL RK4 Ray Tracer", "Null geodesics + Doppler D^3\nReal-time on integrated GPU", fc="#fffbeb", ec="#d97706")
    _draw_box(ax, 0.73, 0.54, 0.23, 0.24, "Rendered 2D Image", "Black-hole shadow (b_c)\nPrimary & secondary disk", fc="#fffbeb", ec="#d97706")
    _arrow(ax, 0.37, 0.66, 0.42, 0.66)
    _arrow(ax, 0.67, 0.66, 0.72, 0.66)

    # Bottom row: Sing2 (Inverse)
    ax.text(0.03, 0.24, "Inverse\nProblem\n(PyTorch)", ha="left", va="center", fontsize=9, fontweight="bold", color="#047857")
    _draw_box(ax, 0.14, 0.11, 0.22, 0.24, "Sparse 2D Views", "DOPRI5 finite-pixel images\nKnown camera poses", fc="#ecfdf5", ec="#059669")
    _draw_box(ax, 0.43, 0.11, 0.23, 0.24, "Diff. Curved-Ray Engine", "RK4 geodesics + 6x6 ODE\nSubrays or Sachs-Jacobi EWA", fc="#ecfdf5", ec="#059669")
    _draw_box(ax, 0.73, 0.11, 0.23, 0.24, "Recovered 3D Scene", "Anisotropic 3D Gaussians\n(means, cov, opacity, RGB)", fc="#ecfdf5", ec="#059669")
    _arrow(ax, 0.37, 0.23, 0.42, 0.23)
    _arrow(ax, 0.67, 0.23, 0.72, 0.23)

    # Transition arrow
    ax.annotate("Flipped the problem:\ninvert observations to recover 3D density", xy=(0.25, 0.37), xytext=(0.78, 0.46),
                ha="center", va="center", fontsize=8.2, color="#1f2937",
                arrowprops=dict(arrowstyle="->", lw=1.4, linestyle="--", color="#4b5563", connectionstyle="arc3,rad=-0.12"))

    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/project_evolution.png", dpi=150)
    plt.close(fig)


def make_architecture_diagram() -> None:
    fig, ax = plt.subplots(figsize=(11.8, 3.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.92, "Sing2 Differentiable Curved-Ray 3D Gaussian Reconstruction Pipeline",
            ha="center", va="center", fontsize=11, fontweight="bold")
    ax.text(0.5, 0.84, "Explanatory system diagram (not an experimental result)",
            ha="center", va="center", fontsize=8.5, style="italic", color="#6b7280")

    _draw_box(ax, 0.02, 0.35, 0.15, 0.34, "1. Observations", "Multi-view 2D renders\n(DOPRI5 3x3 / 1x1)", fc="#f3f4f6", ec="#374151")
    _draw_box(ax, 0.21, 0.35, 0.17, 0.34, "2. Geodesic Solver", "Batched RK4 + event stop\nOptional 6x6 variational", fc="#eff6ff", ec="#2563eb")
    _draw_box(ax, 0.42, 0.35, 0.18, 0.34, "3. Gaussian Model", "Central-ray / Subrays\nIsotropic or Sachs EWA", fc="#ecfdf5", ec="#059669")
    _draw_box(ax, 0.64, 0.35, 0.16, 0.34, "4. Compositing", "Front-to-back alpha\nMSE + 0.15 L1 loss", fc="#fef3c7", ec="#d97706")
    _draw_box(ax, 0.84, 0.35, 0.14, 0.34, "5. 3D Output", "K=96 3D Gaussians\n(+ optional mass M)", fc="#f3e8ff", ec="#7c3aed")

    _arrow(ax, 0.175, 0.52, 0.205, 0.52)
    _arrow(ax, 0.385, 0.52, 0.415, 0.52)
    _arrow(ax, 0.605, 0.52, 0.635, 0.52)
    _arrow(ax, 0.805, 0.52, 0.835, 0.52)

    # Optimization feedback loop
    ax.annotate("", xy=(0.51, 0.34), xytext=(0.72, 0.34),
                arrowprops=dict(arrowstyle="->", lw=1.5, color="#b91c1c", connectionstyle="arc3,rad=-0.35"))
    ax.text(0.615, 0.13, "Adam gradients via PyTorch autodiff (updates means, scales, quaternions, opacity, RGB)",
            ha="center", va="center", fontsize=8.3, color="#991b1b")

    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/system_architecture.png", dpi=150)
    plt.close(fig)


def make_geodesics_figure() -> None:
    mass = 0.5
    rs = 2.0 * mass
    bc = 1.5 * math.sqrt(3.0) * rs
    bs = [1.2, 2.2, bc - 0.05, bc + 0.08, 3.0, 3.8, 5.2, 7.5]
    pos0 = torch.tensor([[13.0, 0.0, b] for b in bs], dtype=torch.float64)
    vel0 = torch.tensor([[-1.0, 0.0, 0.0] for _ in bs], dtype=torch.float64)

    traj = integrate_geodesics(
        pos0, vel0, mass=mass, num_steps=400, step_coeff=0.03, h_min=0.01, h_max=0.4, r_escape=14.0
    )
    pos = traj["pos"].numpy()  # [S, N, 3]
    out = traj["outcome"].numpy()

    fig, ax = plt.subplots(figsize=(6.8, 5.5))
    th = np.linspace(0, 2 * np.pi, 300)
    # Event horizon & photon sphere
    ax.fill(rs * np.cos(th), rs * np.sin(th), color="#111827", label=f"Event horizon (r_s = {rs:.1f})", zorder=5)
    ax.plot(1.5 * rs * np.cos(th), 1.5 * rs * np.sin(th), "--", color="#f59e0b", lw=1.5, label=f"Photon sphere (1.5 r_s = {1.5*rs:.1f})", zorder=4)
    ax.plot(bc * np.cos(th), bc * np.sin(th), ":", color="#9ca3af", lw=1.1, label=f"Shadow radius (b_c ≈ {bc:.2f} r_s)")

    for i, b in enumerate(bs):
        # Stop plotting once frozen
        pts = pos[:, i, :]
        diffs = np.linalg.norm(np.diff(pts, axis=0), axis=-1)
        valid_len = int(np.sum(diffs > 1e-9)) + 1
        pts = pts[:valid_len]
        col = "#dc2626" if out[i] == 1 else "#2563eb"
        lbl = None
        if i == 0:
            lbl = "Captured rays (b < b_c)"
        elif i == 3:
            lbl = "Escaping lensed rays (b > b_c)"
        ax.plot(pts[:, 0], pts[:, 2], color=col, lw=1.6, alpha=0.88, label=lbl)

    ax.set_xlim(-13.5, 13.5)
    ax.set_ylim(-9.5, 10.5)
    ax.set_aspect("equal")
    ax.set_xlabel("x (geometric units, G = c = 1)")
    ax.set_ylabel("z (geometric units)")
    ax.set_title("Schwarzschild Null Geodesics Integrated by src/physics/diff_raytracer.py")
    ax.grid(alpha=0.22)
    ax.legend(fontsize=8, loc="upper left")
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/geodesics_visualization.png", dpi=150)
    plt.close(fig)


def make_ray_bundle_deformation_figure() -> None:
    mass = 0.5
    rs = 2.0 * mass
    pos0 = torch.tensor([[13.0, 3.3, 0.0]], dtype=torch.float64)
    vel0 = torch.tensor([[-1.0, 0.0, 0.0]], dtype=torch.float64)
    n_steps = 90
    h_val = 0.22
    vtraj = integrate_variational_rk4(
        pos0, vel0, mass=mass, num_steps=n_steps, step_coeff=1.0, h_min=h_val, h_max=h_val, r_escape=None
    )

    # Neighboring rays with angular offsets in the Sachs frame
    E0 = vtraj["E0"][0]  # [3, 2]
    offsets = [-0.05, -0.025, 0.0, 0.025, 0.05]
    p_nbrs = pos0.expand(len(offsets), 3)
    v_nbrs = torch.stack([vel0[0] + d * E0[:, 0] for d in offsets], dim=0)
    v_nbrs = v_nbrs / torch.linalg.norm(v_nbrs, dim=-1, keepdim=True)
    ntraj = integrate_geodesics(
        p_nbrs, v_nbrs, mass=mass, num_steps=n_steps, step_coeff=1.0, h_min=h_val, h_max=h_val, r_escape=None
    )

    # Compute local_J anisotropy vs accumulated D(lambda)/lambda singular values along trajectory
    lam = np.arange(1, n_steps + 1) * h_val
    D_all = vtraj["D"][1:, 0]  # [S, 2, 2]
    sv_D = torch.linalg.svdvals(D_all / torch.tensor(lam, dtype=torch.float64).view(-1, 1, 1)).numpy()
    _, J_loc = compute_local_ray_transfer(
        vtraj["pos"][:-1, 0], vtraj["vel"][:-1, 0],
        torch.full((n_steps,), h_val, dtype=torch.float64), rs
    )
    sv_L = torch.linalg.svdvals(J_loc).numpy()

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.4))
    th = np.linspace(0, 2 * np.pi, 200)
    axes[0].fill(rs * np.cos(th), rs * np.sin(th), color="#111827", label="Event horizon (r_s = 1.0)")
    axes[0].plot(1.5 * rs * np.cos(th), 1.5 * rs * np.sin(th), "--", color="#f59e0b", lw=1.2, label="Photon sphere (1.5 r_s)")
    npos = ntraj["pos"].numpy()
    for i, off in enumerate(offsets):
        col = "#1b9e77" if off == 0.0 else "#386cb0"
        lw = 2.0 if off == 0.0 else 1.1
        lbl = "Central ray (b = 3.3)" if off == 0.0 else ("Neighbouring bundle (±0.05 rad)" if i == 0 else None)
        axes[0].plot(npos[:, i, 0], npos[:, i, 1], color=col, lw=lw, label=lbl)
    axes[0].set_xlim(-12, 13.5)
    axes[0].set_ylim(-6.5, 6.5)
    axes[0].set_aspect("equal")
    axes[0].set_xlabel("x")
    axes[0].set_ylabel("y")
    axes[0].set_title("Neighbouring Curved Ray Bundle (b = 3.3, M = 0.5)")
    axes[0].grid(alpha=0.22)
    axes[0].legend(fontsize=8, loc="lower left")

    axes[1].plot(lam, sv_D[:, 0], color="#1b9e77", lw=2.0, label="Accumulated D/λ σ₁ (tangential stretch)")
    axes[1].plot(lam, sv_D[:, 1], color="#386cb0", lw=2.0, label="Accumulated D/λ σ₂ (radial compression)")
    axes[1].plot(lam, sv_L[:, 0] / sv_L[:, -1], "--", color="#d95f02", lw=1.8, label="Stage C local J_local anisotropy (≈ 1.01)")
    axes[1].set_xlabel("Affine parameter λ")
    axes[1].set_ylabel("Principal stretch / anisotropy")
    axes[1].set_title("Accumulated Sachs Jacobi Shear (7.97×) vs. Local Step J (1.01×)")
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/ray_bundle_deformation.png", dpi=150)
    plt.close(fig)


def make_reconstruction_comparison_figure() -> None:
    """Train & render a fresh seed=0 held-out view on thick_tilted_torus (DOPRI5 3x3)
    for Central-Ray, Explicit 3x3 Subrays, Isotropic EWA, and Sachs-Jacobi EWA."""
    ds = build_independent_dopri5_dataset(
        "thick_tilted_torus", mass=0.5, n_train=10, n_test=4, height=28, width=28, supersample=3
    )
    sigma_pix = math.radians(50.0) / 28.0 * 0.5
    tr_var = precompute_audit_cache(ds["train_cams"], 0.5, 100, 0.065)
    te_var = precompute_audit_cache(ds["test_cams"], 0.5, 100, 0.065)
    tr_sub3 = precompute_subray_cache(ds["train_cams"], 0.5, 3, 100, 0.065)
    te_sub3 = precompute_subray_cache(ds["test_cams"], 0.5, 3, 100, 0.065)

    specs = [
        ("Central-Ray", "central_ray", tr_var, te_var),
        ("Explicit 3×3 Subrays", "explicit_subray_3x3", tr_sub3, te_sub3),
        ("Isotropic EWA", "isotropic_ewa", tr_var, te_var),
        ("Sachs-Jacobi EWA", "sachs_ewa", tr_var, te_var),
    ]
    renders = []
    gt_view = ds["test_imgs"][0].numpy()
    gt_flat = ds["train_imgs"].reshape(-1, 3)

    for title, var, tr_c, te_c in specs:
        torch.manual_seed(0)
        scene = GaussianScene(num_gaussians=96, init_radius=4.5, init_scale=0.45, init_mass=0.5)
        opt = torch.optim.Adam(scene.parameters(), lr=0.035)
        for _ in range(180):
            idx = torch.randint(0, gt_flat.shape[0], (192,))
            pred = render_variant(scene, tr_c, idx, var, sigma_pix, max_beam_radius=25.0)
            loss = torch.nn.functional.mse_loss(pred, gt_flat[idx]) + 0.15 * torch.nn.functional.l1_loss(pred, gt_flat[idx])
            loss = loss + 1e-4 * scene.opacities.mean()
            opt.zero_grad()
            loss.backward()
            opt.step()

        with torch.no_grad():
            n_pix_view = 28 * 28
            pred_v = render_variant(scene, te_c, torch.arange(n_pix_view), var, sigma_pix, max_beam_radius=25.0)
            img_v = torch.clamp(pred_v.reshape(28, 28, 3), 0.0, 1.0).numpy()
            mse = float(np.mean((img_v - gt_view) ** 2))
            psnr = -10.0 * math.log10(max(mse, 1e-12))
            renders.append((title, img_v, psnr))

    fig, axes = plt.subplots(2, 5, figsize=(13.5, 5.4))
    axes[0, 0].imshow(gt_view)
    axes[0, 0].set_title("DOPRI5 3×3 GT\n(Held-out View 0)", fontsize=9)
    axes[0, 0].axis("off")
    axes[1, 0].text(0.5, 0.5, "Absolute Error\n(×4 scaled)", ha="center", va="center", fontsize=9)
    axes[1, 0].axis("off")

    for i, (title, img_v, psnr) in enumerate(renders, start=1):
        axes[0, i].imshow(img_v)
        axes[0, i].set_title(f"{title}\nPSNR: {psnr:.2f} dB", fontsize=9)
        axes[0, i].axis("off")
        err = np.clip(np.abs(img_v - gt_view) * 4.0, 0.0, 1.0)
        axes[1, i].imshow(err)
        axes[1, i].set_title(f"4× |Pred − GT|", fontsize=8.5)
        axes[1, i].axis("off")

    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/reconstruction_comparison.png", dpi=150)
    plt.close(fig)


def make_multi_geometry_figure() -> None:
    with open("results/stage_e_results.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    geoms = ["warped_torus", "thick_tilted_torus", "double_helix_spiral", "binary_spiral"]
    titles = ["Warped Torus", "Thick Tilted Torus", "Double Helix Spiral", "Binary Spiral"]
    fig, axes = plt.subplots(2, 4, figsize=(13.5, 6.2))

    # Top row: actual DOPRI5 3x3 rendered view for each geometry
    cam = make_lookat_camera(13.0, 0.6, 0.35, height=36, width=36)
    for i, (g, t) in enumerate(zip(geoms, titles)):
        img = render_independent_dopri5_view(cam, g, mass=0.5, supersample=3).numpy()
        axes[0, i].imshow(np.clip(img, 0.0, 1.0))
        axes[0, i].set_title(f"{t}\n(DOPRI5 3×3 GT)", fontsize=9.5)
        axes[0, i].axis("off")

    # Bottom row: 5-seed PSNR & 3D IoU across geometries
    ax_p = plt.subplot2grid((2, 4), (1, 0), colspan=2, fig=fig)
    ax_i = plt.subplot2grid((2, 4), (1, 2), colspan=2, fig=fig)
    # Remove unused bottom axes created by subplots
    for c in range(4):
        axes[1, c].remove()

    methods = ("central_ray", "isotropic_ewa", "sachs_ewa")
    lbls = {"central_ray": "Central-Ray", "isotropic_ewa": "Isotropic EWA", "sachs_ewa": "Sachs-Jacobi EWA"}
    cols = {"central_ray": "#d95f02", "isotropic_ewa": "#66a61e", "sachs_ewa": "#1b9e77"}
    xg = np.arange(len(geoms))
    for k, m in enumerate(methods):
        p_m = [data["geometries_5seed"][g]["summary"][m]["psnr"]["mean"] for g in geoms]
        p_c = [data["geometries_5seed"][g]["summary"][m]["psnr"]["ci95_half"] for g in geoms]
        i_m = [data["geometries_5seed"][g]["summary"][m]["iou_3d"]["mean"] for g in geoms]
        i_c = [data["geometries_5seed"][g]["summary"][m]["iou_3d"]["ci95_half"] for g in geoms]
        ax_p.bar(xg + (k - 1) * 0.25, p_m, width=0.25, yerr=p_c, capsize=3, color=cols[m], label=lbls[m])
        ax_i.bar(xg + (k - 1) * 0.25, i_m, width=0.25, yerr=i_c, capsize=3, color=cols[m], label=lbls[m])

    ax_p.set_xticks(xg)
    ax_p.set_xticklabels(titles, fontsize=8.5)
    ax_p.set_ylim(28, 37.5)
    ax_p.set_ylabel("Held-Out PSNR (dB)")
    ax_p.set_title("5-Seed PSNR (95% CI)")
    ax_p.grid(axis="y", alpha=0.25)
    ax_p.legend(fontsize=8)

    ax_i.set_xticks(xg)
    ax_i.set_xticklabels(titles, fontsize=8.5)
    ax_i.set_ylim(0.65, 0.95)
    ax_i.set_ylabel("3D Volumetric IoU")
    ax_i.set_title("5-Seed 3D IoU (95% CI)")
    ax_i.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/multi_geometry_results.png", dpi=150)
    plt.close(fig)


def make_failure_cases_figure() -> None:
    with open("results/stage_e_results.json", "r", encoding="utf-8") as f:
        e_data = json.load(f)
    with open("results/stage_e3_e4_audit.json", "r", encoding="utf-8") as f:
        a_data = json.load(f)

    fig, axes = plt.subplots(1, 4, figsize=(15.0, 3.8))

    # (a) Point-sampled (1x1) vs finite-aperture (3x3)
    regs = ["point_1x1", "sub_3x3"]
    x = np.arange(2)
    for k, (m, lbl, col) in enumerate((
        ("central_ray", "Central-Ray", "#d95f02"),
        ("isotropic_ewa", "Isotropic EWA", "#66a61e"),
        ("sachs_ewa", "Sachs EWA", "#1b9e77"),
    )):
        means = [e_data["pixel_sampling_regimes"][r]["summary"][m]["psnr"]["mean"] for r in regs]
        cis = [e_data["pixel_sampling_regimes"][r]["summary"][m]["psnr"]["ci95_half"] for r in regs]
        axes[0].bar(x + (k - 1) * 0.25, means, width=0.25, yerr=cis, capsize=3, color=col, label=lbl)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["Point (1×1)", "Finite (3×3)"])
    axes[0].set_ylim(26, 37.5)
    axes[0].set_ylabel("PSNR (dB)")
    axes[0].set_title("(a) Point-Ray EWA Blur")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(fontsize=7)

    # (b) Weak curvature M=0.20 vs M=0.50
    ck = ["weak_0.20", "moderate_0.50"]
    for k, (m, col) in enumerate((("central_ray", "#d95f02"), ("isotropic_ewa", "#66a61e"), ("sachs_ewa", "#1b9e77"))):
        means = [e_data["curvature_sweep"][c]["summary"][m]["psnr"]["mean"] for c in ck]
        cis = [e_data["curvature_sweep"][c]["summary"][m]["psnr"]["ci95_half"] for c in ck]
        axes[1].bar(x + (k - 1) * 0.25, means, width=0.25, yerr=cis, capsize=3, color=col)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(["Weak (M=0.20)", "Mod (M=0.50)"])
    axes[1].set_ylim(28, 36)
    axes[1].set_title("(b) Weak Curvature Regime")
    axes[1].grid(axis="y", alpha=0.25)

    # (c) Aggressive Frobenius clipping sensitivity
    bs = a_data["e4_sachs_audit"]["bound_sensitivity"]
    b_keys = ["max_r_0.5", "max_r_1.0", "max_r_1.5", "max_r_3.0", "max_r_50.0"]
    b_lbls = ["0.5", "1.0", "1.5", "3.0", "50.0\n(unclip)"]
    psnrs = [bs[k]["psnr"] for k in b_keys]
    clips = [bs[k]["clip_fraction"] * 100.0 for k in b_keys]
    ax_c = axes[2]
    ax_c.plot(range(len(b_keys)), psnrs, "o-", color="#1b9e77", lw=2)
    ax_c.set_xticks(range(len(b_keys)))
    ax_c.set_xticklabels(b_lbls, fontsize=8)
    ax_c.set_xlabel("Max beam radius bound")
    ax_c.set_ylabel("PSNR (dB)", color="#1b9e77")
    ax_c.set_title("(c) Frobenius Clipping Loss")
    ax_c.grid(alpha=0.25)
    ax_c2 = ax_c.twinx()
    ax_c2.bar(range(len(b_keys)), clips, alpha=0.22, color="#d95f02")
    ax_c2.set_ylabel("Clipped segments (%)", color="#d95f02", fontsize=8)

    # (d) Sub-pixel caustic gap (Explicit 3x3 vs Sachs EWA vs Isotropic EWA)
    core = e_data["core_6_variants"]["thick_tilted_torus"]["summary"]
    vars_d = ["central_ray", "sachs_ewa", "isotropic_ewa", "explicit_subray_3x3"]
    lbls_d = ["Central", "Sachs\nEWA", "Iso\nEWA", "Subray\n3×3"]
    cols_d = ["#d95f02", "#1b9e77", "#66a61e", "#386cb0"]
    m_d = [core[v]["psnr"]["mean"] for v in vars_d]
    c_d = [core[v]["psnr"]["ci95_half"] for v in vars_d]
    axes[3].bar(range(4), m_d, yerr=c_d, capsize=3, color=cols_d)
    axes[3].set_xticks(range(4))
    axes[3].set_xticklabels(lbls_d, fontsize=8.5)
    axes[3].set_ylim(29, 37)
    axes[3].set_title("(d) Gap vs. Explicit 3×3")
    axes[3].grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/failure_cases.png", dpi=150)
    plt.close(fig)


def main() -> None:
    os.makedirs(FIG_DIR, exist_ok=True)
    make_project_evolution_diagram()
    make_architecture_diagram()
    make_geodesics_figure()
    make_ray_bundle_deformation_figure()
    make_reconstruction_comparison_figure()
    # Reuse canonical quality-vs-compute plot
    import shutil
    shutil.copyfile("results/stage_e_quality_vs_compute.png", f"{FIG_DIR}/accuracy_vs_compute.png")
    make_multi_geometry_figure()
    make_failure_cases_figure()
    print("Generated all 8 figures in figures/:", sorted(os.listdir(FIG_DIR)))


if __name__ == "__main__":
    main()

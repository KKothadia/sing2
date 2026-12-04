"""Generate canonical Stage E tables, Quality-vs-Compute plots, and accurate
memory/cache footprint measurements directly from `results/stage_e_results.json`."""

from __future__ import annotations

import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from src.audit.isolated_variants import precompute_audit_cache
from src.data.synthetic import make_lookat_camera
from src.models.curved_ray_variants import precompute_subray_cache


LABELS = {
    "central_ray": "A: Central-Ray",
    "explicit_subray_3x3": "B: Subray 3x3",
    "explicit_subray_5x5": "C: Subray 5x5",
    "isotropic_ewa": "D: Isotropic EWA",
    "sachs_ewa": "E: Sachs-Jacobi EWA",
    "stage_c_local": "F: Stage C Local",
}
COLORS = {
    "central_ray": "#d95f02",
    "explicit_subray_3x3": "#386cb0",
    "explicit_subray_5x5": "#7570b3",
    "isotropic_ewa": "#66a61e",
    "sachs_ewa": "#1b9e77",
    "stage_c_local": "#a6761d",
}


def measure_cache_mb(cache: dict) -> float:
    total_bytes = 0
    for v in cache.values():
        if isinstance(v, torch.Tensor):
            total_bytes += v.numel() * v.element_size()
    return round(total_bytes / (1024.0 * 1024.0), 2)


def measure_tensor_footprints() -> dict[str, float]:
    """Measure exact precomputed ray-cache tensor memory (MB) for 10x(28x28) views."""
    cams = [make_lookat_camera(13.0, 0.6 * i, 0.3, height=28, width=28) for i in range(10)]
    c_var = precompute_audit_cache(cams, 0.5, num_steps=100, step_coeff=0.065)
    c_sub3 = precompute_subray_cache(cams, 0.5, grid_n=3, num_steps=100, step_coeff=0.065)
    c_sub5 = precompute_subray_cache(cams, 0.5, grid_n=5, num_steps=100, step_coeff=0.065)

    # Central ray only needs p0, p1, mid_alive, active
    central_bytes = sum(
        c_var[k].numel() * c_var[k].element_size()
        for k in ("p0", "p1", "mid_alive", "active")
    )
    return {
        "central_ray": round(central_bytes / (1024.0 * 1024.0), 2),
        "explicit_subray_3x3": measure_cache_mb(c_sub3),
        "explicit_subray_5x5": measure_cache_mb(c_sub5),
        "isotropic_ewa": measure_cache_mb(c_var),
        "sachs_ewa": measure_cache_mb(c_var),
        "stage_c_local": measure_cache_mb(c_var),
    }


def make_plots(data: dict) -> None:
    # 1. Quality-vs-Computation (Core 6 Variants on thick_tilted_torus, DOPRI5 3x3)
    core = data["core_6_variants"]["thick_tilted_torus"]["summary"]
    order = ("central_ray", "isotropic_ewa", "sachs_ewa", "explicit_subray_3x3", "explicit_subray_5x5", "stage_c_local")

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    for var in order:
        s = core[var]
        t_mean = s["train_sec"]["mean"]
        axes[0].errorbar(
            t_mean, s["psnr"]["mean"], yerr=s["psnr"]["ci95_half"],
            fmt="o", markersize=8, capsize=4, color=COLORS[var], label=LABELS[var]
        )
        axes[1].errorbar(
            t_mean, s["iou_3d"]["mean"], yerr=s["iou_3d"]["ci95_half"],
            fmt="o", markersize=8, capsize=4, color=COLORS[var], label=LABELS[var]
        )

    axes[0].set_xscale("log")
    axes[1].set_xscale("log")
    axes[0].set_xlabel("Training Time per Seed (s, log scale)")
    axes[1].set_xlabel("Training Time per Seed (s, log scale)")
    axes[0].set_ylabel("Held-Out PSNR (dB)")
    axes[1].set_ylabel("3D Volumetric IoU")
    axes[0].set_title("Quality vs. Compute: Held-Out PSNR (95% CI)")
    axes[1].set_title("Quality vs. Compute: 3D IoU (95% CI)")
    axes[0].grid(True, which="both", alpha=0.25)
    axes[1].grid(True, which="both", alpha=0.25)
    axes[1].legend(fontsize=8, loc="lower right")
    plt.tight_layout()
    plt.savefig("results/stage_e_quality_vs_compute.png", dpi=150)
    plt.close(fig)

    # 2. Multi-Geometry + Pixel-Sampling + Sweeps
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 7.8))

    # Panel A: 4 Geometries (central_ray, isotropic_ewa, sachs_ewa)
    geoms = ["warped_torus", "thick_tilted_torus", "double_helix_spiral", "binary_spiral"]
    glabels = ["Warped\nTorus", "Tilted\nTorus", "Double\nHelix", "Binary\nSpiral"]
    xg = list(range(len(geoms)))
    for i, m in enumerate(("central_ray", "isotropic_ewa", "sachs_ewa")):
        means = [data["geometries_5seed"][g]["summary"][m]["psnr"]["mean"] for g in geoms]
        cis = [data["geometries_5seed"][g]["summary"][m]["psnr"]["ci95_half"] for g in geoms]
        axes[0, 0].bar([x + (i - 1) * 0.25 for x in xg], means, width=0.25, yerr=cis, capsize=3, color=COLORS[m], label=LABELS[m])
    axes[0, 0].set_xticks(xg)
    axes[0, 0].set_xticklabels(glabels, fontsize=8)
    axes[0, 0].set_ylabel("PSNR (dB)")
    axes[0, 0].set_title("4 Geometries (DOPRI5 3x3, 5 seeds)")
    axes[0, 0].set_ylim(28, 38)
    axes[0, 0].grid(axis="y", alpha=0.25)
    axes[0, 0].legend(fontsize=7.5)

    # Panel B: Pixel Sampling Regimes (1x1, 3x3, 5x5)
    regs = ["point_1x1", "sub_3x3", "sub_5x5"]
    rlabels = ["Point (1x1)", "Sub 3x3", "Sub 5x5"]
    xr = list(range(len(regs)))
    for m in ("central_ray", "isotropic_ewa", "sachs_ewa"):
        means = [data["pixel_sampling_regimes"][r]["summary"][m]["psnr"]["mean"] for r in regs]
        cis = [data["pixel_sampling_regimes"][r]["summary"][m]["psnr"]["ci95_half"] for r in regs]
        axes[0, 1].errorbar(xr, means, yerr=cis, marker="o", capsize=3, color=COLORS[m], label=LABELS[m])
    axes[0, 1].set_xticks(xr)
    axes[0, 1].set_xticklabels(rlabels, fontsize=8.5)
    axes[0, 1].set_ylabel("PSNR (dB)")
    axes[0, 1].set_title("Pixel Sampling Regime (5 seeds)")
    axes[0, 1].grid(alpha=0.25)

    # Panel C: Resolution Sweep
    ress = ["36x36", "64x64"]
    xrs = [0, 1]
    for m in ("central_ray", "isotropic_ewa", "sachs_ewa"):
        means = [data["resolution_sweep"][r]["summary"][m]["psnr"]["mean"] for r in ress]
        cis = [data["resolution_sweep"][r]["summary"][m]["psnr"]["ci95_half"] for r in ress]
        axes[0, 2].errorbar(xrs, means, yerr=cis, marker="o", capsize=3, color=COLORS[m], label=LABELS[m])
    axes[0, 2].set_xticks(xrs)
    axes[0, 2].set_xticklabels(["36x36", "64x64"])
    axes[0, 2].set_ylabel("PSNR (dB)")
    axes[0, 2].set_title("Resolution Sweep (DOPRI5 3x3)")
    axes[0, 2].grid(alpha=0.25)

    # Panel D: View Sparsity
    vkeys = ["6_views", "10_views", "20_views", "40_views"]
    xv = list(range(len(vkeys)))
    for m in ("central_ray", "isotropic_ewa", "sachs_ewa"):
        means = [data["view_sweep"][k]["summary"][m]["psnr"]["mean"] for k in vkeys]
        cis = [data["view_sweep"][k]["summary"][m]["psnr"]["ci95_half"] for k in vkeys]
        axes[1, 0].errorbar(xv, means, yerr=cis, marker="o", capsize=3, color=COLORS[m], label=LABELS[m])
    axes[1, 0].set_xticks(xv)
    axes[1, 0].set_xticklabels(["6", "10", "20", "40"])
    axes[1, 0].set_xlabel("Training Views")
    axes[1, 0].set_ylabel("PSNR (dB)")
    axes[1, 0].set_title("View Sparsity (DOPRI5 3x3)")
    axes[1, 0].grid(alpha=0.25)

    # Panel E: Curvature Strength
    ckeys = ["weak_0.20", "moderate_0.50", "strong_0.85"]
    xc = [0, 1, 2]
    for m in ("central_ray", "isotropic_ewa", "sachs_ewa"):
        means = [data["curvature_sweep"][k]["summary"][m]["psnr"]["mean"] for k in ckeys]
        cis = [data["curvature_sweep"][k]["summary"][m]["psnr"]["ci95_half"] for k in ckeys]
        axes[1, 1].errorbar(xc, means, yerr=cis, marker="o", capsize=3, color=COLORS[m], label=LABELS[m])
    axes[1, 1].set_xticks(xc)
    axes[1, 1].set_xticklabels(["0.20 (Weak)", "0.50 (Mod)", "0.85 (Strong)"], fontsize=8)
    axes[1, 1].set_xlabel("Black-Hole Mass M")
    axes[1, 1].set_ylabel("PSNR (dB)")
    axes[1, 1].set_title("Curvature Strength (DOPRI5 3x3)")
    axes[1, 1].grid(alpha=0.25)

    # Panel F: Noise Robustness
    nkeys = ["clean_0.00", "moderate_0.02", "high_0.05"]
    xn = [0, 1, 2]
    for m in ("central_ray", "isotropic_ewa", "sachs_ewa"):
        means = [data["noise_sweep"][k]["summary"][m]["psnr"]["mean"] for k in nkeys]
        cis = [data["noise_sweep"][k]["summary"][m]["psnr"]["ci95_half"] for k in nkeys]
        axes[1, 2].errorbar(xn, means, yerr=cis, marker="o", capsize=3, color=COLORS[m], label=LABELS[m])
    axes[1, 2].set_xticks(xn)
    axes[1, 2].set_xticklabels(["0.00", "0.02", "0.05"])
    axes[1, 2].set_xlabel("Gaussian RGB Noise Std")
    axes[1, 2].set_ylabel("PSNR (dB)")
    axes[1, 2].set_title("Observation Noise Robustness")
    axes[1, 2].grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig("results/stage_e_geometries_and_sweeps.png", dpi=150)
    plt.close(fig)


def print_canonical_tables(data: dict) -> None:
    """Print canonical Markdown-ready rows directly from stage_e_results.json."""
    print("\n=== CANONICAL CORE 6-VARIANT TABLE (thick_tilted_torus, DOPRI5 3x3, n=5) ===")
    cache_mb = data.get("tensor_cache_mb_10views_28x28", {})
    core = data["core_6_variants"]["thick_tilted_torus"]["summary"]
    for var, s in core.items():
        d_psnr = s.get("psnr_paired_diff", {})
        d_iou = s.get("iou_3d_paired_diff", {})
        dp_str = f"{d_psnr['mean']:+.2f}±{d_psnr['ci95_half']:.2f} ({'sig' if d_psnr['significant_95'] else 'n.s.'})" if d_psnr else "—"
        di_str = f"{d_iou['mean']:+.4f}±{d_iou['ci95_half']:.4f} ({'sig' if d_iou['significant_95'] else 'n.s.'})" if d_iou else "—"
        print(
            f"| {LABELS[var]} | {int(s['geodesics_per_pixel']['mean'])} | "
            f"{s['psnr']['mean']:.2f} ± {s['psnr']['std']:.2f} [{s['psnr']['ci95_half']:.2f}] | "
            f"{s['ssim']['mean']:.4f} | {s['density_mse_3d']['mean']:.5f} | "
            f"{s['iou_3d']['mean']:.4f} ± {s['iou_3d']['std']:.4f} [{s['iou_3d']['ci95_half']:.4f}] | "
            f"{s['train_sec']['mean']:.1f}s | {s['render_ms_per_view']['mean']:.1f}ms | "
            f"{cache_mb.get(var, 0.0):.2f}MB | {dp_str} | {di_str} |"
        )


def main() -> None:
    with open("results/stage_e_results.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    cache_mb = measure_tensor_footprints()
    data["tensor_cache_mb_10views_28x28"] = cache_mb
    with open("results/stage_e_results.json", "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

    print("Exact Precomputed Ray-Cache Tensor Memory (MB, 10x28x28):", cache_mb)
    print_canonical_tables(data)
    make_plots(data)
    print("Saved results/stage_e_quality_vs_compute.png and results/stage_e_geometries_and_sweeps.png")


if __name__ == "__main__":
    main()

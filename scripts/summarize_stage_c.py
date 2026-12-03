"""Generate summary tables and plots from `results/stage_c_results.json`."""

from __future__ import annotations

import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


LABELS = {
    "straight": "Straight 3DGS",
    "neural_field": "Curved NeuralField",
    "curved_no_corr": "Curved 3DGS (No Corr)",
    "curved_aware": "Curved 3DGS (Ours)",
}
COLORS = {
    "straight": "#d95f02",
    "neural_field": "#7570b3",
    "curved_no_corr": "#66a61e",
    "curved_aware": "#1b9e77",
}
METHODS = ("straight", "neural_field", "curved_no_corr", "curved_aware")


def print_table(title: str, group: dict) -> None:
    print(f"\n=== {title} ===")
    for cond, data in group.items():
        print(f"Condition: {cond}")
        summ = data["summary"]
        for m in METHODS:
            s = summ[m]
            print(
                f"  {LABELS[m]:22s} | "
                f"PSNR: {s['psnr_mean']:.2f}±{s['psnr_std']:.2f} | "
                f"SSIM: {s['ssim_mean']:.4f}±{s['ssim_std']:.4f} | "
                f"MSE3D: {s['density_mse_3d_mean']:.5f} | "
                f"IoU3D: {s['iou_3d_mean']:.4f}±{s['iou_3d_std']:.4f} | "
                f"t: {s['train_sec_mean']:.1f}s"
            )


def plot_scaling(data: dict) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.5))
    sweeps = [
        ("Resolution (thick_tilted_torus)", "resolution_scaling", ["36x36", "64x64", "128x128"], ["36²", "64²", "128²"]),
        ("Train Views (double_helix)", "view_sparsity", ["6_views", "10_views", "20_views", "40_views"], ["6", "10", "20", "40"]),
        ("Curvature Mass M (thick_tilted)", "curvature_strength", ["weak_0.20", "moderate_0.50", "strong_0.85"], ["0.20", "0.50", "0.85"]),
        ("Noise Std (thick_tilted)", "noise_robustness", ["clean_0.00", "moderate_0.02", "high_0.05"], ["0.00", "0.02", "0.05"]),
    ]

    for col, (title, key, keys, xlabels) in enumerate(sweeps):
        group = data[key]
        xs = list(range(len(keys)))
        for row, (metric, ylabel) in enumerate((("psnr", "Held-out PSNR (dB)"), ("iou_3d", "3D Volumetric IoU"))):
            ax = axes[row, col]
            for m in METHODS:
                means = [group[k]["summary"][m][f"{metric}_mean"] for k in keys]
                stds = [group[k]["summary"][m][f"{metric}_std"] for k in keys]
                ax.errorbar(
                    xs, means, yerr=stds, marker="o", capsize=3,
                    label=LABELS[m], color=COLORS[m], linewidth=1.8
                )
            ax.set_xticks(xs)
            ax.set_xticklabels(xlabels)
            if row == 0:
                ax.set_title(title, fontsize=10)
            ax.set_ylabel(ylabel, fontsize=9)
            ax.grid(alpha=0.25)
            if col == 0 and row == 0:
                ax.legend(fontsize=7.5, loc="lower right")

    plt.tight_layout()
    plt.savefig("results/stage_c_scaling_sweeps.png", dpi=150)
    plt.close(fig)

    # Bar plot for main 5-seed held-out geometries
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    scenes = ["thick_tilted_torus", "double_helix_spiral", "binary_spiral"]
    slabels = ["Thick Tilted Torus", "Double Helix Spiral", "Binary Spiral"]
    x_base = list(range(len(scenes)))
    width = 0.19
    for row, (metric, ylabel) in enumerate((("psnr", "Held-out PSNR (dB)"), ("iou_3d", "3D Volumetric IoU"))):
        ax = axes[row]
        for i, m in enumerate(METHODS):
            means = [data["main_geometries"][sc]["summary"][m][f"{metric}_mean"] for sc in scenes]
            stds = [data["main_geometries"][sc]["summary"][m][f"{metric}_std"] for sc in scenes]
            xpos = [x + (i - 1.5) * width for x in x_base]
            ax.bar(xpos, means, width=width, yerr=stds, capsize=3, label=LABELS[m], color=COLORS[m], alpha=0.9)
        ax.set_xticks(x_base)
        ax.set_xticklabels(slabels, fontsize=9)
        ax.set_ylabel(ylabel)
        ax.set_title(f"5-Seed Held-Out Test Geometries ({ylabel})")
        ax.grid(axis="y", alpha=0.25)
        if row == 0:
            ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig("results/stage_c_main_geometries.png", dpi=150)
    plt.close(fig)


def main() -> None:
    with open("results/stage_c_results.json", "r", encoding="utf-8") as f:
        data = json.load(f)
    print_table("1. Held-Out Test Geometries (5 seeds, 64x64, 10 views)", data["main_geometries"])
    print_table("2. Image Resolution Scaling", data["resolution_scaling"])
    print_table("3. Training View Sparsity", data["view_sparsity"])
    print_table("4. Curvature Strength", data["curvature_strength"])
    print_table("5. Noise Robustness", data["noise_robustness"])
    plot_scaling(data)
    print("\nSaved results/stage_c_main_geometries.png and results/stage_c_scaling_sweeps.png")


if __name__ == "__main__":
    main()

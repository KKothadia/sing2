"""End-to-End Evaluation, Ablations & Stress-Test Suite (Phases 5, 6, 7)."""

from __future__ import annotations

import json
import os
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from src.baselines.neural_field import render_neural_field
from src.data.synthetic import build_synthetic_dataset, generate_camera_rays
from src.metrics import compute_3d_metrics, compute_psnr, compute_ssim
from src.models.gaussian_field import (
    render_gaussians_curved,
    render_gaussians_straight,
)
from src.train import (
    recover_mass_jointly,
    train_gaussian_model,
    train_neural_field_baseline,
)


@torch.no_grad()
def evaluate_model(
    model,
    dataset: dict,
    kind: str,  # "straight", "neural_field", "curved_no_corr", "curved_aware"
    num_steps: int = 56,
    step_coeff: float = 0.045,
) -> tuple[dict, torch.Tensor]:
    test_cams = dataset["test_cams"]
    test_imgs = dataset["test_imgs"]
    preds = []
    t0 = time.perf_counter()
    for cam in test_cams:
        o, d = generate_camera_rays(cam)
        if kind == "straight":
            img = render_gaussians_straight(model, o, d, num_steps=32)
        elif kind == "neural_field":
            img = render_neural_field(
                model, o, d, mass=dataset["mass"], num_steps=num_steps, step_coeff=step_coeff
            )
        elif kind == "curved_no_corr":
            img = render_gaussians_curved(
                model, o, d, num_steps=num_steps, step_coeff=step_coeff, use_curvature_correction=False
            )
        elif kind == "curved_aware":
            img = render_gaussians_curved(
                model, o, d, num_steps=num_steps, step_coeff=step_coeff, use_curvature_correction=True
            )
        else:
            raise ValueError(kind)
        preds.append(img.reshape(cam.height, cam.width, 3))
    render_ms = 1000.0 * (time.perf_counter() - t0) / len(test_cams)
    pred_stack = torch.clamp(torch.stack(preds, dim=0), 0.0, 1.0)

    psnr = compute_psnr(pred_stack, test_imgs)
    ssim = compute_ssim(pred_stack, test_imgs)

    # 3D volumetric evaluation
    grid_pts = dataset["grid_pts"]
    if kind == "neural_field":
        pred_sigma, _ = model(grid_pts.reshape(-1, 3))
        pred_sigma = pred_sigma.reshape(dataset["gt_sigma"].shape)
    else:
        pred_sigma, _ = model.eval_field(grid_pts)

    m3d = compute_3d_metrics(pred_sigma, dataset["gt_sigma"])
    return {
        "psnr": round(psnr, 3),
        "ssim": round(ssim, 4),
        "density_mse_3d": round(m3d["density_mse_3d"], 5),
        "iou_3d": round(m3d["iou_3d"], 4),
        "render_ms_per_view": round(render_ms, 1),
    }, pred_stack


def save_comparison_figure(
    gt_imgs: torch.Tensor,
    preds_dict: dict[str, torch.Tensor],
    out_path: str,
    view_idx: int = 0,
) -> None:
    cols = 1 + len(preds_dict)
    fig, axes = plt.subplots(1, cols, figsize=(3.2 * cols, 3.4))
    axes[0].imshow(gt_imgs[view_idx].numpy())
    axes[0].set_title("Ground Truth")
    axes[0].axis("off")
    for i, (name, stack) in enumerate(preds_dict.items(), start=1):
        axes[i].imshow(stack[view_idx].numpy())
        axes[i].set_title(name, fontsize=9)
        axes[i].axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    os.makedirs("results", exist_ok=True)
    results = {}

    print("=== 1. Building Primary Synthetic Dataset (warped_torus, 36x36, 10 train / 4 test) ===", flush=True)
    ds_torus = build_synthetic_dataset(
        scene_name="warped_torus", mass=0.5, n_train=10, n_test=4, height=36, width=36
    )

    preds_vis = {}

    print("Training Baseline 1: Straight-Ray 3DGS...", flush=True)
    m_straight, t_straight = train_gaussian_model(
        ds_torus, num_gaussians=128, batch_rays=512, mode="straight", iters=160
    )
    res_s, p_s = evaluate_model(m_straight, ds_torus, "straight")
    res_s["train_sec"] = round(t_straight, 2)
    results["straight_3dgs"] = res_s
    preds_vis["Straight 3DGS"] = p_s
    print("  Straight 3DGS:", res_s, flush=True)

    print("Training Baseline 2: Curved-Ray Neural Field...", flush=True)
    m_nf, t_nf = train_neural_field_baseline(
        ds_torus, iters=200, batch_rays=512, num_steps=56, step_coeff=0.045
    )
    res_nf, p_nf = evaluate_model(m_nf, ds_torus, "neural_field", num_steps=56, step_coeff=0.045)
    res_nf["train_sec"] = round(t_nf, 2)
    results["curved_neural_field"] = res_nf
    preds_vis["Curved NeuralField"] = p_nf
    print("  Curved NeuralField:", res_nf, flush=True)

    print("Training Ablation A: Curved-Ray 3DGS (No Curvature Correction)...", flush=True)
    m_nc, t_nc = train_gaussian_model(
        ds_torus, num_gaussians=128, batch_rays=512, mode="curved_no_corr", iters=160, num_steps=56, step_coeff=0.045
    )
    res_nc, p_nc = evaluate_model(m_nc, ds_torus, "curved_no_corr", num_steps=56, step_coeff=0.045)
    res_nc["train_sec"] = round(t_nc, 2)
    results["curved_3dgs_no_corr"] = res_nc
    preds_vis["Curved 3DGS (No Corr)"] = p_nc
    print("  Curved 3DGS (No Corr):", res_nc, flush=True)

    print("Training Ours: Curvature-Aware Curved-Ray 3DGS...", flush=True)
    m_ca, t_ca = train_gaussian_model(
        ds_torus, num_gaussians=128, batch_rays=512, mode="curved_aware", iters=160, num_steps=56, step_coeff=0.045
    )
    res_ca, p_ca = evaluate_model(m_ca, ds_torus, "curved_aware", num_steps=56, step_coeff=0.045)
    res_ca["train_sec"] = round(t_ca, 2)
    results["curved_3dgs_aware"] = res_ca
    preds_vis["Curved 3DGS (Ours)"] = p_ca
    print("  Curved 3DGS (Ours):", res_ca, flush=True)

    save_comparison_figure(ds_torus["test_imgs"], preds_vis, "results/warped_torus_comparison.png", view_idx=0)

    print("\n=== 2. Coarse-Step Adaptive Event-Terminated Ablation (step_coeff=0.095 vs 0.045) ===", flush=True)
    m_nc_coarse, t_nc_c = train_gaussian_model(
        ds_torus, num_gaussians=128, batch_rays=512, mode="curved_no_corr", iters=160, num_steps=80, step_coeff=0.095
    )
    res_nc_c, _ = evaluate_model(m_nc_coarse, ds_torus, "curved_no_corr", num_steps=80, step_coeff=0.095)
    res_nc_c["train_sec"] = round(t_nc_c, 2)
    results["coarse_adaptive_no_corr"] = res_nc_c
    print("  Coarse Adaptive (No Corr):", res_nc_c, flush=True)

    m_ca_coarse, t_ca_c = train_gaussian_model(
        ds_torus, num_gaussians=128, batch_rays=512, mode="curved_aware", iters=160, num_steps=80, step_coeff=0.095
    )
    res_ca_c, _ = evaluate_model(m_ca_coarse, ds_torus, "curved_aware", num_steps=80, step_coeff=0.095)
    res_ca_c["train_sec"] = round(t_ca_c, 2)
    results["coarse_adaptive_aware"] = res_ca_c
    print("  Coarse Adaptive (Ours):", res_ca_c, flush=True)

    print("\n=== 3. Joint Physical Parameter Recovery (Mass M: init 0.35 -> GT 0.50) ===", flush=True)
    recovered_mass, t_mass = recover_mass_jointly(
        ds_torus, m_ca, init_mass=0.35, iters=40, batch_rays=192, num_steps=38, step_coeff=0.06
    )
    mass_rel_err = abs(recovered_mass - 0.50) / 0.50
    results["mass_recovery"] = {
        "gt_mass": 0.50,
        "init_mass": 0.35,
        "recovered_mass": round(recovered_mass, 4),
        "rel_error": round(mass_rel_err, 4),
        "elapsed_sec": round(t_mass, 2),
    }
    print("  Mass Recovery:", results["mass_recovery"], flush=True)

    print("\n=== 4. Sparse-View Multi-Scene Stress Test (binary_spiral, only 6 train views) ===", flush=True)
    ds_spiral = build_synthetic_dataset(
        scene_name="binary_spiral", mass=0.5, n_train=6, n_test=4, height=36, width=36
    )
    m_sp_s, _ = train_gaussian_model(ds_spiral, num_gaussians=128, batch_rays=512, mode="straight", iters=150)
    res_sp_s, p_sp_s = evaluate_model(m_sp_s, ds_spiral, "straight")
    m_sp_ca, t_sp_ca = train_gaussian_model(ds_spiral, num_gaussians=128, batch_rays=512, mode="curved_aware", iters=150)
    res_sp_ca, p_sp_ca = evaluate_model(m_sp_ca, ds_spiral, "curved_aware")
    res_sp_ca["train_sec"] = round(t_sp_ca, 2)
    results["spiral_sparse6_straight"] = res_sp_s
    results["spiral_sparse6_aware"] = res_sp_ca
    print("  Spiral Sparse-6 Straight:", res_sp_s, flush=True)
    print("  Spiral Sparse-6 Ours:", res_sp_ca, flush=True)

    save_comparison_figure(
        ds_spiral["test_imgs"],
        {"Straight 3DGS": p_sp_s, "Curved 3DGS (Ours)": p_sp_ca},
        "results/binary_spiral_sparse6.png",
        view_idx=0,
    )

    with open("results/benchmark_summary.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print("\nSaved results/benchmark_summary.json and comparison PNGs.")


if __name__ == "__main__":
    main()

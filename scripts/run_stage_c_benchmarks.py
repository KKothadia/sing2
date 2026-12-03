"""Stage C Comprehensive Benchmark Runner.

All hyperparameters were tuned strictly on the dev scene (`warped_torus`) and frozen
before evaluating on held-out test geometries (`thick_tilted_torus`, `double_helix_spiral`,
`binary_spiral`).

Results are saved incrementally to `results/stage_c_results.json`.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
import torch

from src.baselines.neural_field import render_neural_field
from src.data.synthetic import build_synthetic_dataset, generate_camera_rays
from src.metrics import compute_3d_metrics, compute_psnr, compute_ssim
from src.models.gaussian_field import (
    render_gaussians_curved,
    render_gaussians_straight,
)
from src.train import (
    _precompute_curved_rays,
    _precompute_straight_rays,
    train_gaussian_model,
    train_neural_field_baseline,
)

RESULTS_PATH = "results/stage_c_results.json"
METHODS = ("straight", "neural_field", "curved_no_corr", "curved_aware")

# Frozen dev-tuned hyperparameters
GS_CFG = dict(num_gaussians=96, iters=180, batch_rays=256, lr=0.035)
NF_CFG = dict(iters=450, batch_rays=512, lr=4e-3, num_freqs=8, hidden_dim=96)
RAY_CFG = dict(num_steps=100, step_coeff=0.065)


@torch.no_grad()
def evaluate_model_chunked(
    model,
    dataset: dict,
    kind: str,
    num_steps: int = RAY_CFG["num_steps"],
    step_coeff: float = RAY_CFG["step_coeff"],
    ray_chunk: int = 2048,
) -> dict:
    """Evaluate 2D held-out PSNR/SSIM and 3D density MSE/IoU with bounded memory."""
    test_cams = dataset["test_cams"]
    test_imgs = dataset["test_imgs"]
    preds = []
    t0 = time.perf_counter()

    for cam in test_cams:
        o, d = generate_camera_rays(cam)
        out_chunks = []
        for start in range(0, o.shape[0], ray_chunk):
            oc = o[start : start + ray_chunk]
            dc = d[start : start + ray_chunk]
            if kind == "straight":
                img_c = render_gaussians_straight(model, oc, dc, num_steps=32)
            elif kind == "neural_field":
                img_c = render_neural_field(
                    model, oc, dc, mass=dataset["mass"], num_steps=num_steps, step_coeff=step_coeff
                )
            elif kind == "curved_no_corr":
                img_c = render_gaussians_curved(
                    model, oc, dc, num_steps=num_steps, step_coeff=step_coeff, use_curvature_correction=False
                )
            elif kind == "curved_aware":
                img_c = render_gaussians_curved(
                    model, oc, dc, num_steps=num_steps, step_coeff=step_coeff, use_curvature_correction=True
                )
            else:
                raise ValueError(kind)
            out_chunks.append(img_c)
        img = torch.cat(out_chunks, dim=0).reshape(cam.height, cam.width, 3)
        preds.append(img)

    render_ms = 1000.0 * (time.perf_counter() - t0) / len(test_cams)
    pred_stack = torch.clamp(torch.stack(preds, dim=0), 0.0, 1.0)
    psnr = compute_psnr(pred_stack, test_imgs)
    ssim = compute_ssim(pred_stack, test_imgs)

    grid_pts = dataset["grid_pts"]
    if kind == "neural_field":
        pred_sigma, _ = model(grid_pts.reshape(-1, 3))
        pred_sigma = pred_sigma.reshape(dataset["gt_sigma"].shape)
    else:
        pred_sigma, _ = model.eval_field(grid_pts)

    m3d = compute_3d_metrics(pred_sigma, dataset["gt_sigma"])
    return {
        "psnr": round(psnr, 4),
        "ssim": round(ssim, 5),
        "density_mse_3d": round(m3d["density_mse_3d"], 6),
        "iou_3d": round(m3d["iou_3d"], 4),
        "render_ms_per_view": round(render_ms, 1),
    }


def run_condition(
    dataset: dict,
    seeds: list[int],
    tag: str,
    num_steps: int = RAY_CFG["num_steps"],
    step_coeff: float = RAY_CFG["step_coeff"],
) -> dict:
    """Train and evaluate all 4 methods across `seeds` on a given dataset."""
    out = {"per_seed": {}, "summary": {}}
    straight_cache = _precompute_straight_rays(dataset["train_cams"], num_steps=32)
    curved_cache = _precompute_curved_rays(
        dataset["train_cams"], dataset["mass"], num_steps, step_coeff
    )

    for method in METHODS:
        seed_metrics = []
        for s in seeds:
            if method == "neural_field":
                model, train_s = train_neural_field_baseline(
                    dataset,
                    **NF_CFG,
                    num_steps=num_steps,
                    step_coeff=step_coeff,
                    seed=s,
                    precomputed_cache=curved_cache,
                )
            else:
                c_use = straight_cache if method == "straight" else curved_cache
                model, train_s = train_gaussian_model(
                    dataset,
                    **GS_CFG,
                    mode=method,
                    num_steps=num_steps,
                    step_coeff=step_coeff,
                    seed=s,
                    precomputed_cache=c_use,
                )
            metrics = evaluate_model_chunked(
                model, dataset, method, num_steps=num_steps, step_coeff=step_coeff
            )
            metrics["train_sec"] = round(train_s, 2)
            metrics["seed"] = s
            seed_metrics.append(metrics)
            print(
                f"  [{tag}] {method:14s} seed={s}: "
                f"PSNR={metrics['psnr']:.2f} SSIM={metrics['ssim']:.4f} "
                f"IoU3D={metrics['iou_3d']:.4f} ({metrics['train_sec']:.1f}s)",
                flush=True,
            )
        out["per_seed"][method] = seed_metrics
        agg = {}
        for k in ("psnr", "ssim", "density_mse_3d", "iou_3d", "train_sec"):
            vals = [m[k] for m in seed_metrics]
            agg[f"{k}_mean"] = round(statistics.mean(vals), 5)
            agg[f"{k}_std"] = round(statistics.stdev(vals) if len(vals) > 1 else 0.0, 5)
        out["summary"][method] = agg
    return out


def load_results() -> dict:
    if os.path.exists(RESULTS_PATH):
        with open(RESULTS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_results(data: dict) -> None:
    os.makedirs("results", exist_ok=True)
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--suite",
        choices=["all", "main", "resolution", "views", "curvature", "noise"],
        default="all",
    )
    args = parser.parse_args()
    all_res = load_results()
    seeds_5 = [0, 1, 2, 3, 4]
    seeds_3 = [0, 1, 2]

    if args.suite in ("all", "main"):
        print("\n=== Suite 1: Held-Out Multi-Geometry 5-Seed Evaluation (64x64, 10 train, M=0.5) ===", flush=True)
        main_res = all_res.get("main_geometries", {})
        for scene in ("thick_tilted_torus", "double_helix_spiral", "binary_spiral"):
            if scene in main_res:
                print(f"Skipping {scene} (already cached).", flush=True)
                continue
            ds = build_synthetic_dataset(
                scene_name=scene, mass=0.5, n_train=10, n_test=6, height=64, width=64
            )
            main_res[scene] = run_condition(ds, seeds_5, f"main/{scene}")
            all_res["main_geometries"] = main_res
            save_results(all_res)

    if args.suite in ("all", "resolution"):
        print("\n=== Suite 2: Image Resolution Scaling (36^2, 64^2, 128^2 on thick_tilted_torus) ===", flush=True)
        res_out = all_res.get("resolution_scaling", {})
        for res in (36, 64, 128):
            key = f"{res}x{res}"
            if key in res_out:
                continue
            if res == 64 and "thick_tilted_torus" in all_res.get("main_geometries", {}):
                res_out[key] = all_res["main_geometries"]["thick_tilted_torus"]
            else:
                ds = build_synthetic_dataset(
                    scene_name="thick_tilted_torus", mass=0.5, n_train=10, n_test=6, height=res, width=res
                )
                res_out[key] = run_condition(
                    ds, seeds_5 if res == 36 else seeds_3, f"res/{key}"
                )
            all_res["resolution_scaling"] = res_out
            save_results(all_res)

    if args.suite in ("all", "views"):
        print("\n=== Suite 3: Training View Sparsity (6, 10, 20, 40 on double_helix_spiral, 64x64) ===", flush=True)
        views_out = all_res.get("view_sparsity", {})
        for nv in (6, 10, 20, 40):
            key = f"{nv}_views"
            if key in views_out:
                continue
            if nv == 10 and "double_helix_spiral" in all_res.get("main_geometries", {}):
                views_out[key] = all_res["main_geometries"]["double_helix_spiral"]
            else:
                ds = build_synthetic_dataset(
                    scene_name="double_helix_spiral", mass=0.5, n_train=nv, n_test=6, height=64, width=64
                )
                views_out[key] = run_condition(ds, seeds_5 if nv == 6 else seeds_3, f"views/{nv}")
            all_res["view_sparsity"] = views_out
            save_results(all_res)

    if args.suite in ("all", "curvature"):
        print("\n=== Suite 4: Curvature Strength (Weak M=0.20, Moderate M=0.50, Strong M=0.85) ===", flush=True)
        curv_out = all_res.get("curvature_strength", {})
        for label, mass in (("weak_0.20", 0.20), ("moderate_0.50", 0.50), ("strong_0.85", 0.85)):
            if label in curv_out:
                continue
            if label == "moderate_0.50" and "thick_tilted_torus" in all_res.get("main_geometries", {}):
                curv_out[label] = all_res["main_geometries"]["thick_tilted_torus"]
            else:
                ds = build_synthetic_dataset(
                    scene_name="thick_tilted_torus", mass=mass, n_train=10, n_test=6, height=64, width=64
                )
                curv_out[label] = run_condition(
                    ds, seeds_3, f"curv/{label}", num_steps=130 if mass > 0.7 else 100
                )
            all_res["curvature_strength"] = curv_out
            save_results(all_res)

    if args.suite in ("all", "noise"):
        print("\n=== Suite 5: Observation Noise Robustness (Clean 0.0, Moderate 0.02, Higher 0.05) ===", flush=True)
        noise_out = all_res.get("noise_robustness", {})
        for label, nstd in (("clean_0.00", 0.0), ("moderate_0.02", 0.02), ("high_0.05", 0.05)):
            if label in noise_out:
                continue
            if label == "clean_0.00" and "thick_tilted_torus" in all_res.get("main_geometries", {}):
                noise_out[label] = all_res["main_geometries"]["thick_tilted_torus"]
            else:
                ds = build_synthetic_dataset(
                    scene_name="thick_tilted_torus",
                    mass=0.5,
                    n_train=10,
                    n_test=6,
                    height=64,
                    width=64,
                    noise_std=nstd,
                )
                noise_out[label] = run_condition(ds, seeds_3, f"noise/{label}")
            all_res["noise_robustness"] = noise_out
            save_results(all_res)

    print(f"\nStage C suite `{args.suite}` complete. Saved to {RESULTS_PATH}.", flush=True)


if __name__ == "__main__":
    main()

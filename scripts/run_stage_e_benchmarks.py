"""Stage E Comprehensive Benchmark & Efficiency Suite (Tasks E5, E6, E7).

Evaluates Variants A–F on independent DOPRI5 ground-truth datasets with
paired random seeds, 95% Student's t confidence intervals, and full compute
profiling (geodesics/pixel, variational overhead, runtime, peak memory).

Results are saved incrementally to `results/stage_e_results.json`.
"""

from __future__ import annotations

import json
import math
import os
import time
import numpy as np
import torch

from src.audit.independent_gt import build_independent_dopri5_dataset
from src.audit.isolated_variants import precompute_audit_cache
from src.models.curved_ray_variants import (
    precompute_subray_cache,
    train_and_eval_variant,
)

OUT_PATH = "results/stage_e_results.json"
T_CRIT_95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447}

CFG = dict(num_gaussians=96, iters=180, batch_pixels=192, lr=0.035)


def summarize_paired(per_seed: list[dict], baseline_ps: list[dict] | None) -> dict:
    n = len(per_seed)
    t_crit = T_CRIT_95.get(n - 1, 1.96)
    out = {"n_seeds": n}
    metrics = (
        "psnr",
        "ssim",
        "density_mse_3d",
        "iou_3d",
        "train_sec",
        "render_ms_per_view",
        "peak_mem_mb",
        "geodesics_per_pixel",
    )
    for k in metrics:
        vals = np.array([m[k] for m in per_seed], dtype=np.float64)
        mean_v = float(np.mean(vals))
        std_v = float(np.std(vals, ddof=1)) if n > 1 else 0.0
        ci_half = t_crit * std_v / math.sqrt(n)
        out[k] = {
            "mean": round(mean_v, 5),
            "std": round(std_v, 5),
            "ci95_half": round(ci_half, 5),
        }
        if baseline_ps is not None and k in ("psnr", "ssim", "density_mse_3d", "iou_3d", "train_sec"):
            diffs = np.array([m[k] - b[k] for m, b in zip(per_seed, baseline_ps)], dtype=np.float64)
            d_mean = float(np.mean(diffs))
            d_std = float(np.std(diffs, ddof=1)) if n > 1 else 0.0
            d_ci = t_crit * d_std / math.sqrt(n)
            t_stat = d_mean / (d_std / math.sqrt(n) + 1e-12) if d_std > 0 else 0.0
            out[f"{k}_paired_diff"] = {
                "mean": round(d_mean, 5),
                "std": round(d_std, 5),
                "ci95_half": round(d_ci, 5),
                "t_stat": round(t_stat, 3),
                "significant_95": bool(abs(d_mean) > d_ci and d_ci > 0.0),
            }
    return out


def load_json() -> dict:
    if os.path.exists(OUT_PATH):
        with open(OUT_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_json(data: dict) -> None:
    os.makedirs("results", exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def add_noise(ds: dict, noise_std: float, seed: int = 123) -> dict:
    if noise_std <= 0.0:
        return ds
    ds_n = dict(ds)
    gen = torch.Generator().manual_seed(seed)
    imgs = ds["train_imgs"]
    noise = torch.randn(imgs.shape, generator=gen, dtype=imgs.dtype) * noise_std
    ds_n["train_imgs"] = torch.clamp(imgs + noise, 0.0, 1.0)
    return ds_n


def run_block(
    ds: dict,
    variants: tuple[str, ...],
    seeds: list[int],
    tag: str,
    num_steps: int = 100,
    step_coeff: float = 0.065,
) -> dict:
    """Precompute caches once, then run all requested variants across paired seeds."""
    sigma_pix = math.radians(50.0) / float(ds["train_cams"][0].width) * 0.5

    t0 = time.perf_counter()
    tr_var = precompute_audit_cache(ds["train_cams"], ds["mass"], num_steps, step_coeff)
    t_var_pre = time.perf_counter() - t0
    te_var = precompute_audit_cache(ds["test_cams"], ds["mass"], num_steps, step_coeff)

    caches_tr = {
        "central_ray": tr_var,
        "isotropic_ewa": tr_var,
        "sachs_ewa": tr_var,
        "stage_c_local": tr_var,
    }
    caches_te = {
        "central_ray": te_var,
        "isotropic_ewa": te_var,
        "sachs_ewa": te_var,
        "stage_c_local": te_var,
    }
    pre_times = {
        "central_ray": 0.0,
        "isotropic_ewa": round(t_var_pre, 2),
        "sachs_ewa": round(t_var_pre, 2),
        "stage_c_local": round(t_var_pre, 2),
    }

    for g_name, g_n in (("explicit_subray_3x3", 3), ("explicit_subray_5x5", 5)):
        if g_name in variants:
            t_s = time.perf_counter()
            caches_tr[g_name] = precompute_subray_cache(
                ds["train_cams"], ds["mass"], g_n, num_steps, step_coeff
            )
            pre_times[g_name] = round(time.perf_counter() - t_s, 2)
            caches_te[g_name] = precompute_subray_cache(
                ds["test_cams"], ds["mass"], g_n, num_steps, step_coeff
            )

    res = {"precompute_sec": pre_times, "per_seed": {}, "summary": {}}
    base_ps = None
    for var in variants:
        ps = []
        for s in seeds:
            m = train_and_eval_variant(
                ds, caches_tr[var], caches_te[var], var, s, **CFG, sigma_pix_rad=sigma_pix
            )
            ps.append(m)
        if base_ps is None:
            base_ps = ps
        summ = summarize_paired(ps, None if var == variants[0] else base_ps)
        res["per_seed"][var] = ps
        res["summary"][var] = summ
        diff_s = ""
        if "psnr_paired_diff" in summ:
            pd = summ["psnr_paired_diff"]
            id_ = summ["iou_3d_paired_diff"]
            diff_s = f" | dPSNR={pd['mean']:+.2f}±{pd['ci95_half']:.2f} dIoU={id_['mean']:+.4f}±{id_['ci95_half']:.4f}"
        print(
            f"  [{tag}] {var:20s}: PSNR={summ['psnr']['mean']:.2f}±{summ['psnr']['ci95_half']:.2f} "
            f"IoU3D={summ['iou_3d']['mean']:.4f}±{summ['iou_3d']['ci95_half']:.4f} "
            f"t={summ['train_sec']['mean']:.1f}s mem={summ['peak_mem_mb']['mean']:.1f}MB{diff_s}",
            flush=True,
        )
    return res


def main() -> None:
    results = load_json()
    seeds_5 = [0, 1, 2, 3, 4]
    seeds_3 = [0, 1, 2]

    # ------------------------------------------------------------------
    # 1. Core 6-Variant Isolation (Variants A-F, 5 paired seeds, DOPRI5 3x3)
    # ------------------------------------------------------------------
    results.setdefault("core_6_variants", {})
    if "thick_tilted_torus" not in results["core_6_variants"]:
        print("\n=== 1. Core 6-Variant Isolation (thick_tilted_torus, 28x28, DOPRI5 3x3, 5 seeds) ===", flush=True)
        ds = build_independent_dopri5_dataset(
            "thick_tilted_torus", mass=0.5, n_train=10, n_test=4, height=28, width=28, supersample=3
        )
        results["core_6_variants"]["thick_tilted_torus"] = run_block(
            ds,
            ("central_ray", "explicit_subray_3x3", "explicit_subray_5x5", "isotropic_ewa", "sachs_ewa", "stage_c_local"),
            seeds_5,
            "core/thick_tilted_torus",
        )
        save_json(results)

    # ------------------------------------------------------------------
    # 2. Multi-Geometry Generalization (All 4 geometries, 5 paired seeds)
    # ------------------------------------------------------------------
    results.setdefault("geometries_5seed", {})
    for scene in ("warped_torus", "thick_tilted_torus", "double_helix_spiral", "binary_spiral"):
        if scene in results["geometries_5seed"]:
            continue
        if scene == "thick_tilted_torus" and "thick_tilted_torus" in results["core_6_variants"]:
            results["geometries_5seed"][scene] = results["core_6_variants"]["thick_tilted_torus"]
            save_json(results)
            continue
        print(f"\n=== 2. Multi-Geometry (DOPRI5 3x3, 28x28, 5 seeds): {scene} ===", flush=True)
        ds = build_independent_dopri5_dataset(
            scene, mass=0.5, n_train=10, n_test=4, height=28, width=28, supersample=3
        )
        # Include explicit_subray_3x3 on double_helix_spiral as well; omit on remaining 2 scenes to keep CPU runtime bounded
        vars_geom = (
            ("central_ray", "explicit_subray_3x3", "isotropic_ewa", "sachs_ewa")
            if scene == "double_helix_spiral"
            else ("central_ray", "isotropic_ewa", "sachs_ewa")
        )
        results["geometries_5seed"][scene] = run_block(
            ds,
            vars_geom,
            seeds_5,
            f"geom/{scene}",
        )
        save_json(results)

    # ------------------------------------------------------------------
    # 3. Pixel-Sampling Regimes (Point 1x1, 3x3, 5x5 on thick_tilted_torus)
    # ------------------------------------------------------------------
    results.setdefault("pixel_sampling_regimes", {})
    for ss_label, ss_n in (("point_1x1", 1), ("sub_3x3", 3), ("sub_5x5", 5)):
        if ss_label in results["pixel_sampling_regimes"]:
            continue
        if ss_label == "sub_3x3" and "thick_tilted_torus" in results["geometries_5seed"]:
            results["pixel_sampling_regimes"][ss_label] = results["geometries_5seed"]["thick_tilted_torus"]
            save_json(results)
            continue
        print(f"\n=== 3. Pixel-Sampling Regime: {ss_label} (28x28, 5 seeds) ===", flush=True)
        ds = build_independent_dopri5_dataset(
            "thick_tilted_torus", mass=0.5, n_train=10, n_test=4, height=28, width=28, supersample=ss_n
        )
        results["pixel_sampling_regimes"][ss_label] = run_block(
            ds,
            ("central_ray", "isotropic_ewa", "sachs_ewa"),
            seeds_5,
            f"sampling/{ss_label}",
        )
        save_json(results)

    # ------------------------------------------------------------------
    # 4. Controlled Sweeps on DOPRI5 3x3 (Resolution, Views, Curvature, Noise)
    # ------------------------------------------------------------------
    results.setdefault("resolution_sweep", {})
    for res_hw in (36, 64):
        k = f"{res_hw}x{res_hw}"
        if k in results["resolution_sweep"]:
            continue
        print(f"\n=== 4a. Resolution Sweep (DOPRI5 3x3): {k} ===", flush=True)
        ds = build_independent_dopri5_dataset(
            "thick_tilted_torus", mass=0.5, n_train=10, n_test=4, height=res_hw, width=res_hw, supersample=3
        )
        results["resolution_sweep"][k] = run_block(
            ds, ("central_ray", "isotropic_ewa", "sachs_ewa"), seeds_3, f"res/{k}"
        )
        save_json(results)

    results.setdefault("view_sweep", {})
    for nv in (6, 10, 20, 40):
        k = f"{nv}_views"
        if k in results["view_sweep"]:
            continue
        print(f"\n=== 4b. View Sparsity Sweep (DOPRI5 3x3, 28x28): {k} ===", flush=True)
        ds = build_independent_dopri5_dataset(
            "thick_tilted_torus", mass=0.5, n_train=nv, n_test=4, height=28, width=28, supersample=3
        )
        results["view_sweep"][k] = run_block(
            ds, ("central_ray", "isotropic_ewa", "sachs_ewa"), seeds_3, f"views/{nv}"
        )
        save_json(results)

    results.setdefault("curvature_sweep", {})
    for label, mass_v, ns in (("weak_0.20", 0.20, 90), ("moderate_0.50", 0.50, 100), ("strong_0.85", 0.85, 130)):
        if label in results["curvature_sweep"]:
            continue
        print(f"\n=== 4c. Curvature Sweep (DOPRI5 3x3, 28x28): {label} ===", flush=True)
        ds = build_independent_dopri5_dataset(
            "thick_tilted_torus", mass=mass_v, n_train=10, n_test=4, height=28, width=28, supersample=3
        )
        results["curvature_sweep"][label] = run_block(
            ds, ("central_ray", "isotropic_ewa", "sachs_ewa"), seeds_3, f"curv/{label}", num_steps=ns
        )
        save_json(results)

    results.setdefault("noise_sweep", {})
    ds_clean = build_independent_dopri5_dataset(
        "thick_tilted_torus", mass=0.5, n_train=10, n_test=4, height=28, width=28, supersample=3
    )
    for label, nstd in (("clean_0.00", 0.0), ("moderate_0.02", 0.02), ("high_0.05", 0.05)):
        if label in results["noise_sweep"]:
            continue
        print(f"\n=== 4d. Noise Sweep (DOPRI5 3x3, 28x28): {label} ===", flush=True)
        ds_n = add_noise(ds_clean, nstd)
        results["noise_sweep"][label] = run_block(
            ds_n, ("central_ray", "isotropic_ewa", "sachs_ewa"), seeds_3, f"noise/{label}"
        )
        save_json(results)

    print(f"\nStage E benchmarks complete. Saved to {OUT_PATH}.", flush=True)


if __name__ == "__main__":
    main()

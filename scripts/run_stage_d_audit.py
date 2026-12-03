"""Stage D Runner: Task 2 (Independent DOP853 GT & Model Mismatch),
Task 3 (Contribution Isolation), and Task 4 (Paired-Seed Statistics & 95% CIs)."""

from __future__ import annotations

import json
import math
import os
import time
import numpy as np
import torch

from src.audit.independent_gt import build_independent_dopri5_dataset
from src.audit.isolated_variants import precompute_audit_cache, train_and_eval_isolated
from src.data.synthetic import build_synthetic_dataset
from src.metrics import compute_psnr, compute_ssim


OUT_PATH = "results/stage_d_audit_results.json"

# Exact Student's t critical values for 95% two-sided CI (df = 1..10)
T_CRIT_95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}


def summarize_with_ci(per_seed: list[dict], baseline_per_seed: list[dict] | None = None) -> dict:
    """Compute mean, std, 95% CI, and paired-difference 95% CI against baseline."""
    n = len(per_seed)
    t_crit = T_CRIT_95.get(n - 1, 1.96)
    res = {}
    for k in ("psnr", "ssim", "density_mse_3d", "iou_3d", "train_sec"):
        vals = np.array([m[k] for m in per_seed], dtype=np.float64)
        mean_v = float(np.mean(vals))
        std_v = float(np.std(vals, ddof=1)) if n > 1 else 0.0
        ci_half = t_crit * std_v / math.sqrt(n)
        res[k] = {
            "mean": round(mean_v, 5),
            "std": round(std_v, 5),
            "ci95_half": round(ci_half, 5),
        }
        if baseline_per_seed is not None:
            diffs = np.array([m[k] - b[k] for m, b in zip(per_seed, baseline_per_seed)], dtype=np.float64)
            d_mean = float(np.mean(diffs))
            d_std = float(np.std(diffs, ddof=1)) if n > 1 else 0.0
            d_ci = t_crit * d_std / math.sqrt(n)
            t_stat = d_mean / (d_std / math.sqrt(n) + 1e-12) if d_std > 0 else 0.0
            res[f"{k}_paired_diff"] = {
                "mean": round(d_mean, 5),
                "std": round(d_std, 5),
                "ci95_half": round(d_ci, 5),
                "t_stat": round(t_stat, 3),
                "significant_95": bool(abs(d_mean) > d_ci and d_ci > 0.0),
            }
    return res


def save_json(data: dict) -> None:
    os.makedirs("results", exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def main() -> None:
    if os.path.exists(OUT_PATH):
        with open(OUT_PATH, "r", encoding="utf-8") as f:
            results = json.load(f)
    else:
        results = {}
    seeds = [0, 1, 2, 3, 4]  # 5 paired seeds

    if "task2_independent_gt" not in results:
        print("=== Task 2: Independent DOPRI5 Ground Truth & Model Mismatch (28x28) ===", flush=True)
        ds_rk4_24 = build_synthetic_dataset(
            "thick_tilted_torus", mass=0.5, n_train=10, n_test=4, height=28, width=28
        )
        t0 = time.perf_counter()
        ds_dop_pt = build_independent_dopri5_dataset(
            "thick_tilted_torus", mass=0.5, n_train=10, n_test=4, height=28, width=28,
            supersample=1, with_redshift=False
        )
        dop_gen_s = time.perf_counter() - t0
        ds_dop_ss = build_independent_dopri5_dataset(
            "thick_tilted_torus", mass=0.5, n_train=10, n_test=4, height=28, width=28,
            supersample=3, with_redshift=False
        )
        ds_dop_red = build_independent_dopri5_dataset(
            "thick_tilted_torus", mass=0.5, n_train=10, n_test=4, height=28, width=28,
            supersample=1, with_redshift=True
        )

        fwd_psnr_pt = compute_psnr(ds_rk4_24["test_imgs"], ds_dop_pt["test_imgs"])
        fwd_ssim_pt = compute_ssim(ds_rk4_24["test_imgs"], ds_dop_pt["test_imgs"])
        fwd_psnr_ss = compute_psnr(ds_rk4_24["test_imgs"], ds_dop_ss["test_imgs"])
        fwd_psnr_red = compute_psnr(ds_rk4_24["test_imgs"], ds_dop_red["test_imgs"])
        print(
            f"  Forward GT agreement: RK4 vs DOPRI5-point PSNR={fwd_psnr_pt:.2f}dB | "
            f"vs DOPRI5-3x3SS PSNR={fwd_psnr_ss:.2f}dB | vs DOPRI5-redshift PSNR={fwd_psnr_red:.2f}dB "
            f"(DOPRI5 gen {dop_gen_s:.1f}s)",
            flush=True,
        )

        tr_c_24 = precompute_audit_cache(ds_dop_pt["train_cams"], 0.5, num_steps=100, step_coeff=0.065)
        te_c_24 = precompute_audit_cache(ds_dop_pt["test_cams"], 0.5, num_steps=100, step_coeff=0.065)
        sigma_pix_24 = math.radians(50.0) / 28.0 * 0.5

        task2_res = {
            "forward_discrepancy": {
                "rk4_vs_dopri5_point_psnr": round(fwd_psnr_pt, 3),
                "rk4_vs_dopri5_point_ssim": round(fwd_ssim_pt, 5),
                "rk4_vs_dopri5_3x3ss_psnr": round(fwd_psnr_ss, 3),
                "rk4_vs_dopri5_redshift_psnr": round(fwd_psnr_red, 3),
            },
            "reconstructions": {},
        }
        for gt_label, ds_cur in (
            ("dopri5_point", ds_dop_pt),
            ("dopri5_3x3ss", ds_dop_ss),
            ("dopri5_redshift", ds_dop_red),
        ):
            task2_res["reconstructions"][gt_label] = {"per_seed": {}, "summary": {}}
            base_seeds = None
            for var in ("uncorrected_erf", "stage_c_full", "sachs_ewa_jacobi"):
                ps = [
                    train_and_eval_isolated(ds_cur, tr_c_24, te_c_24, var, s, sigma_pix_rad=sigma_pix_24)
                    for s in seeds
                ]
                if base_seeds is None:
                    base_seeds = ps
                summ = summarize_with_ci(ps, None if var == "uncorrected_erf" else base_seeds)
                task2_res["reconstructions"][gt_label]["per_seed"][var] = ps
                task2_res["reconstructions"][gt_label]["summary"][var] = summ
                print(
                    f"  [Task2/{gt_label}] {var:16s}: "
                    f"PSNR={summ['psnr']['mean']:.2f}±{summ['psnr']['ci95_half']:.2f} "
                    f"IoU3D={summ['iou_3d']['mean']:.4f}±{summ['iou_3d']['ci95_half']:.4f}",
                    flush=True,
                )
        results["task2_independent_gt"] = task2_res
        save_json(results)
    else:
        print("Skipping Task 2 (already cached).", flush=True)

    # ------------------------------------------------------------------
    # TASK 3 & 4: Contribution Isolation (5 Paired Seeds)
    # ------------------------------------------------------------------
    variants = (
        "uncorrected_erf",
        "uncorrected_gl2",
        "osculating_gl2",
        "osculating_gl3",
        "stage_c_no_det",
        "stage_c_full",
        "sachs_ewa_jacobi",
    )
    configs = [
        ("strong_M0.85_step0.065", 0.85, 130, 0.065),
        ("moderate_M0.50_coarse0.14", 0.50, 75, 0.14),
        ("strong_M0.85_coarse0.14", 0.85, 95, 0.14),
    ]
    results.setdefault("task3_isolation", {})
    sigma_pix_36 = math.radians(50.0) / 36.0 * 0.5

    for cfg_name, mass, n_steps, coeff in configs:
        if cfg_name in results["task3_isolation"]:
            print(f"Skipping {cfg_name} (already cached).", flush=True)
            continue
        print(f"\n=== Task 3/4 Isolation: {cfg_name} (36x36, thick_tilted_torus, 5 paired seeds) ===", flush=True)
        ds_cfg = build_synthetic_dataset(
            "thick_tilted_torus", mass=mass, n_train=10, n_test=4, height=36, width=36
        )
        tr_c = precompute_audit_cache(ds_cfg["train_cams"], mass, num_steps=n_steps, step_coeff=coeff)
        te_c = precompute_audit_cache(ds_cfg["test_cams"], mass, num_steps=n_steps, step_coeff=coeff)

        cfg_out = {"per_seed": {}, "summary": {}}
        base_ps = None
        for var in variants:
            ps = [
                train_and_eval_isolated(ds_cfg, tr_c, te_c, var, s, sigma_pix_rad=sigma_pix_36)
                for s in seeds
            ]
            if base_ps is None:
                base_ps = ps
            summ = summarize_with_ci(ps, None if var == "uncorrected_erf" else base_ps)
            cfg_out["per_seed"][var] = ps
            cfg_out["summary"][var] = summ
            diff_str = ""
            if "psnr_paired_diff" in summ:
                pd = summ["psnr_paired_diff"]
                id_ = summ["iou_3d_paired_diff"]
                diff_str = (
                    f" | dPSNR={pd['mean']:+.3f}±{pd['ci95_half']:.3f} "
                    f"dIoU={id_['mean']:+.4f}±{id_['ci95_half']:.4f}"
                )
            print(
                f"  [{cfg_name}] {var:16s}: "
                f"PSNR={summ['psnr']['mean']:.2f}±{summ['psnr']['ci95_half']:.2f} "
                f"IoU3D={summ['iou_3d']['mean']:.4f}±{summ['iou_3d']['ci95_half']:.4f}"
                f"{diff_str} ({summ['train_sec']['mean']:.1f}s)",
                flush=True,
            )
        results["task3_isolation"][cfg_name] = cfg_out
        save_json(results)

    print(f"\nStage D audit complete. Saved to {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()

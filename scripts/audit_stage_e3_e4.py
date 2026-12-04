"""Stage E Tasks E3 & E4 Audit Script:
- E3: Independent DOPRI5 tolerance convergence & 1x1/3x3/5x5 vs 7x7 pixel-footprint convergence.
- E4: Sachs-Jacobi Frobenius-norm bound trigger rate & reconstruction sensitivity,
      plus variational vs subray precomputation overhead.
"""

from __future__ import annotations

import json
import math
import os
import time
import torch

from src.audit.independent_gt import (
    build_independent_dopri5_dataset,
    render_independent_dopri5_view,
)
from src.audit.isolated_variants import precompute_audit_cache
from src.data.synthetic import make_lookat_camera
from src.metrics import compute_psnr, compute_ssim
from src.models.curved_ray_variants import (
    precompute_subray_cache,
    train_and_eval_variant,
)


def main() -> None:
    os.makedirs("results", exist_ok=True)
    out = {}

    # ------------------------------------------------------------------
    # E3: DOPRI5 Tolerance & Pixel-Footprint Convergence (24x24)
    # ------------------------------------------------------------------
    print("=== E3: DOPRI5 Tolerance & Pixel-Footprint Convergence (24x24) ===", flush=True)
    cam = make_lookat_camera(13.0, azimuth_rad=0.6, elevation_rad=0.35, height=24, width=24)

    ref_tol = render_independent_dopri5_view(
        cam, "thick_tilted_torus", mass=0.5, supersample=1, rtol=1e-8, atol=1e-10
    )
    tol_res = {}
    for rtol, atol in ((1e-4, 1e-6), (1e-6, 1e-8)):
        img = render_independent_dopri5_view(
            cam, "thick_tilted_torus", mass=0.5, supersample=1, rtol=rtol, atol=atol
        )
        tol_res[f"rtol_{rtol:.0e}"] = {
            "psnr_vs_1e-8": round(compute_psnr(img, ref_tol), 3),
            "ssim_vs_1e-8": round(compute_ssim(img, ref_tol), 6),
        }
    print("  Tolerance convergence vs (1e-8, 1e-10):", tol_res, flush=True)

    # Pixel-footprint convergence against 7x7 (49 rays/pixel) reference
    t0 = time.perf_counter()
    ref_7x7 = render_independent_dopri5_view(
        cam, "thick_tilted_torus", mass=0.5, supersample=7, rtol=1e-6, atol=1e-8
    )
    t_7x7 = time.perf_counter() - t0
    ss_res = {}
    for ss in (1, 3, 5):
        t_s = time.perf_counter()
        img_s = render_independent_dopri5_view(
            cam, "thick_tilted_torus", mass=0.5, supersample=ss, rtol=1e-6, atol=1e-8
        )
        ss_res[f"{ss}x{ss}"] = {
            "psnr_vs_7x7": round(compute_psnr(img_s, ref_7x7), 3),
            "ssim_vs_7x7": round(compute_ssim(img_s, ref_7x7), 6),
            "gen_sec": round(time.perf_counter() - t_s, 2),
        }
    ss_res["7x7_gen_sec"] = round(t_7x7, 2)
    print("  Pixel-footprint convergence vs 7x7:", ss_res, flush=True)
    out["e3_convergence"] = {"tolerance": tol_res, "supersampling": ss_res}

    # ------------------------------------------------------------------
    # E4: Sachs-Jacobi Frobenius Bound Sensitivity & Precompute Overhead
    # ------------------------------------------------------------------
    print("\n=== E4: Sachs-Jacobi Frobenius Bound Sensitivity & Overhead ===", flush=True)
    ds_3x3 = build_independent_dopri5_dataset(
        "thick_tilted_torus", mass=0.5, n_train=8, n_test=4, height=28, width=28, supersample=3
    )
    sigma_pix = math.radians(50.0) / 28.0 * 0.5

    t0 = time.perf_counter()
    tr_var = precompute_audit_cache(ds_3x3["train_cams"], 0.5, num_steps=100, step_coeff=0.065)
    t_var_pre = time.perf_counter() - t0
    te_var = precompute_audit_cache(ds_3x3["test_cams"], 0.5, num_steps=100, step_coeff=0.065)

    t0 = time.perf_counter()
    _ = precompute_subray_cache(ds_3x3["train_cams"], 0.5, grid_n=1, num_steps=100, step_coeff=0.065)
    t_sub1_pre = time.perf_counter() - t0

    t0 = time.perf_counter()
    _ = precompute_subray_cache(ds_3x3["train_cams"], 0.5, grid_n=3, num_steps=100, step_coeff=0.065)
    t_sub3_pre = time.perf_counter() - t0

    t0 = time.perf_counter()
    _ = precompute_subray_cache(ds_3x3["train_cams"], 0.5, grid_n=5, num_steps=100, step_coeff=0.065)
    t_sub5_pre = time.perf_counter() - t0

    # Measure clip fraction of D_mid on active segments across max_beam_radius values
    D_act = tr_var["D_mid"][tr_var["active"]]
    d_norms = torch.linalg.norm(D_act, dim=(-2, -1))
    bound_sens = {}
    for mbr in (0.5, 1.0, 1.5, 3.0, 50.0):
        max_d = mbr / sigma_pix
        clip_frac = float((d_norms > max_d).float().mean().item())
        res_m = train_and_eval_variant(
            ds_3x3, tr_var, te_var, "sachs_ewa", seed=0,
            sigma_pix_rad=sigma_pix, max_beam_radius=mbr
        )
        bound_sens[f"max_r_{mbr}"] = {
            "clip_fraction": round(clip_frac, 5),
            "psnr": res_m["psnr"],
            "ssim": res_m["ssim"],
            "iou_3d": res_m["iou_3d"],
        }
        print(f"  Bound max_beam_radius={mbr:4.1f}: clip={clip_frac:.4%}, PSNR={res_m['psnr']:.2f}, IoU3D={res_m['iou_3d']:.4f}", flush=True)

    out["e4_sachs_audit"] = {
        "precompute_sec": {
            "central_1x1": round(t_sub1_pre, 3),
            "variational_sachs": round(t_var_pre, 3),
            "subray_3x3": round(t_sub3_pre, 3),
            "subray_5x5": round(t_sub5_pre, 3),
        },
        "bound_sensitivity": bound_sens,
    }

    with open("results/stage_e3_e4_audit.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("\nSaved results/stage_e3_e4_audit.json", flush=True)


if __name__ == "__main__":
    main()

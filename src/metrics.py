"""2D & 3D Quantitative Evaluation Metrics (Phase 6)."""

from __future__ import annotations

import math
import torch
import torch.nn.functional as F


def compute_psnr(pred: torch.Tensor, target: torch.Tensor) -> float:
    mse = F.mse_loss(pred, target).item()
    if mse < 1e-12:
        return 100.0
    return -10.0 * math.log10(mse)


def compute_ssim(pred: torch.Tensor, target: torch.Tensor, window_size: int = 7) -> float:
    """Compute mean SSIM over [N, H, W, 3] or [H, W, 3] images."""
    if pred.ndim == 3:
        pred = pred.unsqueeze(0)
        target = target.unsqueeze(0)
    # [N, C, H, W]
    x = pred.permute(0, 3, 1, 2)
    y = target.permute(0, 3, 1, 2)
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    pad = window_size // 2

    mu_x = F.avg_pool2d(x, window_size, stride=1, padding=pad)
    mu_y = F.avg_pool2d(y, window_size, stride=1, padding=pad)
    sigma_x = F.avg_pool2d(x * x, window_size, stride=1, padding=pad) - mu_x * mu_x
    sigma_y = F.avg_pool2d(y * y, window_size, stride=1, padding=pad) - mu_y * mu_y
    sigma_xy = F.avg_pool2d(x * y, window_size, stride=1, padding=pad) - mu_x * mu_y

    num = (2.0 * mu_x * mu_y + c1) * (2.0 * sigma_xy + c2)
    den = (mu_x * mu_x + mu_y * mu_y + c1) * (sigma_x + sigma_y + c2)
    ssim_map = num / (den + 1e-8)
    return float(ssim_map.mean().item())


def compute_3d_metrics(
    pred_sigma: torch.Tensor, gt_sigma: torch.Tensor, thresh: float = 0.2
) -> dict[str, float]:
    """Compute 3D volumetric density MSE and occupancy IoU."""
    mse = float(F.mse_loss(pred_sigma, gt_sigma).item())
    pred_occ = pred_sigma > thresh
    gt_occ = gt_sigma > thresh
    inter = float((pred_occ & gt_occ).sum().item())
    union = float((pred_occ | gt_occ).sum().item())
    iou = inter / union if union > 0 else 1.0
    return {"density_mse_3d": mse, "iou_3d": iou}

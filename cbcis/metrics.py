from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F


def _to_bool_mask(x: torch.Tensor) -> torch.Tensor:
    if x.dtype != torch.bool:
        x = x > 0
    return x


def mask_iou(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-6) -> float:
    a = _to_bool_mask(a)
    b = _to_bool_mask(b)
    inter = (a & b).sum().item()
    union = (a | b).sum().item()
    return float(inter) / float(union + eps)


def binary_erosion(mask: torch.Tensor, radius_px: int) -> torch.Tensor:
    # mask: (H, W) float/bool in {0,1}. Uses min-pooling via max-pooling on inverted mask.
    if radius_px <= 0:
        return mask
    k = 2 * radius_px + 1
    x = mask.float()[None, None, :, :]
    eroded = 1.0 - F.max_pool2d(1.0 - x, kernel_size=k, stride=1, padding=radius_px)
    return (eroded[0, 0] > 0.5)


def binary_dilation(mask: torch.Tensor, radius_px: int) -> torch.Tensor:
    if radius_px <= 0:
        return mask
    k = 2 * radius_px + 1
    x = mask.float()[None, None, :, :]
    dil = F.max_pool2d(x, kernel_size=k, stride=1, padding=radius_px)
    return (dil[0, 0] > 0.5)


def boundary_map(mask: torch.Tensor, radius_px: int = 1) -> torch.Tensor:
    mask = _to_bool_mask(mask)
    er = binary_erosion(mask, radius_px=radius_px)
    bnd = mask & (~er)
    return bnd


def boundary_f1(
    pred_mask: torch.Tensor,
    gt_mask: torch.Tensor,
    *,
    boundary_radius_px: int = 1,
    tolerance_px: int = 1,
    eps: float = 1e-6,
) -> float:
    pb = boundary_map(pred_mask, radius_px=boundary_radius_px)
    gb = boundary_map(gt_mask, radius_px=boundary_radius_px)

    pb_d = binary_dilation(pb, radius_px=tolerance_px)
    gb_d = binary_dilation(gb, radius_px=tolerance_px)

    tp_p = (pb & gb_d).sum().item()
    tp_r = (gb & pb_d).sum().item()
    p = float(tp_p) / float(pb.sum().item() + eps)
    r = float(tp_r) / float(gb.sum().item() + eps)
    return float(2 * p * r / (p + r + eps))


def ece(scores: np.ndarray, targets: np.ndarray, *, bins: int = 10) -> float:
    scores = np.asarray(scores, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    assert scores.shape == targets.shape
    scores = np.clip(scores, 0.0, 1.0)

    edges = np.linspace(0.0, 1.0, bins + 1)
    ece_val = 0.0
    n = len(scores)
    if n == 0:
        return 0.0
    for i in range(bins):
        lo, hi = edges[i], edges[i + 1]
        m = (scores >= lo) & (scores < hi if i < bins - 1 else scores <= hi)
        if not np.any(m):
            continue
        conf = float(scores[m].mean())
        acc = float(targets[m].mean())
        ece_val += (m.sum() / n) * abs(acc - conf)
    return float(ece_val)


def nll_bernoulli(scores: np.ndarray, targets: np.ndarray, eps: float = 1e-12) -> float:
    scores = np.asarray(scores, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    scores = np.clip(scores, eps, 1.0 - eps)
    # Targets are continuous in [0,1] (mask IoU), so interpret as soft labels.
    return float(-(targets * np.log(scores) + (1.0 - targets) * np.log(1.0 - scores)).mean()) if len(scores) else 0.0


@dataclass
class RiskCoverage:
    coverage: np.ndarray
    risk: np.ndarray


def risk_coverage_curve(confidence: np.ndarray, risk: np.ndarray) -> RiskCoverage:
    confidence = np.asarray(confidence, dtype=np.float64)
    risk = np.asarray(risk, dtype=np.float64)
    if len(confidence) == 0:
        return RiskCoverage(coverage=np.array([], dtype=np.float64), risk=np.array([], dtype=np.float64))
    order = np.argsort(-confidence)  # high confidence first
    r = risk[order]
    cum_risk = np.cumsum(r)
    coverage = (np.arange(len(r)) + 1) / len(r)
    avg_risk = cum_risk / (np.arange(len(r)) + 1)
    return RiskCoverage(coverage=coverage, risk=avg_risk)


def aurc(rc: RiskCoverage) -> float:
    if rc.coverage.size == 0:
        return 0.0
    # Trapezoidal integration over coverage in [0,1]
    return float(np.trapz(rc.risk, rc.coverage))


def dice_loss_with_logits(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    t = targets.float()
    dims = tuple(range(1, probs.ndim))
    inter = (probs * t).sum(dim=dims)
    den = (probs + t).sum(dim=dims)
    dice = (2 * inter + eps) / (den + eps)
    return (1.0 - dice).mean()


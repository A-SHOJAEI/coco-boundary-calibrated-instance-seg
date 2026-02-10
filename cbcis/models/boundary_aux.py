from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from cbcis.metrics import dice_loss_with_logits


@dataclass(frozen=True)
class BoundaryCfg:
    enabled: bool = False
    loss: str = "bce"  # {bce, dice}
    weight: float = 1.0
    radius_px: int = 1


class BoundaryAuxHead(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 1, kernel_size=1),
        )

    def forward(self, feat: torch.Tensor, out_hw: tuple[int, int]) -> torch.Tensor:
        logits = self.net(feat)
        return F.interpolate(logits, size=out_hw, mode="bilinear", align_corners=False)


def boundary_targets_from_masks(
    masks: torch.Tensor, *, radius_px: int, device: torch.device
) -> torch.Tensor:
    """
    masks: (N, H, W) uint8/bool/float. Returns (H, W) float {0,1}.
    Builds a union-of-instance boundary map.
    """
    if masks.numel() == 0:
        # no instances
        h, w = int(masks.shape[-2]), int(masks.shape[-1])
        return torch.zeros((h, w), dtype=torch.float32, device=device)
    m = (masks.to(device=device) > 0)
    union = torch.any(m, dim=0)

    # Boundary via erosion (thin boundary). Implemented with max_pool on inverted mask.
    if radius_px <= 0:
        bnd = union
    else:
        k = 2 * radius_px + 1
        x = union.float()[None, None, :, :]
        eroded = 1.0 - F.max_pool2d(1.0 - x, kernel_size=k, stride=1, padding=radius_px)
        bnd = union & ~(eroded[0, 0] > 0.5)
    return bnd.float()


def boundary_loss(
    logits: torch.Tensor, targets: torch.Tensor, loss_type: str
) -> torch.Tensor:
    """
    logits: (B, 1, H, W)
    targets: (B, H, W) or (B, 1, H, W)
    """
    if targets.ndim == 3:
        targets = targets[:, None, :, :]
    if loss_type == "bce":
        return F.binary_cross_entropy_with_logits(logits, targets.float())
    if loss_type == "dice":
        return dice_loss_with_logits(logits, targets.float())
    raise ValueError(f"Unknown boundary loss type: {loss_type!r}")


class MaskRCNNWithBoundaryAux(nn.Module):
    """
    A thin wrapper around torchvision Mask R-CNN that adds an auxiliary image-level boundary
    head trained on a boundary target derived from union-of-instance masks.

    This keeps baseline behavior intact and makes boundary supervision a clean ON/OFF ablation.
    """

    def __init__(self, base_model: nn.Module, *, boundary_cfg: BoundaryCfg):
        super().__init__()
        self.base = base_model
        self.boundary_cfg = boundary_cfg

        # Infer FPN output channels (torchvision Mask R-CNN uses 256 for FPN).
        self.boundary_head = BoundaryAuxHead(in_channels=256)

    def _select_highres_fpn(self, features: Any) -> torch.Tensor:
        # torchvision FPN returns an OrderedDict[str, Tensor]
        if isinstance(features, torch.Tensor):
            return features
        if not isinstance(features, dict) or not features:
            raise ValueError("Unexpected backbone features type/shape")
        try:
            k = min(features.keys(), key=lambda x: int(x))
        except Exception:
            k = list(features.keys())[0]
        return features[k]

    def forward(self, images, targets=None):
        if self.training:
            if targets is None:
                raise ValueError("targets must be provided in training mode")

            original_image_sizes = [img.shape[-2:] for img in images]
            images_t, targets_t = self.base.transform(images, targets)
            features = self.base.backbone(images_t.tensors)
            if isinstance(features, torch.Tensor):
                features = {"0": features}
            proposals, proposal_losses = self.base.rpn(images_t, features, targets_t)
            detections, detector_losses = self.base.roi_heads(features, proposals, images_t.image_sizes, targets_t)

            losses = {}
            losses.update(detector_losses)
            losses.update(proposal_losses)

            if self.boundary_cfg.enabled:
                feat = self._select_highres_fpn(features)
                h_pad, w_pad = images_t.tensors.shape[-2], images_t.tensors.shape[-1]
                logits = self.boundary_head(feat, out_hw=(h_pad, w_pad))  # (B,1,Hpad,Wpad)

                per_img_losses = []
                for i, t in enumerate(targets_t):
                    masks = t.get("masks")
                    if masks is None:
                        raise ValueError("targets must include 'masks' for boundary supervision")
                    hi, wi = images_t.image_sizes[i]
                    tgt_i = boundary_targets_from_masks(
                        masks, radius_px=int(self.boundary_cfg.radius_px), device=logits.device
                    )  # (Hi,Wi)
                    log_i = logits[i : i + 1, :, :hi, :wi]
                    per_img_losses.append(boundary_loss(log_i, tgt_i[None, ...], loss_type=str(self.boundary_cfg.loss)))
                bl = torch.stack(per_img_losses, dim=0).mean()
                losses["loss_boundary"] = bl * float(self.boundary_cfg.weight)

            # Keep torchvision semantics: return losses dict in training mode.
            return losses

        # Eval mode: run standard model forward.
        return self.base(images)

from __future__ import annotations

from typing import Any

import torchvision

from cbcis.models.boundary_aux import BoundaryCfg, MaskRCNNWithBoundaryAux


def build_maskrcnn(cfg: dict[str, Any]):
    num_classes = int(cfg.get("num_classes", 91))
    boundary = cfg.get("boundary", {}) or {}
    bcfg = BoundaryCfg(
        enabled=bool(boundary.get("enabled", False)),
        loss=str(boundary.get("loss", "bce")),
        weight=float(boundary.get("weight", 1.0)),
        radius_px=int(boundary.get("radius_px", 1)),
    )

    # weights=None keeps baseline reproducibility (no implicit pretrained weights).
    base = torchvision.models.detection.maskrcnn_resnet50_fpn(
        weights=None,
        weights_backbone=None,
        num_classes=num_classes,
    )
    if bcfg.enabled:
        return MaskRCNNWithBoundaryAux(base_model=base, boundary_cfg=bcfg)
    return base


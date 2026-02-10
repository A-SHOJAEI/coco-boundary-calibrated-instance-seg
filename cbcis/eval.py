from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from cbcis.config import deep_get, load_yaml, resolve_run_paths
from cbcis.metrics import (
    aurc,
    boundary_f1,
    ece,
    mask_iou,
    nll_bernoulli,
    risk_coverage_curve,
)
from cbcis.models.build import build_maskrcnn
from cbcis.utils.checkpoint import load_checkpoint
from cbcis.utils.io import atomic_write_json, ensure_dir


def _device_from_cfg(s: str) -> torch.device:
    if s == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(s)


def _build_dataset(cfg: dict[str, Any], *, split: str):
    ds_kind = str(deep_get(cfg, "data.dataset", "synthetic"))
    seed = int(deep_get(cfg, "train.seed", 0))
    if ds_kind == "synthetic":
        from cbcis.data.synthetic import SyntheticCfg, SyntheticInstanceSegDataset

        # Eval uses fewer images by default.
        n = deep_get(cfg, f"eval.num_images")
        if n is None:
            n = deep_get(cfg, "data.num_images", 20)
        scfg = SyntheticCfg(
            num_images=int(n),
            image_size=int(deep_get(cfg, "data.image_size", 192)),
            max_instances=int(deep_get(cfg, "data.max_instances", 3)),
        )
        return SyntheticInstanceSegDataset(scfg, seed=seed + (0 if split == "train" else 10_000))

    if ds_kind == "coco":
        from cbcis.data.coco import CocoCfg, CocoInstanceSegDataset

        coco_root = str(deep_get(cfg, "data.coco_root"))
        ann = str(deep_get(cfg, "data.val_ann"))
        images_dir = str(deep_get(cfg, "data.val_images"))
        max_images = deep_get(cfg, "data.val_max_images")
        return CocoInstanceSegDataset(
            CocoCfg(
                coco_root=coco_root,
                ann=ann,
                images_dir=images_dir,
                max_images=int(max_images) if max_images is not None else None,
                train=False,
            )
        )

    raise ValueError(f"Unknown dataset kind: {ds_kind!r}")


def _collate_fn_for_dataset(cfg: dict[str, Any]):
    ds_kind = str(deep_get(cfg, "data.dataset", "synthetic"))
    if ds_kind == "synthetic":
        from cbcis.data.synthetic import collate_fn

        return collate_fn
    if ds_kind == "coco":
        from cbcis.data.coco import collate_fn

        return collate_fn
    raise ValueError(ds_kind)


def _match_predictions(
    pred_masks: list[torch.Tensor],
    pred_scores: list[float],
    gt_masks: list[torch.Tensor],
    *,
    iou_threshold: float,
    boundary_tol_px: int,
) -> dict[str, Any]:
    # Greedy matching on IoU.
    used = set()
    pairs = []
    for pi, pm in enumerate(pred_masks):
        best = (-1, 0.0)
        for gi, gm in enumerate(gt_masks):
            if gi in used:
                continue
            iou = mask_iou(pm, gm)
            if iou > best[1]:
                best = (gi, iou)
        gi, iou = best
        if gi >= 0 and iou >= iou_threshold:
            used.add(gi)
            pairs.append((pi, gi, iou))

    scores = []
    ious = []
    bf1s = []
    for pi, gi, iou in pairs:
        pm = pred_masks[pi]
        gm = gt_masks[gi]
        bf = boundary_f1(pm, gm, boundary_radius_px=1, tolerance_px=boundary_tol_px)
        scores.append(float(pred_scores[pi]))
        ious.append(float(iou))
        bf1s.append(float(bf))

    return {
        "matched": len(pairs),
        "scores": np.array(scores, dtype=np.float64),
        "ious": np.array(ious, dtype=np.float64),
        "bf1s": np.array(bf1s, dtype=np.float64),
    }


def eval_variant(cfg: dict[str, Any], variant: dict[str, Any], *, device: torch.device) -> dict[str, Any]:
    vname = str(variant["name"])
    paths = resolve_run_paths(cfg, vname)
    ckpt_path = paths.ckpt_dir / "last.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing checkpoint for variant {vname}: {ckpt_path}")

    ckpt = load_checkpoint(ckpt_path, map_location="cpu")
    model = build_maskrcnn(variant.get("model", {}))
    model.load_state_dict(ckpt["model"], strict=True)
    model.to(device)
    model.eval()

    ds = _build_dataset(cfg, split="val")
    dl = DataLoader(
        ds,
        batch_size=1,
        shuffle=False,
        num_workers=int(deep_get(cfg, "train.num_workers", 2)),
        collate_fn=_collate_fn_for_dataset(cfg),
    )

    iou_thr = float(deep_get(cfg, "eval.iou_match_threshold", 0.5))
    b_tol = int(deep_get(cfg, "eval.boundary_tolerance_px", 1))
    ece_bins = int(deep_get(cfg, "eval.ece_bins", 10))

    all_scores = []
    all_ious = []
    all_bf1s = []

    # Basic throughput estimate.
    t0 = time.time()
    n_img = 0

    with torch.no_grad():
        for images, targets in dl:
            images = [images[0].to(device)]
            tgt = targets[0]
            gt_masks = [m for m in tgt["masks"]]

            out = model(images)[0]
            # out["masks"] is (K,1,H,W) probabilities
            pm = out.get("masks")
            if pm is None:
                n_img += 1
                continue
            pm = (pm[:, 0] > 0.5).to("cpu")
            ps = out.get("scores", torch.zeros((pm.shape[0],), dtype=torch.float32)).to("cpu")

            pred_masks = [pm[i] for i in range(pm.shape[0])]
            pred_scores = [float(ps[i].item()) for i in range(ps.shape[0])]
            gt_masks_t = [gm.to("cpu") > 0 for gm in gt_masks]

            m = _match_predictions(
                pred_masks,
                pred_scores,
                gt_masks_t,
                iou_threshold=iou_thr,
                boundary_tol_px=b_tol,
            )
            if m["matched"] > 0:
                all_scores.append(m["scores"])
                all_ious.append(m["ious"])
                all_bf1s.append(m["bf1s"])
            n_img += 1

    dt = time.time() - t0
    imgs_per_sec = float(n_img / max(dt, 1e-9))

    if all_scores:
        scores = np.concatenate(all_scores)
        ious = np.concatenate(all_ious)
        bf1s = np.concatenate(all_bf1s)
    else:
        scores = np.array([], dtype=np.float64)
        ious = np.array([], dtype=np.float64)
        bf1s = np.array([], dtype=np.float64)

    # Calibration wrt realized IoU (soft targets).
    ece_iou = ece(scores, ious, bins=ece_bins)
    nll_iou = nll_bernoulli(scores, ious)
    rc = risk_coverage_curve(scores, 1.0 - ious)
    aurc_iou = aurc(rc)

    out_json = {
        "variant": vname,
        "dataset": str(deep_get(cfg, "data.dataset", "synthetic")),
        "counts": {"images": int(n_img), "matched_pairs": int(scores.size)},
        "metrics": {
            "mean_mask_iou": float(ious.mean()) if ious.size else 0.0,
            "mean_boundary_f1": float(bf1s.mean()) if bf1s.size else 0.0,
            "ece_iou": float(ece_iou),
            "nll_iou": float(nll_iou),
            "aurc_iou": float(aurc_iou),
            "images_per_sec": float(imgs_per_sec),
        },
    }

    # COCO mask AP only when using COCO data.
    if str(deep_get(cfg, "data.dataset", "synthetic")) == "coco":
        out_json["metrics"].update(_eval_coco_mask_ap(cfg, variant, model=model, device=device))

    ensure_dir(paths.eval_dir)
    atomic_write_json(paths.eval_dir / "results.json", out_json)
    return out_json


def _eval_coco_mask_ap(cfg: dict[str, Any], variant: dict[str, Any], *, model, device: torch.device) -> dict[str, Any]:
    # Run pycocotools COCOeval for segm AP on val.
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    from pycocotools import mask as mask_utils

    coco_root = Path(str(deep_get(cfg, "data.coco_root")))
    ann = coco_root / str(deep_get(cfg, "data.val_ann"))
    coco_gt = COCO(str(ann))

    ds = _build_dataset(cfg, split="val")
    dl = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0, collate_fn=_collate_fn_for_dataset(cfg))

    results = []
    with torch.no_grad():
        for images, targets in dl:
            img = images[0].to(device)
            img_id = int(targets[0]["image_id"].item())
            out = model([img])[0]
            masks = out.get("masks")
            if masks is None:
                continue
            scores = out["scores"].detach().cpu().numpy()
            labels = out["labels"].detach().cpu().numpy()
            masks = (masks[:, 0] > 0.5).detach().cpu().numpy().astype(np.uint8)
            for s, l, m in zip(scores, labels, masks):
                rle = mask_utils.encode(np.asfortranarray(m))
                rle["counts"] = rle["counts"].decode("ascii")
                results.append(
                    {
                        "image_id": img_id,
                        "category_id": int(l),
                        "segmentation": rle,
                        "score": float(s),
                    }
                )

    if not results:
        return {
            "coco_mask_ap": 0.0,
            "coco_mask_ap50": 0.0,
            "coco_mask_ap75": 0.0,
        }

    coco_dt = coco_gt.loadRes(results)
    ev = COCOeval(coco_gt, coco_dt, iouType="segm")
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    # stats: [AP, AP50, AP75, APs, APm, APl, ...]
    return {
        "coco_mask_ap": float(ev.stats[0]),
        "coco_mask_ap50": float(ev.stats[1]),
        "coco_mask_ap75": float(ev.stats[2]),
        "coco_mask_aps": float(ev.stats[3]),
        "coco_mask_apm": float(ev.stats[4]),
        "coco_mask_apl": float(ev.stats[5]),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=str)
    args = ap.parse_args(argv)

    cfg = load_yaml(args.config)
    device = _device_from_cfg(str(deep_get(cfg, "eval.device", "auto")))

    variants = deep_get(cfg, "experiment.variants", [])
    if not variants:
        raise ValueError("Config must define experiment.variants")

    all_res = []
    for v in variants:
        all_res.append(eval_variant(cfg, v, device=device))

    # Write an aggregate file under the experiment root as well.
    exp = str(deep_get(cfg, "experiment.name"))
    out_root = Path(str(deep_get(cfg, "experiment.output_dir", "runs"))) / exp
    ensure_dir(out_root)
    atomic_write_json(out_root / "eval_aggregate.json", {"experiment": exp, "variants": all_res})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


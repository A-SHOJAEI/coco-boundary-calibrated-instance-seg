from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from cbcis.config import deep_get, load_yaml, resolve_run_paths
from cbcis.distributed import barrier_if_needed, init_distributed, is_main_process
from cbcis.models.build import build_maskrcnn
from cbcis.utils.checkpoint import save_checkpoint
from cbcis.utils.io import ensure_dir
from cbcis.utils.repro import set_determinism, set_global_seed


def _device_from_cfg(s: str) -> torch.device:
    if s == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(s)


def _build_dataset(cfg: dict[str, Any], *, split: str):
    ds_kind = str(deep_get(cfg, "data.dataset", "synthetic"))
    seed = int(deep_get(cfg, "train.seed", 0))
    if ds_kind == "synthetic":
        from cbcis.data.synthetic import SyntheticCfg, SyntheticInstanceSegDataset

        scfg = SyntheticCfg(
            num_images=int(deep_get(cfg, f"data.num_images", 20)),
            image_size=int(deep_get(cfg, "data.image_size", 192)),
            max_instances=int(deep_get(cfg, "data.max_instances", 3)),
        )
        return SyntheticInstanceSegDataset(scfg, seed=seed + (0 if split == "train" else 10_000))

    if ds_kind == "coco":
        from cbcis.data.coco import CocoCfg, CocoInstanceSegDataset

        coco_root = str(deep_get(cfg, "data.coco_root"))
        if split == "train":
            ann = str(deep_get(cfg, "data.train_ann"))
            images_dir = str(deep_get(cfg, "data.train_images"))
            max_images = deep_get(cfg, "data.train_max_images")
            train = True
        else:
            ann = str(deep_get(cfg, "data.val_ann"))
            images_dir = str(deep_get(cfg, "data.val_images"))
            max_images = deep_get(cfg, "data.val_max_images")
            train = False
        return CocoInstanceSegDataset(
            CocoCfg(
                coco_root=coco_root,
                ann=ann,
                images_dir=images_dir,
                max_images=int(max_images) if max_images is not None else None,
                train=train,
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


def train_one_variant(cfg: dict[str, Any], variant: dict[str, Any], *, dist, device: torch.device) -> None:
    vname = str(variant["name"])
    paths = resolve_run_paths(cfg, vname)
    if is_main_process(dist):
        ensure_dir(paths.ckpt_dir)
        ensure_dir(paths.tb_dir)
        ensure_dir(paths.run_dir)
        (paths.run_dir / "config.json").write_text(json.dumps({"config": cfg, "variant": variant}, indent=2) + "\n", encoding="utf-8")

    ds = _build_dataset(cfg, split="train")
    collate_fn = _collate_fn_for_dataset(cfg)

    sampler = None
    if dist.enabled:
        sampler = torch.utils.data.distributed.DistributedSampler(ds, shuffle=True)
    dl = DataLoader(
        ds,
        batch_size=int(deep_get(cfg, "train.batch_size", 2)),
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=int(deep_get(cfg, "train.num_workers", 2)),
        collate_fn=collate_fn,
        pin_memory=torch.cuda.is_available(),
    )

    model = build_maskrcnn(variant.get("model", {}))
    model.to(device)

    if dist.enabled:
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[dist.local_rank] if device.type == "cuda" else None
        )

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(
        params,
        lr=float(deep_get(cfg, "train.lr", 0.002)),
        momentum=0.9,
        weight_decay=float(deep_get(cfg, "train.weight_decay", 1e-4)),
    )

    scaler = torch.cuda.amp.GradScaler(enabled=bool(deep_get(cfg, "train.amp", False)) and device.type == "cuda")

    epochs = int(deep_get(cfg, "train.epochs", 1))
    log_every = int(deep_get(cfg, "train.log_every", 10))
    save_every = int(deep_get(cfg, "train.save_every_epochs", 1))

    writer = SummaryWriter(log_dir=str(paths.tb_dir)) if is_main_process(dist) else None

    global_step = 0
    model.train()
    for epoch in range(1, epochs + 1):
        if sampler is not None:
            sampler.set_epoch(epoch)
        t0 = time.time()
        for it, (images, targets) in enumerate(dl, start=1):
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in t.items()} for t in targets]

            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=scaler.is_enabled()):
                losses_dict = model(images, targets)
                loss = sum(v for v in losses_dict.values())
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

            if is_main_process(dist) and (global_step % log_every == 0):
                ld = {k: float(v.detach().item()) for k, v in losses_dict.items()}
                ld["loss_total"] = float(loss.detach().item())
                if writer:
                    for k, v in ld.items():
                        writer.add_scalar(f"train/{k}", v, global_step)

            global_step += 1

        if is_main_process(dist) and (epoch % save_every == 0):
            ckpt = {
                "epoch": epoch,
                "global_step": global_step,
                "model": model.module.state_dict() if hasattr(model, "module") else model.state_dict(),
                "optimizer": opt.state_dict(),
                "variant": variant,
                "config": cfg,
            }
            save_checkpoint(paths.ckpt_dir / "last.pt", ckpt)
        if is_main_process(dist) and writer:
            writer.add_scalar("train/epoch_time_sec", time.time() - t0, epoch)

    if writer:
        writer.flush()
        writer.close()

    barrier_if_needed(dist)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=str)
    args = ap.parse_args(argv)

    cfg = load_yaml(args.config)
    dist = init_distributed()

    seed = int(deep_get(cfg, "train.seed", 0))
    set_global_seed(seed + dist.rank)
    set_determinism(
        deterministic=bool(deep_get(cfg, "train.deterministic", True)),
        benchmark=False,
        use_deterministic_algorithms=bool(deep_get(cfg, "train.use_deterministic_algorithms", False)),
    )

    device = _device_from_cfg(str(deep_get(cfg, "train.device", "auto")))
    if device.type == "cuda" and dist.enabled:
        device = torch.device(f"cuda:{dist.local_rank}")

    variants = deep_get(cfg, "experiment.variants", [])
    if not variants:
        raise ValueError("Config must define experiment.variants")

    for v in variants:
        train_one_variant(cfg, v, dist=dist, device=device)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())


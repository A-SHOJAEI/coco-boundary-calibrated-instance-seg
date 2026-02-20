from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from pycocotools.coco import COCO
from torch.utils.data import Dataset
from torchvision import transforms as T


@dataclass(frozen=True)
class CocoCfg:
    coco_root: str
    ann: str
    images_dir: str
    max_images: Optional[int] = None
    train: bool = True


class CocoInstanceSegDataset(Dataset):
    def __init__(self, cfg: CocoCfg) -> None:
        self.cfg = cfg
        root = Path(cfg.coco_root)
        self.coco = COCO(str(root / cfg.ann))
        self.img_ids = sorted(self.coco.getImgIds())
        if cfg.max_images is not None:
            self.img_ids = self.img_ids[: cfg.max_images]
        self.images_dir = root / cfg.images_dir
        self.transform = T.ToTensor()

    def __len__(self) -> int:
        return len(self.img_ids)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict[str, Any]]:
        img_info = self.coco.loadImgs(self.img_ids[idx])[0]
        img_path = self.images_dir / img_info["file_name"]
        img = Image.open(str(img_path)).convert("RGB")
        img_tensor = self.transform(img)

        ann_ids = self.coco.getAnnIds(imgIds=self.img_ids[idx])
        anns = self.coco.loadAnns(ann_ids)

        boxes = []
        labels = []
        masks = []
        areas = []
        iscrowd = []
        for ann in anns:
            x, y, w, h = ann["bbox"]
            if w < 1 or h < 1:
                continue
            boxes.append([x, y, x + w, y + h])
            labels.append(ann["category_id"])
            mask = self.coco.annToMask(ann)
            masks.append(torch.from_numpy(mask).to(torch.uint8))
            areas.append(ann.get("area", w * h))
            iscrowd.append(ann.get("iscrowd", 0))

        h_img, w_img = img_tensor.shape[1], img_tensor.shape[2]
        target = {
            "boxes": torch.as_tensor(boxes, dtype=torch.float32).reshape(-1, 4) if boxes else torch.zeros((0, 4), dtype=torch.float32),
            "labels": torch.as_tensor(labels, dtype=torch.int64),
            "masks": torch.stack(masks) if masks else torch.zeros((0, h_img, w_img), dtype=torch.uint8),
            "image_id": torch.tensor([self.img_ids[idx]]),
            "area": torch.as_tensor(areas, dtype=torch.float32),
            "iscrowd": torch.as_tensor(iscrowd, dtype=torch.int64),
        }
        return img_tensor, target


def collate_fn(batch: List[Tuple[torch.Tensor, Dict[str, Any]]]) -> Tuple[List[torch.Tensor], List[Dict[str, Any]]]:
    images = [b[0] for b in batch]
    targets = [b[1] for b in batch]
    return images, targets

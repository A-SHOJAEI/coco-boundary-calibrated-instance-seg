from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import torch
from torch.utils.data import Dataset


@dataclass(frozen=True)
class SyntheticCfg:
    num_images: int = 20
    image_size: int = 192
    max_instances: int = 3


class SyntheticInstanceSegDataset(Dataset):
    """Synthetic dataset for instance segmentation pipeline validation.

    Generates random RGB images with axis-aligned rectangle instances.
    Returns (image_tensor, target_dict) compatible with torchvision Mask R-CNN.
    """

    def __init__(self, cfg: SyntheticCfg, seed: int = 0) -> None:
        self.cfg = cfg
        rng = random.Random(seed)
        self.items: List[Dict[str, Any]] = []
        for _ in range(cfg.num_images):
            n_inst = rng.randint(1, cfg.max_instances)
            boxes = []
            masks = []
            labels = []
            for _ in range(n_inst):
                x1 = rng.randint(0, cfg.image_size - 20)
                y1 = rng.randint(0, cfg.image_size - 20)
                x2 = rng.randint(x1 + 10, min(x1 + 80, cfg.image_size))
                y2 = rng.randint(y1 + 10, min(y1 + 80, cfg.image_size))
                boxes.append([x1, y1, x2, y2])
                mask = torch.zeros(cfg.image_size, cfg.image_size, dtype=torch.uint8)
                mask[y1:y2, x1:x2] = 1
                masks.append(mask)
                labels.append(1)  # single class

            # Random RGB image.
            image = torch.rand(3, cfg.image_size, cfg.image_size)

            target = {
                "boxes": torch.tensor(boxes, dtype=torch.float32),
                "labels": torch.tensor(labels, dtype=torch.int64),
                "masks": torch.stack(masks) if masks else torch.zeros(0, cfg.image_size, cfg.image_size, dtype=torch.uint8),
                "image_id": torch.tensor([len(self.items)]),
                "area": torch.tensor([(b[2] - b[0]) * (b[3] - b[1]) for b in boxes], dtype=torch.float32),
                "iscrowd": torch.zeros(len(boxes), dtype=torch.int64),
            }
            self.items.append({"image": image, "target": target})

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict[str, Any]]:
        item = self.items[idx]
        return item["image"], item["target"]


def collate_fn(batch: List[Tuple[torch.Tensor, Dict[str, Any]]]) -> Tuple[List[torch.Tensor], List[Dict[str, Any]]]:
    images = [b[0] for b in batch]
    targets = [b[1] for b in batch]
    return images, targets

from __future__ import annotations

import os
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class DistInfo:
    enabled: bool
    rank: int
    world_size: int
    local_rank: int


def get_dist_info() -> DistInfo:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        return DistInfo(
            enabled=True,
            rank=int(os.environ["RANK"]),
            world_size=int(os.environ["WORLD_SIZE"]),
            local_rank=int(os.environ.get("LOCAL_RANK", "0")),
        )
    return DistInfo(enabled=False, rank=0, world_size=1, local_rank=0)


def init_distributed() -> DistInfo:
    info = get_dist_info()
    if not info.enabled:
        return info
    backend = "nccl" if torch.cuda.is_available() else "gloo"
    torch.distributed.init_process_group(backend=backend, init_method="env://")
    if torch.cuda.is_available():
        torch.cuda.set_device(info.local_rank)
    return info


def is_main_process(info: DistInfo) -> bool:
    return (not info.enabled) or info.rank == 0


def barrier_if_needed(info: DistInfo) -> None:
    if info.enabled:
        torch.distributed.barrier()


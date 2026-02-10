from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def set_determinism(
    *,
    deterministic: bool,
    benchmark: bool = False,
    use_deterministic_algorithms: bool = False,
) -> None:
    # cuDNN flags (trade performance for determinism).
    torch.backends.cudnn.deterministic = bool(deterministic)
    torch.backends.cudnn.benchmark = bool(benchmark and not deterministic)

    if use_deterministic_algorithms:
        # This can raise on some ops; keep configurable.
        torch.use_deterministic_algorithms(True)

    # Some libraries (and CUDA) also consult this env var.
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


def load_yaml(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    with p.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Config must be a mapping at top-level: {p}")
    return data


def deep_get(d: dict[str, Any], key_path: str, default: Any = None) -> Any:
    cur: Any = d
    for k in key_path.split("."):
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def deep_set(d: dict[str, Any], key_path: str, value: Any) -> None:
    cur: Any = d
    parts = key_path.split(".")
    for k in parts[:-1]:
        if k not in cur or not isinstance(cur[k], dict):
            cur[k] = {}
        cur = cur[k]
    cur[parts[-1]] = value


def merge_dicts(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = merge_dicts(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


@dataclass(frozen=True)
class RunPaths:
    run_dir: Path
    ckpt_dir: Path
    eval_dir: Path
    tb_dir: Path


def resolve_run_paths(cfg: dict[str, Any], variant_name: str) -> RunPaths:
    exp_name = deep_get(cfg, "experiment.name")
    out_root = Path(deep_get(cfg, "experiment.output_dir", "runs"))
    if not exp_name:
        raise ValueError("Missing required config key: experiment.name")
    run_dir = out_root / str(exp_name) / str(variant_name)
    return RunPaths(
        run_dir=run_dir,
        ckpt_dir=run_dir / "checkpoints",
        eval_dir=run_dir / "eval",
        tb_dir=run_dir / "tb",
    )


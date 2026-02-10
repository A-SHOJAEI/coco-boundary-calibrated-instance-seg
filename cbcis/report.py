from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path
from typing import Any

from cbcis.config import deep_get, load_yaml, resolve_run_paths
from cbcis.utils.io import atomic_write_json, atomic_write_text, read_json


def _fmt(x: float) -> str:
    return f"{x:.4f}"


def _load_variant_eval(cfg: dict[str, Any], variant_name: str) -> dict[str, Any]:
    paths = resolve_run_paths(cfg, variant_name)
    p = paths.eval_dir / "results.json"
    if not p.exists():
        raise FileNotFoundError(f"Missing eval for {variant_name}: {p}")
    return read_json(p)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=str)
    ap.add_argument("--results-out", required=True, type=str)
    ap.add_argument("--report-out", required=True, type=str)
    args = ap.parse_args(argv)

    cfg = load_yaml(args.config)
    variants = deep_get(cfg, "experiment.variants", [])
    if not variants:
        raise ValueError("Config must define experiment.variants")

    variant_names = [str(v["name"]) for v in variants]
    evals = {vn: _load_variant_eval(cfg, vn) for vn in variant_names}

    results = {
        "generated_at": dt.datetime.utcnow().replace(tzinfo=dt.timezone.utc).isoformat(),
        "experiment": {
            "name": str(deep_get(cfg, "experiment.name")),
            "config_path": str(Path(args.config)),
            "dataset": str(deep_get(cfg, "data.dataset", "synthetic")),
            "variants": variant_names,
        },
        "variants": evals,
    }
    atomic_write_json(args.results_out, results)

    # Human report
    lines = []
    lines.append(f"# Report: {results['experiment']['name']}")
    lines.append("")
    lines.append(f"- Generated at (UTC): `{results['generated_at']}`")
    lines.append(f"- Dataset: `{results['experiment']['dataset']}`")
    lines.append(f"- Config: `{results['experiment']['config_path']}`")
    lines.append("")
    lines.append("## Variants")
    lines.append("")
    cols = [
        ("variant", "variant"),
        ("mean_mask_iou", "mean_mask_iou"),
        ("mean_boundary_f1", "mean_boundary_f1"),
        ("ece_iou", "ece_iou"),
        ("nll_iou", "nll_iou"),
        ("aurc_iou", "aurc_iou"),
        ("imgs/s", "images_per_sec"),
    ]
    lines.append("| " + " | ".join([c[0] for c in cols]) + " |")
    lines.append("| " + " | ".join(["---"] * len(cols)) + " |")
    for vn in variant_names:
        m = evals[vn]["metrics"]
        row = [vn] + [_fmt(float(m.get(k, 0.0))) for _, k in cols[1:]]
        lines.append("| " + " | ".join(row) + " |")

    # If COCO metrics exist, add a second table.
    any_coco = any("coco_mask_ap" in evals[vn]["metrics"] for vn in variant_names)
    if any_coco:
        lines.append("")
        lines.append("## COCO Mask AP")
        lines.append("")
        cols2 = [("variant", None), ("AP", "coco_mask_ap"), ("AP50", "coco_mask_ap50"), ("AP75", "coco_mask_ap75")]
        lines.append("| " + " | ".join([c[0] for c in cols2]) + " |")
        lines.append("| " + " | ".join(["---"] * len(cols2)) + " |")
        for vn in variant_names:
            m = evals[vn]["metrics"]
            row = [vn] + [_fmt(float(m.get(k, 0.0))) for _, k in cols2[1:]]
            lines.append("| " + " | ".join(row) + " |")

    lines.append("")
    lines.append("## Notes")
    lines.append("")
    lines.append("- Baseline vs ablation corresponds to boundary head OFF vs ON.")
    lines.append("- `loss_boundary` is an auxiliary loss trained on a union-of-instance boundary map derived from masks.")
    lines.append("")

    atomic_write_text(args.report_out, "\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


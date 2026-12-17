#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Batch submit/evaluate for multiple checkpoints.

Example:
  python batch_submit_and_evaluate.py \
    --config ./configs/r50_deformable_detr_motip_dancetrack.yaml \
    --ckpt_dir ./outputs/ttt_mot_dancetrack \
    --out_root ./outputs/eval \
    --dataset DanceTrack --split val --mode evaluate

If --ckpts is omitted, all *.pth in --ckpt_dir are processed.
"""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
from typing import Any

from utils.misc import yaml_to_dict
from configs.util import load_super_config, update_config
from submit_and_evaluate import submit_and_evaluate, get_eval_metrics_dict

def _load_cfg(config_path: Path, *, super_config_path: str | None) -> dict[str, Any]:
    cfg = yaml_to_dict(str(config_path))
    if super_config_path is not None and str(super_config_path).strip() != "":
        cfg = load_super_config(cfg, super_config_path)
    else:
        # Use default SUPER_CONFIG_PATH in yaml if present.
        if cfg.get("SUPER_CONFIG_PATH") is not None:
            cfg = load_super_config(cfg, cfg["SUPER_CONFIG_PATH"])
    # `update_config` merges runtime options into cfg; we don't rely on runtime_option.py here,
    # but keep this call so behavior stays consistent with the main entrypoint.
    # cfg = update_config(config=cfg, option=None)
    cfg = update_config(config=cfg, option=argparse.Namespace())
    return cfg

def _discover_ckpts(ckpt_dir: Path) -> list[Path]:
    # Keep deterministic order.
    return sorted(list(ckpt_dir.glob("*.pth")))

def main() -> None:
    p = argparse.ArgumentParser(description="Batch run submit_and_evaluate over checkpoints.")
    p.add_argument("--config", type=str, required=True, help="Path to yaml config.")
    p.add_argument("--super_config", type=str, default=None, help="Optional super config path (overrides yaml).")
    p.add_argument("--ckpt_dir", type=str, required=True, help="Directory containing checkpoint_*.pth files.")
    p.add_argument(
        "--ckpts",
        type=str,
        nargs="*",
        default=None,
        help="Optional list of checkpoint filenames to run (e.g., checkpoint_12.pth). If omitted, run all *.pth.",
    )
    p.add_argument("--out_root", type=str, required=True, help="Root directory to save outputs for each checkpoint.")
    p.add_argument("--dataset", type=str, required=True, help="INFERENCE_DATASET (e.g., DanceTrack, SportsMOT).")
    p.add_argument("--split", type=str, required=True, help="INFERENCE_SPLIT (e.g., val/test/train).")
    p.add_argument("--group", type=str, default="default", help="INFERENCE_GROUP (default: default).")
    p.add_argument("--mode", type=str, default="evaluate", choices=["submit", "evaluate"], help="INFERENCE_MODE.")
    p.add_argument("--use_ttt", action="store_true", help="Enable runtime TTT (cfg['USE_TTT']=True).")
    p.add_argument(
        "--name_prefix",
        type=str,
        default="",
        help="Optional prefix for each run name (folder under out_root).",
    )
    args = p.parse_args()

    config_path = Path(args.config)
    ckpt_dir = Path(args.ckpt_dir)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    if not ckpt_dir.exists():
        raise RuntimeError(f"ckpt_dir not found: {ckpt_dir}")

    if args.ckpts is not None and len(args.ckpts) > 0:
        ckpts = [ckpt_dir / c for c in args.ckpts]
    else:
        ckpts = _discover_ckpts(ckpt_dir)
    if len(ckpts) == 0:
        raise RuntimeError(f"No checkpoints found under {ckpt_dir}")

    cfg_base = _load_cfg(config_path, super_config_path=args.super_config)

    # Summary CSV.
    summary_csv = out_root / "summary.csv"
    rows: list[dict[str, Any]] = []

    for ckpt_path in ckpts:
        if not ckpt_path.exists():
            print(f"[skip] missing checkpoint: {ckpt_path}")
            continue

        ckpt_name = ckpt_path.stem
        run_name = f"{args.name_prefix}{ckpt_name}" if args.name_prefix else ckpt_name

        cfg = dict(cfg_base)
        cfg["INFERENCE_MODEL"] = str(ckpt_path)
        cfg["OUTPUTS_DIR"] = str(out_root)
        cfg["INFERENCE_MODE"] = str(args.mode)
        cfg["INFERENCE_GROUP"] = str(args.group)
        cfg["INFERENCE_DATASET"] = str(args.dataset)
        cfg["INFERENCE_SPLIT"] = str(args.split)
        cfg["USE_TTT"] = bool(args.use_ttt)

        # Ensure output subfolder differs per checkpoint.
        # submit_and_evaluate() will create:
        #   OUTPUTS_DIR / mode / group / dataset / split / <sub_name>
        # where <sub_name> is derived from INFERENCE_MODEL basename.
        # We keep INFERENCE_MODEL basename unique via ckpt filename.
        print(f"[run] {ckpt_name}")
        submit_and_evaluate(config=cfg)

        # Try to parse TrackEval summary (evaluate mode only).
        metrics: dict[str, Any] = {}
        if args.mode == "evaluate":
            sub_name = f"{ckpt_name}_TTT_new" if cfg["USE_TTT"] else ckpt_name
            out_dir = out_root / args.mode / args.group / args.dataset / args.split / sub_name
            metric_path = out_dir / "tracker" / "pedestrian_summary.txt"
            if metric_path.exists():
                metrics = get_eval_metrics_dict(str(metric_path))
            else:
                metrics = {"error": f"missing_metrics_file:{metric_path}"}

        row = {
            "ckpt": str(ckpt_path),
            "name": ckpt_name,
            "mode": args.mode,
            "group": args.group,
            "dataset": args.dataset,
            "split": args.split,
            "use_ttt": int(bool(args.use_ttt)),
            **metrics,
        }
        rows.append(row)

        # Write incrementally so long runs still produce results.
        fieldnames = sorted({k for r in rows for k in r.keys()})
        with open(summary_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k, "") for k in fieldnames})

    print(f"Done. Summary saved to {summary_csv}")

if __name__ == "__main__":
    main()


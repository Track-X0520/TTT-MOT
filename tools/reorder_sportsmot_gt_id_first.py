#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Reorder SportsMOT (MOT-style) gt.txt: group by track id then frame.

Output requirement (your description):
- rows ordered by id ascending, then frame ascending
- each line KEEP original MOT column order: frame,id,x,y,w,h,...
- avoid conflict: rename original gt.txt -> gt_sportsmot.txt, then write new gt.txt

Optional:
- reindex "frame" per id: for each id, replace the first column with 1..K
  according to the order of that id's appearances (still sorted by frame).

Restore mode:
- restore gt/gt_sportsmot.txt back to gt/gt.txt (optionally backing up current gt.txt)

Default layout under dataset root (same as common MOT):
  <split>/<seq_name>/gt/gt.txt

Example:
  python tools/reorder_sportsmot_gt_id_first.py ^
    --dataset_root "D:\\BaiduNetdiskDownload\\SportsMOT-2022-4-24\\sportsmot_publish\\dataset" ^
    --splits train val
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import List, Tuple

def _parse_mot_line(line: str) -> Tuple[int, int, List[str]] | None:
    line = line.strip()
    if not line:
        return None
    parts = [p.strip() for p in line.split(",")]
    if len(parts) < 2:
        return None
    try:
        frame = int(float(parts[0]))
        tid = int(float(parts[1]))
    except ValueError:
        return None
    return frame, tid, parts

def process_one_gt(gt_path: Path, out_path: Path, reindex_frame_per_id: bool) -> tuple[int, int]:
    """Returns (num_lines_read, num_lines_written)."""
    if not gt_path.is_file():
        return 0, 0
    rows: List[Tuple[int, int, List[str]]] = []
    with gt_path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            p = _parse_mot_line(line)
            if p is None:
                continue
            frame, tid, parts = p
            rows.append((frame, tid, parts))

    # Sort: id ascending, then frame ascending (same id grouped together, frames in order)
    rows.sort(key=lambda r: (r[1], r[0]))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with out_path.open("w", encoding="utf-8", newline="\n") as f:
        # If requested, replace frame with per-id consecutive index (1..K).
        per_id_counter: dict[int, int] = {}
        for frame, tid, parts in rows:
            if reindex_frame_per_id:
                per_id_counter[tid] = per_id_counter.get(tid, 0) + 1
                parts = parts.copy()
                parts[0] = str(per_id_counter[tid])
            line_out = ",".join(parts)
            f.write(line_out + "\n")
            n += 1
    return len(rows), n

def main():
    ap = argparse.ArgumentParser(
        description="SportsMOT: rename gt.txt->gt_sportsmot.txt, then write new gt.txt sorted by (id, frame)."
    )
    ap.add_argument(
        "--dataset_root",
        type=str,
        default=r"D:\BaiduNetdiskDownload\SportsMOT-2022-4-24\sportsmot_publish\dataset",
        help="Root containing train/ val/ test/ each with sequence folders.",
    )
    ap.add_argument(
        "--splits",
        type=str,
        nargs="+",
        default=["train", "val"],
        help="Which splits under dataset_root to scan (default: train val).",
    )
    ap.add_argument(
        "--backup_name",
        type=str,
        default="gt_sportsmot.txt",
        help="Backup filename under gt/ (default: gt_sportsmot.txt).",
    )
    ap.add_argument(
        "--restore",
        action="store_true",
        help="Restore mode: restore gt/<backup_name> back to gt.txt for each sequence (no reordering).",
    )
    ap.add_argument(
        "--restore_backup_current",
        type=str,
        default="gt_before_restore.txt",
        help="When --restore and gt.txt exists, save it as this name before restoring (default: gt_before_restore.txt).",
    )
    ap.add_argument(
        "--reindex_frame_per_id",
        action="store_true",
        help="Replace frame column with per-id appearance index 1..K (id-group local frame).",
    )
    args = ap.parse_args()

    root = Path(args.dataset_root)
    if not root.is_dir():
        raise FileNotFoundError(f"dataset_root not found: {root}")

    total_files = 0
    for split in args.splits:
        split_dir = root / split
        if not split_dir.is_dir():
            print(f"[skip] split not found: {split_dir}")
            continue
        seq_names = sorted(
            p.name for p in split_dir.iterdir()
            if p.is_dir() and not p.name.startswith(".")
        )
        for seq in seq_names:
            gt_dir = split_dir / seq / "gt"
            gt_in = gt_dir / "gt.txt"
            if not gt_in.is_file():
                continue

            backup_path = gt_dir / args.backup_name
            if args.restore:
                if not backup_path.exists():
                    print(f"[skip] no backup to restore: {backup_path}")
                    continue

                if gt_in.exists():
                    restore_bak = gt_dir / args.restore_backup_current
                    if not restore_bak.exists():
                        gt_in.rename(restore_bak)
                        print(f"[bak] {gt_in} -> {restore_bak}")
                    else:
                        gt_in.unlink()

                gt_in.write_bytes(backup_path.read_bytes())
                print(f"[restore] {backup_path} -> {gt_in}")
                continue

            # 1) Rename original gt.txt -> backup (if not already backed up)
            if not backup_path.exists():
                gt_in.rename(backup_path)
                source_for_reorder = backup_path
            else:
                # If backup already exists, do not overwrite; reorder from backup anyway.
                source_for_reorder = backup_path

            # 2) Write new gt.txt
            gt_out = gt_dir / "gt.txt"
            n_in, n_out = process_one_gt(
                source_for_reorder,
                gt_out,
                reindex_frame_per_id=args.reindex_frame_per_id,
            )
            if n_in == 0:
                continue
            total_files += 1
            print(
                f"[ok] {source_for_reorder} -> {gt_out}  lines={n_out}  "
                f"reindex_frame_per_id={args.reindex_frame_per_id}"
            )

    print(f"Done. Processed {total_files} gt files under {root}")

if __name__ == "__main__":
    main()

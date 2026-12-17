import argparse
import json
import os
from collections import OrderedDict

import torch

DEFAULT_RULES = [
    # AlignBottleneck -> bottleneck_{down,up}
    ("align_bottleneck.traj_down.", "bottleneck_down.traj_down."),
    ("align_bottleneck.det_down.", "bottleneck_down.det_down."),
    ("align_bottleneck.traj_up.", "bottleneck_up.traj_up."),
    ("align_bottleneck.det_up.", "bottleneck_up.det_up."),
]

def _load_checkpoint(path: str):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "model" in ckpt and isinstance(ckpt["model"], dict):
        return ckpt, ckpt["model"], "wrapped"
    if isinstance(ckpt, dict):
        # Might already be a state_dict
        return {"model": ckpt}, ckpt, "state_dict"
    raise TypeError(f"Unsupported checkpoint format: {type(ckpt)}")

def _apply_rules(state_dict: dict, rules: list[tuple[str, str]]):
    out = OrderedDict()
    changed = 0
    collisions = []
    for k, v in state_dict.items():
        nk = k
        for src, dst in rules:
            if nk.startswith(src):
                nk = dst + nk[len(src) :]
                break
        if nk != k:
            changed += 1
        if nk in out:
            collisions.append((k, nk))
        out[nk] = v
    return out, changed, collisions

def _iter_pth_files(in_dir: str) -> list[str]:
    items = []
    for name in os.listdir(in_dir):
        p = os.path.join(in_dir, name)
        if os.path.isfile(p) and name.lower().endswith(".pth"):
            items.append(p)
    items.sort()
    return items

def _remap_one_file(in_path: str, out_path: str, rules: list[tuple[str, str]], dry_run: bool) -> None:
    ckpt, sd, kind = _load_checkpoint(in_path)
    new_sd, changed, collisions = _apply_rules(sd, rules)

    print(f"[remap] input={in_path}")
    print(f"[remap] kind={kind} keys={len(sd)} changed={changed} collisions={len(collisions)}")
    if collisions:
        print("[remap] collisions (first 10):")
        for src_k, dst_k in collisions[:10]:
            print(f"  {src_k} -> {dst_k}")

    if dry_run:
        print("[remap] dry_run=True, not writing output.")
        return

    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    ckpt["model"] = new_sd
    torch.save(ckpt, out_path)
    print(f"[remap] wrote={out_path}")

def main():
    ap = argparse.ArgumentParser(description="Remap MOTIP checkpoint state_dict keys.")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--in", dest="in_path", help="Input .pth path")
    g.add_argument("--in_dir", dest="in_dir", help="Input directory containing .pth files (non-recursive)")

    ap.add_argument("--out", dest="out_path", default="", help="Output .pth path (single-file mode)")
    ap.add_argument("--out_dir", dest="out_dir", default="", help="Output directory (dir mode)")
    ap.add_argument(
        "--suffix",
        default=".remap.pth",
        help="Output filename suffix when --out_dir is not set (dir mode). Default: .remap.pth",
    )
    ap.add_argument(
        "--rules_json",
        default="",
        help='Optional JSON list of [src,dst] pairs. Example: [["a.","b."]]',
    )
    ap.add_argument("--dry_run", action="store_true", help="Only print summary, do not write output")
    args = ap.parse_args()

    rules = list(DEFAULT_RULES)
    if args.rules_json:
        extra = json.loads(args.rules_json)
        rules.extend([(str(a), str(b)) for a, b in extra])

    if args.in_path:
        if not args.out_path:
            raise SystemExit("--out is required when using --in")
        _remap_one_file(args.in_path, args.out_path, rules, args.dry_run)
        return

    in_dir = os.path.abspath(args.in_dir)
    files = _iter_pth_files(in_dir)
    print(f"[remap] dir={in_dir} files={len(files)}")
    if not files:
        print("[remap] no .pth files found.")
        return

    out_dir = os.path.abspath(args.out_dir) if args.out_dir else ""
    for in_path in files:
        base = os.path.basename(in_path)
        if out_dir:
            out_path = os.path.join(out_dir, base)
        else:
            stem, _ext = os.path.splitext(base)
            out_path = os.path.join(in_dir, stem + args.suffix)
        _remap_one_file(in_path, out_path, rules, args.dry_run)

if __name__ == "__main__":
    main()


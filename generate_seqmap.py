#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""

- train_seqmap.txt
- val_seqmap.txt
- test_seqmap.txt

Usage:
    python tools/generate_seqmap.py --dancetrack_path /path/to/Dancetrack --output_dir /path/to/output
"""

import argparse
from pathlib import Path

def generate_seqmap(dancetrack_path, split, output_dir):
    """Write one seqmap file for a DanceTrack split."""
    split_dir = Path(dancetrack_path) / split
    
    if not split_dir.exists():
        print(f"Warning: {split_dir} does not exist, skipping...")
        return
    
    seq_names = []
    for item in sorted(split_dir.iterdir()):
        if item.is_dir() and not item.name.startswith('.'):
            seq_names.append(item.name)
    
    if len(seq_names) == 0:
        print(f"Warning: No sequences found in {split_dir}")
        return
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / f"{split}_seqmap.txt"
    
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("name\n")
        for seq_name in seq_names:
            f.write(f"{seq_name}\n")
    
    print(f"Generated {output_file} with {len(seq_names)} sequences:")
    for seq_name in seq_names:
        print(f"  - {seq_name}")

def main():
    parser = argparse.ArgumentParser(description='Generate seqmap files for Dancetrack dataset')
    parser.add_argument('--dancetrack_path', type=str, required=True,
                       help='Path to Dancetrack dataset root directory')
    parser.add_argument('--output_dir', type=str, default='./',
                       help='Output directory for seqmap files (default: current directory)')
    
    args = parser.parse_args()
    
    dancetrack_path = Path(args.dancetrack_path)
    
    if not dancetrack_path.exists():
        raise ValueError(f"Dancetrack path does not exist: {dancetrack_path}")
    
    print(f"Dancetrack dataset path: {dancetrack_path}")
    print(f"Output directory: {args.output_dir}")
    print("-" * 50)
    
    for split in ['train', 'val', 'test']:
        print(f"\nProcessing {split} split...")
        generate_seqmap(dancetrack_path, split, args.output_dir)
    
    print("\n" + "=" * 50)
    print("All seqmap files generated successfully!")
    print(f"Output directory: {args.output_dir}")

if __name__ == '__main__':
    main()

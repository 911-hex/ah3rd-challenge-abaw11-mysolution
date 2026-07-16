"""
Entry point for full-sequence VideoMAE V2 video feature extraction.

Usage:
    python main.py --data-root /path/to/BAH

The dataset root is expected to contain:
    <data-root>/cropped-aligned-faces/{video_path}/*.jpg|png
    <data-root>/split/{split}.txt

Extracted features are saved to:
    <data-root>/features_extract/videomae_v2_full/{split}/{video_id}.pt
    <data-root>/features_extract/videomae_v2_full/{split}_index.pt
(unless --out-dir is provided)
"""

import os
import shutil

from config import parse_args
from feature_extractor import (
    extract_split,
    load_model,
    resolve_device,
    run_sanity_check,
    verify_split,
)


def main():
    cfg = parse_args()
    os.makedirs(cfg.out_dir, exist_ok=True)

    print(f"\n{'=' * 65}")
    print("  VideoMAE V2 Feature Extraction - Full Sequence")
    print(f"  Model      : {cfg.model_id}")
    print(f"  Device     : {resolve_device(cfg.device)}")
    print(f"  Chunk size : {cfg.chunk_size} frames/chunk")
    print(f"  Output     : {cfg.out_dir}")
    print(f"{'=' * 65}\n")

    try:
        _, _, free = shutil.disk_usage(cfg.data_root)
        free_gb = free / (1024 ** 3)
        print(f"  Free disk space: {free_gb:.1f} GB")
        if free_gb < 50:
            print("  Warning: extraction may require 50-150 GB of disk space.")
        print()
    except OSError:
        pass

    print(f"  Loading {cfg.model_id}...")
    processor, model = load_model(cfg)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Model loaded - {n_params / 1e6:.0f}M parameters\n")

    tokens_per_chunk, hidden_dim = run_sanity_check(cfg, processor, model)
    if tokens_per_chunk is None:
        print("  Sanity check failed - please verify the dataset paths.")
        return

    for split in cfg.splits:
        print(f"\n{'=' * 65}")
        print(f"  SPLIT: {split.upper()}")
        print(f"{'=' * 65}")
        extract_split(cfg, split, processor, model, tokens_per_chunk, hidden_dim)

    print(f"\n{'=' * 65}")
    print("  FINAL VERIFICATION")
    print(f"{'=' * 65}")
    for split in cfg.splits:
        verify_split(cfg, split)


if __name__ == "__main__":
    main()

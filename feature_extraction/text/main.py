"""
Entry point for full-sequence F2LLM text feature extraction.

Usage:
    python main.py --data-root /path/to/BAH

The dataset root is expected to contain:
    <data-root>/split/{split}.txt   (each line: video_path,label,text)

Extracted features are saved to:
    <data-root>/features_extract/f2llm_full/{split}/{video_id}.pt
    <data-root>/features_extract/f2llm_full/{split}_index.pt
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
    print("  F2LLM Feature Extraction - Full Sequence")
    print(f"  Model     : {cfg.model_id}")
    print(f"  Device    : {resolve_device(cfg.device)}")
    print(f"  Max length: {cfg.max_length} tokens")
    print(f"  Output    : {cfg.out_dir}")
    print(f"{'=' * 65}\n")

    try:
        _, _, free = shutil.disk_usage(cfg.data_root)
        print(f"  Free disk space: {free / (1024 ** 3):.1f} GB\n")
    except OSError:
        pass

    print(f"  Loading {cfg.model_id}...")
    tokenizer, model = load_model(cfg)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Model loaded - {n_params / 1e6:.0f}M parameters")
    print("  Architecture: Qwen3-0.6B decoder-only\n")

    ok, hidden_dim = run_sanity_check(cfg, tokenizer, model, split=cfg.splits[0])
    if not ok:
        print("  Sanity check failed - please verify the dataset paths.")
        return

    for split in cfg.splits:
        print(f"\n{'=' * 65}")
        print(f"  SPLIT: {split.upper()}")
        print(f"{'=' * 65}")
        extract_split(cfg, split, tokenizer, model, hidden_dim)

    print(f"\n{'=' * 65}")
    print("  FINAL VERIFICATION")
    print(f"{'=' * 65}")
    for split in cfg.splits:
        verify_split(cfg, split)


if __name__ == "__main__":
    main()

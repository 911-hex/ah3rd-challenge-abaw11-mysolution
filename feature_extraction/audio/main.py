"""
Entry point for full-sequence WavLM-Large audio feature extraction.

Usage:
    python main.py --data-root /path/to/BAH

The dataset root is expected to contain:
    <data-root>/audio/{split}/{video_name}.wav
    <data-root>/split/{split}.txt

Extracted features are saved to:
    <data-root>/features_extract/wavlm_full/{split}.pt
(unless --out-dir is provided)
"""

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

    import os
    os.makedirs(cfg.out_dir, exist_ok=True)

    print(f"\n{'=' * 65}")
    print("  WavLM-Large Feature Extraction - Full Sequence")
    print(f"  Model  : {cfg.model_id}")
    print(f"  Device : {resolve_device(cfg.device)}")
    print(f"  SR     : {cfg.target_sr} Hz")
    print(f"  Output : {cfg.out_dir}")
    print(f"{'=' * 65}\n")

    try:
        _, _, free = shutil.disk_usage(cfg.data_root)
        print(f"  Free disk space: {free / (1024 ** 3):.1f} GB\n")
    except OSError:
        pass

    print(f"  Loading {cfg.model_id}...")
    processor, model = load_model(cfg)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Model loaded - {n_params / 1e6:.0f}M parameters\n")

    if not run_sanity_check(cfg, processor, model, split=cfg.splits[0]):
        print("  Sanity check failed - please verify the dataset paths.")
        return

    for split in cfg.splits:
        print(f"\n{'=' * 65}")
        print(f"  SPLIT: {split.upper()}")
        print(f"{'=' * 65}")
        extract_split(cfg, split, processor, model)

    print(f"\n{'=' * 65}")
    print("  FINAL VERIFICATION")
    print(f"{'=' * 65}")
    for split in cfg.splits:
        verify_split(cfg, split)


if __name__ == "__main__":
    main()

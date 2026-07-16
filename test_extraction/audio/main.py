"""
Entry point for full-sequence WavLM-Large audio feature extraction on the
official BAH private test set (unlabeled).

Usage:
    python main.py --test-root /path/to/test_set

Prerequisite: run test_extraction/audio_from_video first to produce the
mirrored audio/<ID>/<Visit>/*.wav tree from Videos/<ID>/<Visit>/*.mp4.
"""

import os

from config import parse_args
from feature_extractor import extract_split, load_model, resolve_device, run_sanity_check, verify_split


def main():
    cfg = parse_args()
    os.makedirs(cfg.out_dir, exist_ok=True)

    print(f"\n{'=' * 65}")
    print("  WavLM-Large Feature Extraction - Official Test Set")
    print(f"  Model  : {cfg.model_id}")
    print(f"  Device : {resolve_device(cfg.device)}")
    print(f"  SR     : {cfg.target_sr} Hz")
    print(f"  Output : {cfg.out_dir}")
    print(f"{'=' * 65}\n")

    print(f"  Loading {cfg.model_id}...")
    processor, model = load_model(cfg)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Model loaded - {n_params / 1e6:.0f}M parameters\n")

    if not run_sanity_check(cfg, processor, model):
        print("  Sanity check failed - please verify --test-root and the audio tree layout.")
        return

    extract_split(cfg, processor, model)

    print(f"\n{'=' * 65}")
    print("  FINAL VERIFICATION")
    print(f"{'=' * 65}")
    verify_split(cfg)


if __name__ == "__main__":
    main()

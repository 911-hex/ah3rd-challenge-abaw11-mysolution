"""
Entry point for full-sequence F2LLM text feature extraction on the
official BAH private test set (unlabeled).

Usage:
    python main.py --test-root /path/to/test_set
"""

import os

from config import parse_args
from feature_extractor import extract_split, load_model, resolve_device, run_sanity_check, verify_split


def main():
    cfg = parse_args()
    os.makedirs(cfg.out_dir, exist_ok=True)

    print(f"\n{'=' * 65}")
    print("  F2LLM Feature Extraction - Official Test Set")
    print(f"  Model     : {cfg.model_id}")
    print(f"  Device    : {resolve_device(cfg.device)}")
    print(f"  Max length: {cfg.max_length} tokens")
    print(f"  Output    : {cfg.out_dir}")
    print(f"{'=' * 65}\n")

    print(f"  Loading {cfg.model_id}...")
    tokenizer, model = load_model(cfg)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Model loaded - {n_params / 1e6:.0f}M parameters\n")

    hidden_dim = run_sanity_check(cfg, tokenizer, model)

    extract_split(cfg, tokenizer, model, hidden_dim)

    print(f"\n{'=' * 65}")
    print("  FINAL VERIFICATION")
    print(f"{'=' * 65}")
    verify_split(cfg)


if __name__ == "__main__":
    main()

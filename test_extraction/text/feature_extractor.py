"""
F2LLM full-sequence text feature extraction for the official BAH private
test set. Identical model and processing logic to feature_extraction/text
(same tokenization, no padding, full last_hidden_state kept); the only
differences are: unlabeled data (label placeholder = 0) and a single
"test" split.

Output format per video (same as feature_extraction/text):
    {
        "tokens":     tensor(Nt, hidden_dim),
        "n_tokens":   int,
        "hidden_dim": int,
        "text":       str,
        "label":      int,  # always 0 (placeholder, unlabeled test set)
    }
"""

import os

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from config import Config
from text_utils import read_split, video_id


def resolve_device(device: str) -> str:
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def load_model(cfg: Config):
    """Load the F2LLM tokenizer and model on the target device."""
    device = resolve_device(cfg.device)
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_id)
    model = AutoModel.from_pretrained(
        cfg.model_id,
        torch_dtype=torch.bfloat16,
        device_map={"": 0} if device == "cuda" else None,
    ).eval()

    if device == "cpu":
        model = model.to(device)

    return tokenizer, model


def run_sanity_check(cfg: Config, tokenizer, model):
    """
    Run a quick check on one text sample to validate dimensions.

    Returns:
        hidden_dim (int) - falls back to 1024 if no non-empty text is found,
        matching the original script's behavior.
    """
    print(f"\n{'=' * 65}")
    print("  SANITY CHECK - F2LLM dimensions (test set)")
    print(f"{'=' * 65}\n")

    device = resolve_device(cfg.device)
    _, _, texts = read_split(cfg.split_dir, cfg.split_name)
    test_text = next((t for t in texts if t.strip()), None)

    if test_text is None:
        print("  No non-empty text found - defaulting hidden_dim to 1024")
        return 1024

    inputs = tokenizer(
        test_text,
        return_tensors="pt",
        truncation=True,
        max_length=cfg.max_length,
        padding=False,
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=False)

    hidden = outputs.last_hidden_state
    hidden_dim = hidden.shape[2]

    print(f"  Sample shape: {tuple(hidden.squeeze(0).shape)}")
    print("\n  Sanity check passed - ready for full extraction\n")
    return hidden_dim


def extract_split(cfg: Config, tokenizer, model, hidden_dim: int):
    """
    Extract full F2LLM feature sequences for the test split.
    Saves one .pt file per video plus an index file (same layout as
    feature_extraction/text).
    """
    device = resolve_device(cfg.device)
    split_dir = os.path.join(cfg.out_dir, cfg.split_name)
    os.makedirs(split_dir, exist_ok=True)

    video_paths, labels, texts = read_split(cfg.split_dir, cfg.split_name)
    n_total = len(video_paths)

    print(f"\n  {'-' * 60}")
    print(f"  {n_total} videos -> saving per-video files to {split_dir}")
    print(f"  {'-' * 60}")

    success = empty_text = failed = 0
    n_tokens_list = []

    for i, (vp, label, text) in enumerate(zip(video_paths, labels, texts)):
        vid_name = video_id(vp)
        vid_path = os.path.join(split_dir, f"{vid_name}.pt")

        if os.path.exists(vid_path):
            try:
                d = torch.load(vid_path)
                n_tokens_list.append(d["n_tokens"])
                success += 1
                print(f"  [{i + 1}/{n_total}] skip {vid_name} (already extracted)")
            except Exception:
                pass
            continue

        if not text.strip():
            print(f"  [{i + 1}/{n_total}] {vid_name} -> empty text")
            torch.save(_empty_entry(hidden_dim, label), vid_path)
            empty_text += 1
            continue

        try:
            inputs = tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=cfg.max_length,
                padding=False,
            )
            inputs = {k: v.to(device) for k, v in inputs.items()}

            with torch.no_grad():
                outputs = model(**inputs, output_hidden_states=False)

            tokens = outputs.last_hidden_state.squeeze(0).cpu().float()
        except Exception as e:
            print(f"  [{i + 1}/{n_total}] error processing {vid_name}: {e}")
            torch.save(_empty_entry(hidden_dim, label), vid_path)
            failed += 1
            continue

        n_tokens_list.append(tokens.shape[0])

        torch.save({
            "tokens": tokens,
            "n_tokens": tokens.shape[0],
            "hidden_dim": hidden_dim,
            "text": text,
            "label": label,
        }, vid_path)

        size_kb = os.path.getsize(vid_path) / 1024
        success += 1

        print(f"  [{i + 1}/{n_total}] {vid_name} words={len(text.split())} "
              f"tokens={tokens.shape[0]} shape={tuple(tokens.shape)} {size_kb:.1f} KB")

        del tokens, outputs, inputs
        if device == "cuda":
            torch.cuda.empty_cache()

    index = {}
    for vp, label in zip(video_paths, labels):
        vid_path = os.path.join(split_dir, f"{video_id(vp)}.pt")
        if os.path.exists(vid_path):
            index[vp] = {"file": vid_path, "label": label}

    index_path = os.path.join(cfg.out_dir, f"{cfg.split_name}_index.pt")
    torch.save(index, index_path)

    print(f"\n  {'-' * 60}")
    print(f"  Split {cfg.split_name} done")
    print(f"  Success: {success}/{n_total} | Empty text: {empty_text}/{n_total} | Errors: {failed}/{n_total}")
    print(f"  Index: {index_path}")
    if n_tokens_list:
        print(f"  Tokens per video: min={min(n_tokens_list)} "
              f"max={max(n_tokens_list)} mean={np.mean(n_tokens_list):.1f}")

    total_mb = sum(
        os.path.getsize(os.path.join(split_dir, f))
        for f in os.listdir(split_dir) if f.endswith(".pt")
    ) / (1024 ** 2)
    print(f"  Total size: {total_mb:.1f} MB")


def _empty_entry(hidden_dim: int, label: int):
    return {
        "tokens": torch.zeros(1, hidden_dim),
        "n_tokens": 1,
        "hidden_dim": hidden_dim,
        "text": "",
        "label": label,
    }


def verify_split(cfg: Config):
    """Verify the structure of the saved per-video feature files for the test split."""
    split_dir = os.path.join(cfg.out_dir, cfg.split_name)

    if not os.path.exists(split_dir):
        print(f"  Directory not found: {split_dir}")
        return

    pt_files = [f for f in os.listdir(split_dir) if f.endswith(".pt")]
    if not pt_files:
        print(f"  No .pt files found in {split_dir}")
        return

    ex_data = torch.load(os.path.join(split_dir, pt_files[0]))
    all_tokens = []
    for f in pt_files:
        try:
            d = torch.load(os.path.join(split_dir, f))
            all_tokens.append(d["n_tokens"])
        except Exception:
            pass

    print(f"\n  Verification of {cfg.split_name}:")
    print(f"  Files          : {len(pt_files)}")
    print(f"  tokens shape   : {tuple(ex_data['tokens'].shape)}")
    if all_tokens:
        print(f"  Nt min/max     : {min(all_tokens)} / {max(all_tokens)}")
        print(f"  Nt mean        : {np.mean(all_tokens):.1f}")

    total_mb = sum(os.path.getsize(os.path.join(split_dir, f)) for f in pt_files) / (1024 ** 2)
    print(f"  Total size     : {total_mb:.1f} MB")

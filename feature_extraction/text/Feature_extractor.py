"""
F2LLM full-sequence text feature extraction.

Extracts the complete token sequence (no pooling) for each video's
associated text, ready to be used as Query in multimodal cross-attention.

Model: codefuse-ai/F2LLM-v2-0.6B (built on Qwen3-0.6B, decoder-only,
fine-tuned for text embedding). All contextualized token representations
are kept, not just the final EOS summary token.

Processing strategy (unchanged from the original implementation):
    1. Read the text associated with each video from the split file.
    2. Tokenize with the official F2LLM tokenizer (no padding at this stage;
       sequences keep their real, variable length - padding and masking are
       left to the training DataLoader's collate_fn).
    3. Forward pass through F2LLM, keep the full `last_hidden_state`.
    4. Save one file per video (not one file per split), so that:
       - memory usage stays bounded on large datasets,
       - extraction can be resumed after an interruption (already
         processed videos are skipped).
    5. Save a per-split index file mapping video_path -> feature file path.

Output format per video:
    {
        "tokens":     tensor(Nt, hidden_dim),  # full token sequence
        "n_tokens":   int,
        "hidden_dim": int,
        "text":       str,   # original text
        "label":      int,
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


def run_sanity_check(cfg: Config, tokenizer, model, split: str = "train"):
    """
    Run a quick check on one text sample to validate dimensions before
    launching the full extraction.

    Returns:
        (ok, hidden_dim) - ok is False and hidden_dim is None on failure.
    """
    print(f"\n{'=' * 65}")
    print("  SANITY CHECK - F2LLM dimensions")
    print(f"{'=' * 65}\n")

    device = resolve_device(cfg.device)
    _, _, texts = read_split(cfg.split_dir, split)

    test_text = next((t for t in texts if t.strip()), None)
    if test_text is None:
        print("  No non-empty text found")
        return False, None

    print(f"  Test text   : {test_text[:80]}...")
    print(f"  Word count  : {len(test_text.split())}")

    inputs = tokenizer(
        test_text,
        return_tensors="pt",
        truncation=True,
        max_length=cfg.max_length,
        padding=False,
    )

    print("\n  -- After tokenization --")
    for k, v in inputs.items():
        print(f"  {k:<20}: {tuple(v.shape)}")

    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=False)

    hidden = outputs.last_hidden_state  # (1, Nt, hidden_dim)
    n_tokens = hidden.shape[1]
    hidden_dim = hidden.shape[2]

    print("\n  -- last_hidden_state --")
    print(f"  Full shape  : {tuple(hidden.shape)}")
    print(f"  Nt (tokens) : {n_tokens}")
    print(f"  hidden_dim  : {hidden_dim}")

    bytes_per = n_tokens * hidden_dim * 4  # float32
    mb_per = bytes_per / (1024 ** 2)
    print("\n  -- Estimated size per video --")
    print(f"  {mb_per:.2f} MB")

    print("\n  Sanity check passed - ready for full extraction\n")
    return True, hidden_dim


def extract_split(cfg: Config, split: str, tokenizer, model, hidden_dim: int):
    """
    Extract full F2LLM feature sequences for one dataset split.
    Saves one .pt file per video plus a per-split index file.
    """
    device = resolve_device(cfg.device)
    split_dir = os.path.join(cfg.out_dir, split)
    os.makedirs(split_dir, exist_ok=True)

    video_paths, labels, texts = read_split(cfg.split_dir, split)
    n_total = len(video_paths)

    print(f"\n  {'-' * 60}")
    print(f"  Split: {split} | {n_total} videos | "
          f"label 0: {labels.count(0)} | label 1: {labels.count(1)}")
    print(f"  Saving per-video files to: {split_dir}")
    print(f"  {'-' * 60}")

    success = failed = empty_text = 0
    n_tokens_list = []

    for i, (vp, label, text) in enumerate(zip(video_paths, labels, texts)):
        vid_name = video_id(vp)
        vid_path = os.path.join(split_dir, f"{vid_name}.pt")

        # Resume support: skip videos already extracted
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

            tokens = outputs.last_hidden_state.squeeze(0).cpu().float()  # (Nt, hidden_dim)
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

    # Build and save the per-split index
    index = {}
    for vp, label in zip(video_paths, labels):
        vid_path = os.path.join(split_dir, f"{video_id(vp)}.pt")
        if os.path.exists(vid_path):
            index[vp] = {"file": vid_path, "label": label}

    index_path = os.path.join(cfg.out_dir, f"{split}_index.pt")
    torch.save(index, index_path)

    print(f"\n  {'-' * 60}")
    print(f"  Split {split} done")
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


def verify_split(cfg: Config, split: str):
    """Verify the structure of the saved per-video feature files for one split."""
    split_dir = os.path.join(cfg.out_dir, split)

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

    print(f"\n  Verification of {split}:")
    print(f"  Files          : {len(pt_files)}")
    print(f"  Example        : {pt_files[0]}")
    print(f"  tokens shape   : {tuple(ex_data['tokens'].shape)}")
    print(f"  n_tokens       : {ex_data['n_tokens']}")
    print(f"  hidden_dim     : {ex_data['hidden_dim']}")
    print(f"  label          : {ex_data['label']}")
    if all_tokens:
        print(f"  Nt min/max     : {min(all_tokens)} / {max(all_tokens)}")
        print(f"  Nt mean        : {np.mean(all_tokens):.1f}")

    total_mb = sum(os.path.getsize(os.path.join(split_dir, f)) for f in pt_files) / (1024 ** 2)
    print(f"  Total size     : {total_mb:.1f} MB")

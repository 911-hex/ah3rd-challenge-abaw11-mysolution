"""
VideoMAE V2 full-sequence feature extraction.

Extracts the complete token sequence (no pooling) for each video, ready to
be used as Key/Value in multimodal cross-attention.

Processing strategy (unchanged from the original implementation):
    1. Load ALL available face frames for a video (no sampling).
    2. Split frames into fixed-size chunks (VideoMAE V2 requires a fixed
       number of input frames per forward pass); the last chunk is padded
       by repeating its final frame so no frame is dropped.
    3. Run each chunk through VideoMAE V2 and collect its token sequence.
    4. Concatenate the tokens of all chunks -> (num_tokens_total, hidden_dim).
    5. Save one file per video (not one file per split) so that:
       - memory usage stays bounded on large datasets,
       - extraction can be resumed after an interruption (already
         processed videos are skipped).
    6. Save a per-split index file mapping video_path -> feature file path.

Output format per video:
    {
        "tokens"      : tensor(num_tokens, hidden_dim),  # full token sequence
        "n_frames"    : int,                             # frames used
        "n_chunks"    : int,                              # chunks processed
        "n_tokens"    : int,
        "token_shape" : tuple,
        "label"       : int,
    }
"""

import os

import numpy as np
import torch
from PIL import Image
from transformers import AutoConfig, AutoModel, VideoMAEImageProcessor

from config import Config
from video_utils import load_all_frames, make_chunks, read_split


def resolve_device(device: str) -> str:
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def load_model(cfg: Config):
    """Load the VideoMAE V2 processor, config, and model on the target device."""
    processor = VideoMAEImageProcessor.from_pretrained(cfg.model_id)
    model_config = AutoConfig.from_pretrained(cfg.model_id, trust_remote_code=True)
    model = AutoModel.from_pretrained(
        cfg.model_id, config=model_config, trust_remote_code=True
    ).eval().to(resolve_device(cfg.device))
    return processor, model


def _forward_chunk(model, inputs, device):
    """
    Run a single chunk through the VideoMAE V2 backbone and return its
    full token sequence (no CLS pooling, no averaging).
    """
    vit = model.model
    x = vit.patch_embed(inputs["pixel_values"])
    x = x + vit.pos_embed.to(device)
    x = vit.pos_drop(x)
    for blk in vit.blocks:
        x = blk(x)
    x = vit.norm(x)
    return x


def run_sanity_check(cfg: Config, processor, model):
    """
    Run a quick check on one synthetic chunk to validate dimensions
    before launching the full extraction.

    Returns:
        (tokens_per_chunk, hidden_dim) on success, or (None, None) on failure.
    """
    print(f"\n{'=' * 65}")
    print("  SANITY CHECK - VideoMAE V2 dimensions")
    print(f"{'=' * 65}\n")

    device = resolve_device(cfg.device)
    test_frames = [Image.new("RGB", cfg.valid_size)] * cfg.chunk_size
    inputs = processor(test_frames, return_tensors="pt")

    # Processor returns (B, T, C, H, W) -> VideoMAE V2 expects (B, C, T, H, W)
    if "pixel_values" in inputs:
        inputs["pixel_values"] = inputs["pixel_values"].permute(0, 2, 1, 3, 4)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        x = _forward_chunk(model, inputs, device)

    tokens_per_chunk = x.squeeze(0).shape[0]
    hidden_dim = x.squeeze(0).shape[1]

    print(f"  Tokens per chunk : {tokens_per_chunk}")
    print(f"  Hidden dim       : {hidden_dim}")
    print(f"  For N frames     : ceil(N/{cfg.chunk_size}) x {tokens_per_chunk} tokens")
    print("\n  Sanity check passed - ready for full extraction\n")

    return tokens_per_chunk, hidden_dim


def _video_id(video_path: str) -> str:
    return os.path.basename(video_path).replace(".mp4", "").replace(".avi", "")


def extract_split(cfg: Config, split: str, processor, model, tokens_per_chunk: int, hidden_dim: int):
    """
    Extract full VideoMAE V2 feature sequences for one dataset split.
    Saves one .pt file per video plus a per-split index file.
    """
    device = resolve_device(cfg.device)
    split_dir = os.path.join(cfg.out_dir, split)
    os.makedirs(split_dir, exist_ok=True)

    video_paths, labels = read_split(cfg.split_dir, split)
    n_total = len(video_paths)

    print(f"\n  {'-' * 60}")
    print(f"  Split: {split} | {n_total} videos | "
          f"label 0: {labels.count(0)} | label 1: {labels.count(1)}")
    print(f"  Saving per-video files to: {split_dir}")
    print(f"  {'-' * 60}")

    success = failed = 0
    total_tokens_list = []

    for i, (vp, label) in enumerate(zip(video_paths, labels)):
        vid_name = _video_id(vp)
        vid_path = os.path.join(split_dir, f"{vid_name}.pt")

        # Resume support: skip videos already extracted
        if os.path.exists(vid_path):
            print(f"  [{i + 1}/{n_total}] skip {vid_name} (already extracted)")
            try:
                d = torch.load(vid_path)
                total_tokens_list.append(d["n_tokens"])
                success += 1
            except Exception:
                pass
            continue

        frames = load_all_frames(cfg.faces_dir, vp, cfg.valid_size)
        n_frames = len(frames)

        if n_frames == 0:
            print(f"  [{i + 1}/{n_total}] {vid_name} -> 0 frames, saving zero vector")
            torch.save(_empty_entry(tokens_per_chunk, hidden_dim, label), vid_path)
            failed += 1
            continue

        chunks = make_chunks(frames, cfg.chunk_size)
        n_chunks = len(chunks)

        all_tokens = []
        for chunk in chunks:
            inputs = processor(chunk, return_tensors="pt")
            if "pixel_values" in inputs:
                inputs["pixel_values"] = inputs["pixel_values"].permute(0, 2, 1, 3, 4)
            inputs = {k: v.to(device) for k, v in inputs.items()}

            with torch.no_grad():
                x = _forward_chunk(model, inputs, device)

            all_tokens.append(x.squeeze(0).cpu().float())

            del x, inputs
            if device == "cuda":
                torch.cuda.empty_cache()

        video_tokens = torch.cat(all_tokens, dim=0)  # (N, hidden_dim)
        total_tokens = video_tokens.shape[0]
        total_tokens_list.append(total_tokens)

        torch.save({
            "tokens": video_tokens,
            "n_frames": n_frames,
            "n_chunks": n_chunks,
            "n_tokens": total_tokens,
            "token_shape": tuple(video_tokens.shape),
            "label": label,
        }, vid_path)

        size_mb = os.path.getsize(vid_path) / (1024 ** 2)
        success += 1

        print(f"  [{i + 1}/{n_total}] {vid_name} "
              f"frames={n_frames} chunks={n_chunks} tokens={total_tokens} {size_mb:.1f} MB")

        del video_tokens, all_tokens
        if device == "cuda":
            torch.cuda.empty_cache()

    # Build and save the per-split index
    index = {}
    for vp, label in zip(video_paths, labels):
        vid_path = os.path.join(split_dir, f"{_video_id(vp)}.pt")
        if os.path.exists(vid_path):
            index[vp] = {"file": vid_path, "label": label}

    index_path = os.path.join(cfg.out_dir, f"{split}_index.pt")
    torch.save(index, index_path)

    print(f"\n  {'-' * 60}")
    print(f"  Split {split} done")
    print(f"  Success: {success}/{n_total} | Failed: {failed}/{n_total}")
    print(f"  Index: {index_path}")
    if total_tokens_list:
        print(f"  Tokens per video: min={min(total_tokens_list)} "
              f"max={max(total_tokens_list)} mean={np.mean(total_tokens_list):.0f}")

    total_gb = sum(
        os.path.getsize(os.path.join(split_dir, f))
        for f in os.listdir(split_dir) if f.endswith(".pt")
    ) / (1024 ** 3)
    print(f"  Total size: {total_gb:.2f} GB")


def _empty_entry(tokens_per_chunk: int, hidden_dim: int, label: int):
    n_tokens = tokens_per_chunk if tokens_per_chunk else 1568
    dim = hidden_dim if hidden_dim else 768
    return {
        "tokens": torch.zeros(n_tokens, dim),
        "n_frames": 0,
        "n_chunks": 0,
        "n_tokens": n_tokens,
        "token_shape": (n_tokens, dim),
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

    ex_path = os.path.join(split_dir, pt_files[0])
    ex_data = torch.load(ex_path)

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
    print(f"  n_frames       : {ex_data['n_frames']}")
    print(f"  n_chunks       : {ex_data['n_chunks']}")
    print(f"  label          : {ex_data['label']}")
    if all_tokens:
        print(f"  Tokens min/max : {min(all_tokens)} / {max(all_tokens)}")
        print(f"  Tokens mean    : {np.mean(all_tokens):.0f}")

    total_gb = sum(os.path.getsize(os.path.join(split_dir, f)) for f in pt_files) / (1024 ** 3)
    print(f"  Total size     : {total_gb:.2f} GB")

"""
WavLM-Large full-sequence feature extraction.

Extracts the complete `last_hidden_state` sequence (no pooling) for each
audio file, ready to be used as Key/Value in multimodal cross-attention.

Output format per video:
    {
        "tokens"       : tensor(Na, hidden_dim),  # full token sequence
        "waveform_len" : int,                     # input waveform length
        "n_tokens"     : int,                     # number of WavLM tokens
        "hidden_dim"   : int,                     # hidden dimension (1024)
        "label"        : int,
    }
"""

import os

import numpy as np
import torch
from transformers import Wav2Vec2FeatureExtractor, WavLMModel

from audio_utils import get_audio_path, load_waveform, read_split
from config import Config


def resolve_device(device: str) -> str:
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def load_model(cfg: Config):
    """Load the WavLM processor and model on the target device."""
    processor = Wav2Vec2FeatureExtractor.from_pretrained(cfg.model_id)
    model = WavLMModel.from_pretrained(cfg.model_id).eval().to(resolve_device(cfg.device))
    return processor, model


def run_sanity_check(cfg: Config, processor, model, split: str = "train") -> bool:
    """
    Run a quick check on a single audio file to validate dimensions
    before launching the full extraction.
    """
    print(f"\n{'=' * 65}")
    print("  SANITY CHECK - WavLM dimensions")
    print(f"{'=' * 65}\n")

    video_paths, _ = read_split(cfg.split_dir, split)
    audio_path = None

    for vp in video_paths:
        candidate = get_audio_path(cfg.audio_dir, vp, split)
        if os.path.exists(candidate):
            audio_path = candidate
            break

    if audio_path is None:
        print(f"  No audio file found for split '{split}'")
        return False

    print(f"  Test file: {os.path.basename(audio_path)}")

    waveform, sr = load_waveform(audio_path, cfg.target_sr)
    duration_sec = len(waveform) / sr

    print("\n  -- Input waveform --")
    print(f"  Sample rate : {sr} Hz")
    print(f"  Length      : {len(waveform)} samples")
    print(f"  Duration    : {duration_sec:.2f} s")

    inputs = processor(waveform, sampling_rate=cfg.target_sr, return_tensors="pt", padding=False)

    print("\n  -- After processor --")
    for k, v in inputs.items():
        print(f"  {k:<20}: {tuple(v.shape)}")

    device = resolve_device(cfg.device)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=False)

    hidden = outputs.last_hidden_state  # (1, Na, hidden_dim)
    n_tokens = hidden.shape[1]
    hidden_dim = hidden.shape[2]

    print("\n  -- last_hidden_state --")
    print(f"  Full shape     : {tuple(hidden.shape)}")
    print(f"  Na (tokens)    : {n_tokens}")
    print(f"  hidden_dim     : {hidden_dim}")
    print(f"  Tokens/sec     : {n_tokens / duration_sec:.1f}")

    bytes_per_video = n_tokens * hidden_dim * 4  # float32
    mb_per_video = bytes_per_video / (1024 ** 2)
    print("\n  -- Estimated size per video --")
    print(f"  {mb_per_video:.1f} MB")

    print("\n  Sanity check passed - ready for full extraction\n")
    return True


def extract_split(cfg: Config, split: str, processor, model):
    """
    Extract full WavLM feature sequences for one dataset split
    and save them as a single .pt file. No temporal reduction is applied.
    """
    out_path = os.path.join(cfg.out_dir, f"{split}.pt")
    if os.path.exists(out_path):
        print(f"  {split}.pt already exists -> skipping")
        return

    video_paths, labels = read_split(cfg.split_dir, split)
    n_total = len(video_paths)
    device = resolve_device(cfg.device)

    print(f"\n  {'-' * 60}")
    print(f"  Split: {split} | {n_total} videos | "
          f"label 0: {labels.count(0)} | label 1: {labels.count(1)}")
    print(f"  {'-' * 60}")

    result = {}
    success = failed = not_found = 0
    n_tokens_list = []

    for i, (vp, label) in enumerate(zip(video_paths, labels)):
        audio_path = get_audio_path(cfg.audio_dir, vp, split)

        if not os.path.exists(audio_path):
            print(f"  [{i + 1}/{n_total}] missing audio: {os.path.basename(audio_path)}")
            result[vp] = _empty_entry(label)
            not_found += 1
            continue

        try:
            waveform, sr = load_waveform(audio_path, cfg.target_sr)
        except Exception as e:
            print(f"  [{i + 1}/{n_total}] error loading audio: {e}")
            result[vp] = _empty_entry(label)
            failed += 1
            continue

        inputs = processor(waveform, sampling_rate=cfg.target_sr, return_tensors="pt", padding=False)
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs, output_hidden_states=False)

        tokens = outputs.last_hidden_state.squeeze(0).cpu().float()  # (Na, hidden_dim)
        n_tokens_list.append(tokens.shape[0])

        result[vp] = {
            "tokens": tokens,
            "waveform_len": len(waveform),
            "n_tokens": tokens.shape[0],
            "hidden_dim": tokens.shape[1],
            "label": label,
        }
        success += 1

        duration = len(waveform) / cfg.target_sr
        print(f"  [{i + 1}/{n_total}] {os.path.basename(vp)} "
              f"duration={duration:.1f}s tokens={tokens.shape[0]} shape={tuple(tokens.shape)}")

    os.makedirs(cfg.out_dir, exist_ok=True)
    torch.save(result, out_path)
    size_gb = os.path.getsize(out_path) / (1024 ** 3)

    print(f"\n  {'-' * 60}")
    print(f"  Saved: {out_path}")
    print(f"  Success: {success}/{n_total} | Missing: {not_found}/{n_total} | Errors: {failed}/{n_total}")
    if n_tokens_list:
        print(f"  Tokens per video: min={min(n_tokens_list)} "
              f"max={max(n_tokens_list)} mean={np.mean(n_tokens_list):.0f}")
    print(f"  File size: {size_gb:.2f} GB")


def _empty_entry(label: int, hidden_dim: int = 1024):
    return {
        "tokens": torch.zeros(1, hidden_dim),
        "waveform_len": 0,
        "n_tokens": 0,
        "hidden_dim": hidden_dim,
        "label": label,
    }


def verify_split(cfg: Config, split: str):
    """Verify the structure and content of a saved feature file."""
    path = os.path.join(cfg.out_dir, f"{split}.pt")
    if not os.path.exists(path):
        print(f"  {split}.pt not found")
        return

    data = torch.load(path)
    keys = list(data.keys())
    if not keys:
        print(f"  {split}.pt is empty")
        return

    k0 = keys[0]
    n_tokens_all = [data[k]["n_tokens"] for k in keys if data[k]["n_tokens"] > 0]

    print(f"\n  Verification of {split}.pt:")
    print(f"  Videos          : {len(data)}")
    print(f"  Example key     : {k0}")
    print(f"  tokens shape    : {tuple(data[k0]['tokens'].shape)}")
    print(f"  waveform_len    : {data[k0]['waveform_len']}")
    print(f"  n_tokens        : {data[k0]['n_tokens']}")
    print(f"  hidden_dim      : {data[k0]['hidden_dim']}")
    print(f"  label           : {data[k0]['label']}")
    if n_tokens_all:
        print(f"  Tokens min/max  : {min(n_tokens_all)} / {max(n_tokens_all)}")
        print(f"  Tokens mean     : {np.mean(n_tokens_all):.0f}")

    size_gb = os.path.getsize(path) / (1024 ** 3)
    print(f"  File size       : {size_gb:.2f} GB")

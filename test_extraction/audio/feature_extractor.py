"""
WavLM-Large full-sequence feature extraction for the official BAH private
test set. Identical model and processing logic to feature_extraction/audio;
the only differences are: unlabeled data (label placeholder = 0), a single
"test" split, and a mirrored audio directory layout (see audio_utils.py).

Output format per video (same as feature_extraction/audio):
    {
        "tokens"      : tensor(Na, 1024),
        "waveform_len": int,
        "n_tokens"    : int,
        "hidden_dim"  : int,
        "label"       : int,  # always 0 (placeholder, unlabeled test set)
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


def run_sanity_check(cfg: Config, processor, model) -> bool:
    """Run a quick check on one audio file to validate dimensions."""
    print(f"\n{'=' * 65}")
    print("  SANITY CHECK - WavLM dimensions (test set)")
    print(f"{'=' * 65}\n")

    video_paths, _ = read_split(cfg.split_dir, cfg.split_name)
    test_audio = None
    for vp in video_paths:
        candidate = get_audio_path(vp, cfg)
        if os.path.exists(candidate):
            test_audio = candidate
            break

    if test_audio is None:
        print(f"  No audio file found. Check --test-root / audio tree layout.")
        return False

    print(f"  Test file: {test_audio}")
    device = resolve_device(cfg.device)

    waveform, sr = load_waveform(test_audio, cfg.target_sr)
    inputs = processor(waveform, sampling_rate=cfg.target_sr, return_tensors="pt", padding=False)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=False)

    hidden = outputs.last_hidden_state
    print(f"  Tokens    : {hidden.shape[1]}")
    print(f"  Hidden dim: {hidden.shape[2]}")
    print("\n  Sanity check passed - ready for full extraction\n")
    return True


def extract_split(cfg: Config, processor, model):
    """
    Extract full WavLM feature sequences for the test split.
    Saves a single .pt file for the split (same layout as feature_extraction/audio).
    """
    out_path = os.path.join(cfg.out_dir, f"{cfg.split_name}.pt")
    if os.path.exists(out_path):
        print(f"  {cfg.split_name}.pt already exists -> skipping")
        return

    device = resolve_device(cfg.device)
    video_paths, labels = read_split(cfg.split_dir, cfg.split_name)
    n_total = len(video_paths)

    print(f"\n  {'-' * 60}")
    print(f"  {n_total} videos -> saving to {out_path}")
    print(f"  {'-' * 60}")

    result = {}
    success = not_found = failed = 0
    n_tokens_list = []

    for i, (vp, label) in enumerate(zip(video_paths, labels)):
        audio_path = get_audio_path(vp, cfg)

        if not os.path.exists(audio_path):
            print(f"  [{i + 1}/{n_total}] missing audio: {audio_path}")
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

        tokens = outputs.last_hidden_state.squeeze(0).cpu().float()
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


def verify_split(cfg: Config):
    """Verify the structure and content of the saved test feature file."""
    path = os.path.join(cfg.out_dir, f"{cfg.split_name}.pt")
    if not os.path.exists(path):
        print(f"  {cfg.split_name}.pt not found")
        return

    data = torch.load(path)
    keys = list(data.keys())
    if not keys:
        print(f"  {cfg.split_name}.pt is empty")
        return

    k0 = keys[0]
    n_tokens_all = [data[k]["n_tokens"] for k in keys if data[k]["n_tokens"] > 0]

    print(f"\n  Verification of {cfg.split_name}.pt:")
    print(f"  Videos       : {len(data)}")
    print(f"  tokens shape : {tuple(data[k0]['tokens'].shape)}")
    if n_tokens_all:
        print(f"  Tokens min/max: {min(n_tokens_all)} / {max(n_tokens_all)}")
        print(f"  Tokens mean   : {np.mean(n_tokens_all):.0f}")
    print(f"  File size    : {os.path.getsize(path) / (1024 ** 3):.2f} GB")

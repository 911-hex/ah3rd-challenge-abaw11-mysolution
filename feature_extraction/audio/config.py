"""
Configuration module for WavLM feature extraction.

All paths are configurable via command-line arguments (see main.py --help).
No machine-specific or personal paths are hardcoded here, so the project
runs correctly right after cloning on any machine.
"""

import argparse
from dataclasses import dataclass


@dataclass
class Config:
    """Runtime configuration for the extraction pipeline."""

    data_root: str          # Root directory of the dataset (contains audio/ and split/)
    audio_dir: str           # Directory containing audio files, organized by split
    split_dir: str            # Directory containing split definition files (train.txt, val.txt, test.txt)
    out_dir: str               # Output directory for extracted features
    model_id: str = "microsoft/wavlm-large"
    target_sr: int = 16000
    device: str = "auto"       # "auto", "cuda", or "cpu"
    splits: tuple = ("train", "val", "test")


def parse_args() -> Config:
    """Parse command-line arguments and build a Config object."""
    parser = argparse.ArgumentParser(
        description="Extract full-sequence WavLM-Large audio features "
                     "(no pooling) for the BAH dataset."
    )
    parser.add_argument(
        "--data-root",
        type=str,
        required=True,
        help="Root directory of the dataset. Expected to contain "
             "an 'audio/' folder and a 'split/' folder unless overridden.",
    )
    parser.add_argument(
        "--audio-dir",
        type=str,
        default=None,
        help="Directory containing audio files (default: <data-root>/audio).",
    )
    parser.add_argument(
        "--split-dir",
        type=str,
        default=None,
        help="Directory containing split .txt files (default: <data-root>/split).",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Output directory for extracted features "
             "(default: <data-root>/features_extract/wavlm_full).",
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default="microsoft/wavlm-large",
        help="HuggingFace model identifier for WavLM.",
    )
    parser.add_argument(
        "--target-sr",
        type=int,
        default=16000,
        help="Target sample rate expected by WavLM.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="Device to run the model on.",
    )
    parser.add_argument(
        "--splits",
        type=str,
        nargs="+",
        default=["train", "val", "test"],
        help="Which dataset splits to process.",
    )

    args = parser.parse_args()

    audio_dir = args.audio_dir or f"{args.data_root}/audio"
    split_dir = args.split_dir or f"{args.data_root}/split"
    out_dir = args.out_dir or f"{args.data_root}/features_extract/wavlm_full"

    return Config(
        data_root=args.data_root,
        audio_dir=audio_dir,
        split_dir=split_dir,
        out_dir=out_dir,
        model_id=args.model_id,
        target_sr=args.target_sr,
        device=args.device,
        splits=tuple(args.splits),
    )

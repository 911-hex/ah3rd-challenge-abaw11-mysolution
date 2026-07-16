"""
Configuration module for F2LLM text feature extraction.

All paths are configurable via command-line arguments (see main.py --help).
No machine-specific or personal paths are hardcoded here, so the project
runs correctly right after cloning on any machine.
"""

import argparse
from dataclasses import dataclass


@dataclass
class Config:
    """Runtime configuration for the extraction pipeline."""

    data_root: str          # Root directory of the dataset (contains split/)
    split_dir: str            # Directory containing split definition files (train.txt, val.txt, test.txt)
    out_dir: str                 # Output directory for extracted features
    model_id: str = "codefuse-ai/F2LLM-v2-0.6B"
    max_length: int = 512          # Max token length for F2LLM
    device: str = "auto"             # "auto", "cuda", or "cpu"
    splits: tuple = ("train", "val", "test")


def parse_args() -> Config:
    """Parse command-line arguments and build a Config object."""
    parser = argparse.ArgumentParser(
        description="Extract full-sequence F2LLM text features "
                     "(no pooling) for the BAH dataset."
    )
    parser.add_argument(
        "--data-root",
        type=str,
        required=True,
        help="Root directory of the dataset. Expected to contain "
             "a 'split/' folder unless overridden.",
    )
    parser.add_argument(
        "--split-dir",
        type=str,
        default=None,
        help="Directory containing split .txt files (default: <data-root>/split). "
             "Each line must be: video_path,label,text",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Output directory for extracted features "
             "(default: <data-root>/features_extract/f2llm_full).",
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default="codefuse-ai/F2LLM-v2-0.6B",
        help="HuggingFace model identifier for F2LLM.",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=512,
        help="Maximum token length passed to the F2LLM tokenizer.",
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

    split_dir = args.split_dir or f"{args.data_root}/split"
    out_dir = args.out_dir or f"{args.data_root}/features_extract/f2llm_full"

    return Config(
        data_root=args.data_root,
        split_dir=split_dir,
        out_dir=out_dir,
        model_id=args.model_id,
        max_length=args.max_length,
        device=args.device,
        splits=tuple(args.splits),
    )

"""
Configuration module for test-set F2LLM text feature extraction.

Same logic as feature_extraction/text, applied to the official BAH
private test set. The test set is unlabeled and only a single "test"
split is processed by default.
"""

import argparse
from dataclasses import dataclass


@dataclass
class Config:
    """Runtime configuration for the test-set text extraction pipeline."""

    test_root: str          # Root directory of the official test set
    split_dir: str             # Directory containing split/test.txt
    out_dir: str                  # Output directory for extracted features
    model_id: str = "codefuse-ai/F2LLM-v2-0.6B"
    max_length: int = 512
    device: str = "auto"
    split_name: str = "test"


def parse_args() -> Config:
    """Parse command-line arguments and build a Config object."""
    parser = argparse.ArgumentParser(
        description="Extract full-sequence F2LLM text features "
                     "(no pooling) for the official BAH private test set."
    )
    parser.add_argument(
        "--test-root",
        type=str,
        required=True,
        help="Root directory of the official test set. Expected to contain "
             "a 'split/' folder unless overridden.",
    )
    parser.add_argument(
        "--split-dir",
        type=str,
        default=None,
        help="Directory containing split/test.txt (default: <test-root>/split). "
             "Each line must be: video_path,label,text",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Output directory for extracted features "
             "(default: <test-root>/features_extract/f2llm_full).",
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
        "--split-name",
        type=str,
        default="test",
        help="Name of the split file to process (without .txt).",
    )

    args = parser.parse_args()

    split_dir = args.split_dir or f"{args.test_root}/split"
    out_dir = args.out_dir or f"{args.test_root}/features_extract/f2llm_full"

    return Config(
        test_root=args.test_root,
        split_dir=split_dir,
        out_dir=out_dir,
        model_id=args.model_id,
        max_length=args.max_length,
        device=args.device,
        split_name=args.split_name,
    )

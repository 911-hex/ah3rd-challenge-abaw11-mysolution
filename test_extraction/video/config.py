"""
Configuration module for test-set VideoMAE V2 feature extraction.

Same logic as feature_extraction/video, applied to the official BAH
private test set. The test set is unlabeled and only a single "test"
split is processed by default.
"""

import argparse
from dataclasses import dataclass


@dataclass
class Config:
    """Runtime configuration for the test-set video extraction pipeline."""

    test_root: str          # Root directory of the official test set
    faces_dir: str             # Directory containing per-video extracted face frames
    split_dir: str                # Directory containing split/test.txt
    out_dir: str                     # Output directory for extracted features
    model_id: str = "OpenGVLab/VideoMAEv2-Base"
    valid_size: tuple = (256, 256)
    chunk_size: int = 16
    device: str = "auto"
    split_name: str = "test"


def parse_args() -> Config:
    """Parse command-line arguments and build a Config object."""
    parser = argparse.ArgumentParser(
        description="Extract full-sequence VideoMAE V2 video features "
                     "(no pooling) for the official BAH private test set."
    )
    parser.add_argument(
        "--test-root",
        type=str,
        required=True,
        help="Root directory of the official test set. Expected to contain "
             "a 'cropped-aligned-faces/' folder and a 'split/' folder "
             "unless overridden.",
    )
    parser.add_argument(
        "--faces-dir",
        type=str,
        default=None,
        help="Directory containing per-video face frames "
             "(default: <test-root>/cropped-aligned-faces).",
    )
    parser.add_argument(
        "--split-dir",
        type=str,
        default=None,
        help="Directory containing split/test.txt (default: <test-root>/split).",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Output directory for extracted features "
             "(default: <test-root>/features_extract/videomae_v2_full).",
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default="OpenGVLab/VideoMAEv2-Base",
        help="HuggingFace model identifier for VideoMAE V2.",
    )
    parser.add_argument(
        "--valid-size",
        type=int,
        nargs=2,
        default=[256, 256],
        metavar=("WIDTH", "HEIGHT"),
        help="Expected frame size for a face crop to be considered valid.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=16,
        help="Number of frames per chunk (fixed input length required by VideoMAE V2).",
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

    faces_dir = args.faces_dir or f"{args.test_root}/cropped-aligned-faces"
    split_dir = args.split_dir or f"{args.test_root}/split"
    out_dir = args.out_dir or f"{args.test_root}/features_extract/videomae_v2_full"

    return Config(
        test_root=args.test_root,
        faces_dir=faces_dir,
        split_dir=split_dir,
        out_dir=out_dir,
        model_id=args.model_id,
        valid_size=tuple(args.valid_size),
        chunk_size=args.chunk_size,
        device=args.device,
        split_name=args.split_name,
    )

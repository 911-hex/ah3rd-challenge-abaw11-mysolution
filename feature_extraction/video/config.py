"""
Configuration module for VideoMAE V2 feature extraction.

All paths are configurable via command-line arguments (see main.py --help).
No machine-specific or personal paths are hardcoded here, so the project
runs correctly right after cloning on any machine.
"""

import argparse
from dataclasses import dataclass


@dataclass
class Config:
    """Runtime configuration for the extraction pipeline."""

    data_root: str          # Root directory of the dataset (contains cropped-aligned-faces/ and split/)
    faces_dir: str            # Directory containing per-video extracted face frames
    split_dir: str              # Directory containing split definition files (train.txt, val.txt, test.txt)
    out_dir: str                  # Output directory for extracted features
    model_id: str = "OpenGVLab/VideoMAEv2-Base"
    valid_size: tuple = (256, 256)   # Expected frame size for valid crops
    chunk_size: int = 16              # Frames per chunk required by VideoMAE V2
    device: str = "auto"                # "auto", "cuda", or "cpu"
    splits: tuple = ("train", "val", "test")


def parse_args() -> Config:
    """Parse command-line arguments and build a Config object."""
    parser = argparse.ArgumentParser(
        description="Extract full-sequence VideoMAE V2 video features "
                     "(no pooling) for the BAH dataset."
    )
    parser.add_argument(
        "--data-root",
        type=str,
        required=True,
        help="Root directory of the dataset. Expected to contain "
             "a 'cropped-aligned-faces/' folder and a 'split/' folder "
             "unless overridden.",
    )
    parser.add_argument(
        "--faces-dir",
        type=str,
        default=None,
        help="Directory containing per-video face frames "
             "(default: <data-root>/cropped-aligned-faces).",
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
             "(default: <data-root>/features_extract/videomae_v2_full).",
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
        "--splits",
        type=str,
        nargs="+",
        default=["train", "val", "test"],
        help="Which dataset splits to process.",
    )

    args = parser.parse_args()

    faces_dir = args.faces_dir or f"{args.data_root}/cropped-aligned-faces"
    split_dir = args.split_dir or f"{args.data_root}/split"
    out_dir = args.out_dir or f"{args.data_root}/features_extract/videomae_v2_full"

    return Config(
        data_root=args.data_root,
        faces_dir=faces_dir,
        split_dir=split_dir,
        out_dir=out_dir,
        model_id=args.model_id,
        valid_size=tuple(args.valid_size),
        chunk_size=args.chunk_size,
        device=args.device,
        splits=tuple(args.splits),
    )

"""
Configuration module for audio-from-video extraction (ffmpeg).

All paths are configurable via command-line arguments (see main.py --help).
No machine-specific or personal paths are hardcoded here, so the project
runs correctly right after cloning on any machine.
"""

import argparse
from dataclasses import dataclass


@dataclass
class Config:
    """Runtime configuration for the audio extraction pipeline."""

    data_root: str      # Root directory of the dataset (contains videos and split/)
    split_dir: str        # Directory containing split definition files
    out_dir: str             # Output directory for extracted .wav files
    sample_rate: int = 16000   # Output sample rate (must match feature_extraction/audio TARGET_SR)
    channels: int = 1            # Output channel count (1 = mono)
    audio_codec: str = "pcm_s16le"
    overwrite: bool = False
    splits: tuple = ("train", "val", "test")


def parse_args() -> Config:
    """Parse command-line arguments and build a Config object."""
    parser = argparse.ArgumentParser(
        description="Extract mono 16kHz WAV audio from BAH dataset videos using ffmpeg."
    )
    parser.add_argument(
        "--data-root",
        type=str,
        required=True,
        help="Root directory of the dataset. Video paths listed in the split "
             "files are resolved relative to this directory.",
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
        help="Output directory for extracted .wav files "
             "(default: <data-root>/audio). Files are written to "
             "<out-dir>/<split>/<video_name>.wav to match the layout "
             "expected by feature_extraction/audio.",
    )
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=16000,
        help="Output sample rate in Hz. Must match TARGET_SR in "
             "feature_extraction/audio (default: 16000).",
    )
    parser.add_argument(
        "--channels",
        type=int,
        default=1,
        help="Number of output audio channels (1 = mono).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-extract audio even if the output .wav file already exists.",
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
    out_dir = args.out_dir or f"{args.data_root}/audio"

    return Config(
        data_root=args.data_root,
        split_dir=split_dir,
        out_dir=out_dir,
        sample_rate=args.sample_rate,
        channels=args.channels,
        overwrite=args.overwrite,
        splits=tuple(args.splits),
    )

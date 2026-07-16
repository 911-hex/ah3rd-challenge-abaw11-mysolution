"""
Configuration module for the test-set audio-from-video extraction.

Unlike the train/val preprocessing (which iterates a split file), the
official private test set is organized as a nested directory tree:

    Videos/<ID>/<Visit>/*.mp4

This script mirrors that exact tree under an output audio directory,
converting each *_Video.mp4 into a *_Audio.wav sibling file. All paths
are configurable via CLI arguments - nothing is hardcoded.
"""

import argparse
from dataclasses import dataclass


@dataclass
class Config:
    """Runtime configuration for the mirrored audio extraction pipeline."""

    source_dir: str        # Root directory of the video tree, e.g. <test_root>/Videos
    target_dir: str           # Root directory to mirror audio into, e.g. <test_root>/audio
    video_suffix: str = "_Video.mp4"
    audio_suffix: str = "_Audio.wav"
    sample_rate: int = 16000
    channels: int = 1
    audio_codec: str = "pcm_s16le"
    overwrite: bool = False


def parse_args() -> Config:
    """Parse command-line arguments and build a Config object."""
    parser = argparse.ArgumentParser(
        description="Mirror a Videos/<ID>/<Visit>/*.mp4 tree into "
                     "audio/<ID>/<Visit>/*.wav using ffmpeg (test set layout)."
    )
    parser.add_argument(
        "--source-dir",
        type=str,
        required=True,
        help="Root directory of the video tree (e.g. <test_root>/Videos).",
    )
    parser.add_argument(
        "--target-dir",
        type=str,
        required=True,
        help="Root directory to mirror the audio tree into (e.g. <test_root>/audio).",
    )
    parser.add_argument(
        "--video-suffix",
        type=str,
        default="_Video.mp4",
        help="Suffix identifying a video file to convert.",
    )
    parser.add_argument(
        "--audio-suffix",
        type=str,
        default="_Audio.wav",
        help="Suffix used for the corresponding output audio file.",
    )
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=16000,
        help="Output sample rate in Hz. Must match TARGET_SR in "
             "feature_extraction/audio and test_extraction/audio.",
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

    args = parser.parse_args()

    return Config(
        source_dir=args.source_dir,
        target_dir=args.target_dir,
        video_suffix=args.video_suffix,
        audio_suffix=args.audio_suffix,
        sample_rate=args.sample_rate,
        channels=args.channels,
        overwrite=args.overwrite,
    )

"""
Configuration module for test-set WavLM audio feature extraction.

The official test set mirrors its video structure for audio:
    Videos/<ID>/<Visit>/<...>_Video.mp4  ->  audio/<ID>/<Visit>/<...>_Audio.wav

so the audio path for a given entry in split/test.txt is derived from the
video path itself, by replacing a video subdirectory/suffix with the
corresponding audio subdirectory/suffix. This differs from the train/val
layout (feature_extraction/audio), where audio lives under a flat
<audio_dir>/<split>/<video_name>.wav structure.
"""

import argparse
from dataclasses import dataclass


@dataclass
class Config:
    """Runtime configuration for the test-set audio extraction pipeline."""

    test_root: str          # Root directory of the official test set
    split_dir: str            # Directory containing split/test.txt
    out_dir: str                 # Output directory for extracted features
    video_subdir: str = "Videos"    # Subdirectory name used for videos in split paths
    audio_subdir: str = "audio"       # Subdirectory name used for the mirrored audio tree
    video_suffix: str = "_Video.mp4"
    audio_suffix: str = "_Audio.wav"
    model_id: str = "microsoft/wavlm-large"
    target_sr: int = 16000
    device: str = "auto"
    split_name: str = "test"


def parse_args() -> Config:
    """Parse command-line arguments and build a Config object."""
    parser = argparse.ArgumentParser(
        description="Extract full-sequence WavLM-Large audio features "
                     "(no pooling) for the official BAH private test set."
    )
    parser.add_argument(
        "--test-root",
        type=str,
        required=True,
        help="Root directory of the official test set. Expected to contain "
             "an audio tree mirroring the video tree, and a 'split/' folder.",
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
             "(default: <test-root>/features_extract/wavlm_full).",
    )
    parser.add_argument(
        "--video-subdir",
        type=str,
        default="Videos",
        help="Subdirectory name identifying the video tree in split paths.",
    )
    parser.add_argument(
        "--audio-subdir",
        type=str,
        default="audio",
        help="Subdirectory name identifying the mirrored audio tree.",
    )
    parser.add_argument(
        "--video-suffix",
        type=str,
        default="_Video.mp4",
        help="Suffix identifying a video file path.",
    )
    parser.add_argument(
        "--audio-suffix",
        type=str,
        default="_Audio.wav",
        help="Suffix used for the corresponding audio file.",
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
        "--split-name",
        type=str,
        default="test",
        help="Name of the split file to process (without .txt).",
    )

    args = parser.parse_args()

    split_dir = args.split_dir or f"{args.test_root}/split"
    out_dir = args.out_dir or f"{args.test_root}/features_extract/wavlm_full"

    return Config(
        test_root=args.test_root,
        split_dir=split_dir,
        out_dir=out_dir,
        video_subdir=args.video_subdir,
        audio_subdir=args.audio_subdir,
        video_suffix=args.video_suffix,
        audio_suffix=args.audio_suffix,
        model_id=args.model_id,
        target_sr=args.target_sr,
        device=args.device,
        split_name=args.split_name,
    )

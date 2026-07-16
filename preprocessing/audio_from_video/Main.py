"""
Entry point for extracting mono WAV audio from BAH dataset videos using ffmpeg.

This is a preprocessing step that must run BEFORE feature_extraction/audio:
    video/*.mp4  -->  [this script]  -->  audio/*.wav  -->  feature_extraction/audio

Usage:
    python main.py --data-root /path/to/BAH

The dataset root is expected to contain:
    <data-root>/split/{split}.txt   (each line starts with a video path)
    video files referenced by the split files, resolved relative to <data-root>

Extracted audio is saved to:
    <data-root>/audio/{split}/{video_name}.wav
(unless --out-dir is provided)
"""

from config import parse_args
from extract_audio import check_ffmpeg_available, extract_split, verify_split


def main():
    cfg = parse_args()
    check_ffmpeg_available()

    print(f"\n{'=' * 65}")
    print("  Audio Extraction from Video (ffmpeg)")
    print(f"  Sample rate : {cfg.sample_rate} Hz")
    print(f"  Channels    : {cfg.channels}")
    print(f"  Output      : {cfg.out_dir}")
    print(f"{'=' * 65}\n")

    for split in cfg.splits:
        print(f"=== {split.upper()} ===")
        extract_split(cfg, split)

    print(f"\n{'=' * 65}")
    print("  VERIFICATION")
    print(f"{'=' * 65}")
    for split in cfg.splits:
        verify_split(cfg, split)

    print("\nAudio extraction complete.")


if __name__ == "__main__":
    main()

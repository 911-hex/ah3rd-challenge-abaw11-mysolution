"""
Entry point for mirroring the official private test set's video tree into
a matching mono WAV audio tree, using ffmpeg.

This is a preprocessing step that must run BEFORE test_extraction/audio:
    Videos/<ID>/<Visit>/*.mp4  -->  [this script]  -->  audio/<ID>/<Visit>/*.wav

Usage:
    python main.py --source-dir /path/to/test_set/Videos \\
                    --target-dir /path/to/test_set/audio
"""

from config import parse_args
from extract_audio import check_ffmpeg_available, mirror_tree, verify_tree


def main():
    cfg = parse_args()
    check_ffmpeg_available()

    print(f"\n{'=' * 65}")
    print("  Test Set Audio Extraction from Video (ffmpeg, mirrored tree)")
    print(f"  Source      : {cfg.source_dir}")
    print(f"  Target      : {cfg.target_dir}")
    print(f"  Sample rate : {cfg.sample_rate} Hz")
    print(f"  Channels    : {cfg.channels}")
    print(f"{'=' * 65}\n")

    mirror_tree(cfg)

    print(f"\n{'=' * 65}")
    print("  VERIFICATION")
    print(f"{'=' * 65}")
    verify_tree(cfg)

    print("\nAudio extraction complete.")


if __name__ == "__main__":
    main()

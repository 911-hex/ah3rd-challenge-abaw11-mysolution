"""
Audio extraction from video using ffmpeg.
"""

import os
import shutil
import subprocess

from config import Config


def check_ffmpeg_available():
    """Raise a clear error if ffmpeg is not installed / not on PATH."""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError(
            "ffmpeg was not found on PATH. Install it first, e.g.:\n"
            "  Ubuntu/Debian : sudo apt-get install ffmpeg\n"
            "  macOS (brew)  : brew install ffmpeg"
        )


def read_split(split_dir: str, split_name: str):
    """
    Read a split definition file (split/{split_name}.txt).

    Each line is expected to start with a video path, e.g.: video_path,label[,text]

    Returns:
        list of video paths (relative to data_root)
    """
    path = os.path.join(split_dir, f"{split_name}.txt")
    video_paths = []

    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            video_path = line.split(",", 2)[0].strip()
            video_paths.append(video_path)

    return video_paths


def extract_audio_file(video_path: str, audio_path: str, cfg: Config) -> bool:
    """
    Extract mono WAV audio from a single video file using ffmpeg.

    Returns:
        True on success, False otherwise.
    """
    cmd = [
        "ffmpeg",
        "-i", video_path,
        "-vn",
        "-acodec", cfg.audio_codec,
        "-ar", str(cfg.sample_rate),
        "-ac", str(cfg.channels),
        audio_path,
        "-y",
        "-loglevel", "quiet",
    ]
    result = subprocess.run(cmd)
    return result.returncode == 0


def extract_split(cfg: Config, split_name: str):
    """
    Extract audio for every video listed in one split file.
    Videos whose .wav output already exists are skipped unless
    `cfg.overwrite` is set.
    """
    output_dir = os.path.join(cfg.out_dir, split_name)
    os.makedirs(output_dir, exist_ok=True)

    video_paths = read_split(cfg.split_dir, split_name)
    total = len(video_paths)

    success = skipped = failed = missing = 0

    for i, video_path in enumerate(video_paths):
        full_video_path = os.path.join(cfg.data_root, video_path)

        video_name = os.path.basename(video_path)
        audio_name = os.path.splitext(video_name)[0] + ".wav"
        audio_path = os.path.join(output_dir, audio_name)

        if not os.path.exists(full_video_path):
            print(f"  [{split_name}] {i + 1}/{total} missing video: {video_path}")
            missing += 1
            continue

        if os.path.exists(audio_path) and not cfg.overwrite:
            print(f"  [{split_name}] {i + 1}/{total} already extracted: {audio_name}")
            skipped += 1
            continue

        ok = extract_audio_file(full_video_path, audio_path, cfg)
        if ok:
            print(f"  [{split_name}] {i + 1}/{total} done: {audio_name}")
            success += 1
        else:
            print(f"  [{split_name}] {i + 1}/{total} FAILED: {audio_name}")
            failed += 1

    print(f"\n  {'-' * 60}")
    print(f"  Split {split_name} done")
    print(f"  Extracted: {success}/{total} | Skipped: {skipped}/{total} | "
          f"Failed: {failed}/{total} | Missing video: {missing}/{total}")
    print(f"  {'-' * 60}\n")


def verify_split(cfg: Config, split_name: str):
    """Report how many .wav files exist for a split, compared to the split file."""
    output_dir = os.path.join(cfg.out_dir, split_name)
    if not os.path.exists(output_dir):
        print(f"  {split_name}: output directory not found ({output_dir})")
        return

    video_paths = read_split(cfg.split_dir, split_name)
    wav_count = len([f for f in os.listdir(output_dir) if f.endswith(".wav")])

    print(f"  {split_name}: {wav_count}/{len(video_paths)} .wav files present")

"""
Mirror a nested video directory tree into a matching audio directory tree,
converting each video to mono WAV audio with ffmpeg.
"""

import shutil
import subprocess
from pathlib import Path

from config import Config


def check_ffmpeg_available():
    """Raise a clear error if ffmpeg is not installed / not on PATH."""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError(
            "ffmpeg was not found on PATH. Install it first, e.g.:\n"
            "  Ubuntu/Debian : sudo apt-get install ffmpeg\n"
            "  macOS (brew)  : brew install ffmpeg"
        )


def extract_audio_file(video_file: Path, output_path: Path, cfg: Config) -> bool:
    """Extract mono WAV audio from a single video file using ffmpeg."""
    cmd = [
        "ffmpeg",
        "-i", str(video_file),
        "-vn",
        "-acodec", cfg.audio_codec,
        "-ar", str(cfg.sample_rate),
        "-ac", str(cfg.channels),
        str(output_path),
        "-y",
        "-loglevel", "quiet",
    ]
    result = subprocess.run(cmd)
    return result.returncode == 0


def mirror_tree(cfg: Config):
    """
    Walk <source_dir>/<ID>/<Visit>/*.mp4 and produce the mirrored
    <target_dir>/<ID>/<Visit>/*.wav tree.
    """
    source_dir = Path(cfg.source_dir)
    target_dir = Path(cfg.target_dir)

    if not source_dir.exists():
        raise FileNotFoundError(f"Source directory not found: {source_dir}")

    n_videos = n_success = n_skipped = n_failed = 0

    for id_folder in sorted(p for p in source_dir.iterdir() if p.is_dir()):
        for visit_folder in sorted(p for p in id_folder.iterdir() if p.is_dir()):
            relative_path = visit_folder.relative_to(source_dir)
            target_folder = target_dir / relative_path
            target_folder.mkdir(parents=True, exist_ok=True)

            for video_file in sorted(visit_folder.glob("*.mp4")):
                n_videos += 1
                audio_filename = video_file.name.replace(cfg.video_suffix, cfg.audio_suffix)
                if audio_filename == video_file.name:
                    # Fallback if the exact suffix pattern doesn't match
                    audio_filename = video_file.stem + cfg.audio_suffix

                output_path = target_folder / audio_filename

                if output_path.exists() and not cfg.overwrite:
                    print(f"  skip (exists): {relative_path}/{audio_filename}")
                    n_skipped += 1
                    continue

                print(f"  extracting: {relative_path}/{video_file.name} -> {audio_filename}")
                ok = extract_audio_file(video_file, output_path, cfg)
                if ok:
                    n_success += 1
                else:
                    print(f"  FAILED: {relative_path}/{video_file.name}")
                    n_failed += 1

    print(f"\n  {'-' * 60}")
    print(f"  Videos found : {n_videos}")
    print(f"  Extracted    : {n_success}")
    print(f"  Skipped      : {n_skipped}")
    print(f"  Failed       : {n_failed}")
    print(f"  {'-' * 60}")


def verify_tree(cfg: Config):
    """Count how many .wav files exist under the mirrored target tree."""
    target_dir = Path(cfg.target_dir)
    if not target_dir.exists():
        print(f"  Target directory not found: {target_dir}")
        return

    wav_count = sum(1 for _ in target_dir.rglob("*.wav"))
    print(f"  {wav_count} .wav files found under {target_dir}")

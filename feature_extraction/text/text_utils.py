"""
Dataset split utilities for the text modality.

The split files for the text modality carry an extra column compared to
the audio/video splits: video_path,label,text
"""

import os


def read_split(split_dir: str, split_name: str):
    """
    Read a split definition file (split/{split_name}.txt).

    Each line is expected to be formatted as: video_path,label,text

    Returns:
        (video_paths, labels, texts)
    """
    path = os.path.join(split_dir, f"{split_name}.txt")
    video_paths, labels, texts = [], [], []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.strip():
                continue
            parts = line.split(",", 2)
            if len(parts) < 3:
                continue
            video_paths.append(parts[0].strip())
            labels.append(int(parts[1].strip()))
            texts.append(parts[2].strip())

    return video_paths, labels, texts


def video_id(video_path: str) -> str:
    """Derive a unique, filesystem-safe identifier from a video path."""
    return os.path.basename(video_path).replace(".mp4", "").replace(".avi", "")

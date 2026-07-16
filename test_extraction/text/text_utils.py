"""
Split-file utilities for the text modality of the unlabeled test set.
"""

import os


def read_split(split_dir: str, split_name: str):
    """
    Read a test split definition file (split/{split_name}.txt).

    Each line is expected to be formatted as: video_path,label,text
    The label column is ignored and replaced with a 0 placeholder, since
    the official test set is unlabeled.

    Returns:
        (video_paths, labels, texts) where labels are all 0 placeholders.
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
            labels.append(0)  # placeholder - test set is unlabeled
            texts.append(parts[2].strip())

    return video_paths, labels, texts


def video_id(video_path: str) -> str:
    """Derive a unique, filesystem-safe identifier from a video path."""
    return os.path.basename(video_path).replace(".mp4", "").replace(".avi", "")

"""
Video frame loading, chunking, and split-file utilities for the
unlabeled test set.
"""

import os

from PIL import Image


def read_split(split_dir: str, split_name: str):
    """
    Read a test split definition file (split/{split_name}.txt).

    The test set is unlabeled: any label column present in the file is
    ignored and replaced with a 0 placeholder.

    Returns:
        (video_paths, labels) where labels are all 0 placeholders.
    """
    path = os.path.join(split_dir, f"{split_name}.txt")
    video_paths, labels = [], []

    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            video_path = line.split(",", 2)[0].strip()
            video_paths.append(video_path)
            labels.append(0)  # placeholder - test set is unlabeled

    return video_paths, labels


def load_all_frames(faces_dir: str, video_path: str, valid_size=(256, 256)):
    """
    Load ALL valid frames for a video. No sampling is performed -
    every frame matching `valid_size` is kept.

    Returns:
        list of PIL.Image (RGB)
    """
    frames_dir = os.path.join(faces_dir, video_path)
    if not os.path.exists(frames_dir):
        return []

    frame_files = sorted(
        f for f in os.listdir(frames_dir)
        if f.lower().endswith((".jpg", ".png"))
    )

    frames = []
    for fname in frame_files:
        fpath = os.path.join(frames_dir, fname)
        try:
            img = Image.open(fpath).convert("RGB")
            if img.size == valid_size:
                frames.append(img)
        except Exception:
            continue

    return frames


def make_chunks(frames, chunk_size=16):
    """
    Split a list of frames into chunks of `chunk_size` frames.

    If the number of frames is not divisible by `chunk_size`, the last
    chunk is padded by repeating its last frame. No frame is dropped.

    Returns:
        list of lists of PIL.Image
    """
    chunks = []
    total = len(frames)

    for start in range(0, total, chunk_size):
        chunk = frames[start:start + chunk_size]

        if len(chunk) < chunk_size:
            last_frame = chunk[-1]
            while len(chunk) < chunk_size:
                chunk.append(last_frame)

        chunks.append(chunk)

    return chunks

"""
Audio loading and dataset split utilities.
"""

import os
from math import gcd

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


def read_split(split_dir: str, split_name: str):
    """
    Read a split definition file (split/{split_name}.txt).

    Each line is expected to be formatted as: video_path,label[,extra]

    Returns:
        (video_paths, labels)
    """
    path = os.path.join(split_dir, f"{split_name}.txt")
    video_paths, labels = [], []

    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(",", 2)
            video_paths.append(parts[0].strip())
            labels.append(int(parts[1].strip()))

    return video_paths, labels


def get_audio_path(audio_dir: str, video_path: str, split: str) -> str:
    """
    Build the path to the audio (.wav) file matching a video entry.

    Expected layout: {audio_dir}/{split}/{video_name}.wav
    """
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    return os.path.join(audio_dir, split, f"{video_name}.wav")


def load_waveform(audio_path: str, target_sr: int):
    """
    Load an audio file as a mono waveform resampled to `target_sr`.

    Returns:
        (waveform, sample_rate) where waveform is a 1D float32 numpy array.
    """
    waveform, sr = sf.read(audio_path, always_2d=True)  # (T, C)

    # Downmix to mono if needed
    if waveform.shape[1] > 1:
        waveform = waveform.mean(axis=1)
    else:
        waveform = waveform[:, 0]

    # Resample if needed
    if sr != target_sr:
        g = gcd(target_sr, sr)
        up = target_sr // g
        down = sr // g
        waveform = resample_poly(waveform, up, down).astype(np.float32)

    return waveform.astype(np.float32), target_sr

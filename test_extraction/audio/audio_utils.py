"""
Audio loading and split-file utilities for the unlabeled test set.
"""

import os
from math import gcd

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from config import Config


def read_split(split_dir: str, split_name: str):
    """
    Read a test split definition file (split/{split_name}.txt).

    The test set is unlabeled: any label column present in the file is
    ignored and replaced with a 0 placeholder, matching the official
    submission format expectations.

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


def get_audio_path(video_path: str, cfg: Config) -> str:
    """
    Derive the mirrored audio path from a video path.

    Example:
        Videos/82778/Visite_1/82778_Question_1_..._Video.mp4
        -> <test_root>/audio/82778/Visite_1/82778_Question_1_..._Audio.wav
    """
    audio_rel = video_path.replace(f"{cfg.video_subdir}/", f"{cfg.audio_subdir}/")
    if cfg.video_suffix in audio_rel:
        audio_rel = audio_rel.replace(cfg.video_suffix, cfg.audio_suffix)
    else:
        audio_rel = audio_rel.replace(".mp4", cfg.audio_suffix)

    return os.path.join(cfg.test_root, audio_rel)


def load_waveform(audio_path: str, target_sr: int):
    """
    Load an audio file as a mono waveform resampled to `target_sr`.

    Returns:
        (waveform, sample_rate) where waveform is a 1D float32 numpy array.
    """
    waveform, sr = sf.read(audio_path, always_2d=True)
    waveform = waveform.mean(axis=1) if waveform.shape[1] > 1 else waveform[:, 0]

    if sr != target_sr:
        g = gcd(target_sr, sr)
        waveform = resample_poly(waveform, target_sr // g, sr // g).astype(np.float32)

    return waveform.astype(np.float32), target_sr

"""
Feature caching and Dataset/collate utilities.

This module preserves the exact data-loading and sequence-length
normalization logic of the original script:
    - annotated splits (train/val/test) are cached once from the .pt
      index files produced by feature_extraction/,
    - the official private test set is loaded from the .pt index files
      produced by test_extraction/,
    - `uniform_sample` performs the same linear resampling to a fixed
      number of tokens (N_VIDEO, N_AUDIO) as the original script - no
      change to the resampling algorithm.

Text sequences are NOT resampled to a fixed length (they keep their
variable length and are padded per-batch in the collate functions),
matching the original script.
"""

import os

import torch
from torch.utils.data import Dataset

from config import Config


def uniform_sample(tokens: torch.Tensor, n: int) -> torch.Tensor:
    """
    Resample a (T, D) token sequence to exactly `n` tokens along dim 0.

    - If T == n: returned unchanged.
    - If T > n: uniformly subsampled via linear interpolation of indices.
    - If T < n: the sequence is tiled and then uniformly subsampled,
      so every original token contributes and no index is out of range.

    Identical to the original script's `uniform_sample`.
    """
    T = tokens.shape[0]
    if T == n:
        return tokens
    if T > n:
        indices = torch.linspace(0, T - 1, n).long()
        return tokens[indices]
    repeat = (n // T) + 1
    tokens_rep = tokens.repeat(repeat, 1)
    indices = torch.linspace(0, repeat * T - 1, n).long()
    return tokens_rep[indices]


class FeatureCaches:
    """
    Holds the in-memory index/feature caches for the annotated splits
    (train/val/test), loaded once and reused across Dataset instances.

    Equivalent to the original script's global TEXT_CACHE / VIDEO_CACHE /
    AUDIO_CACHE dictionaries, wrapped in a class instead of module-level
    globals for cleaner dependency injection.
    """

    def __init__(self):
        self.text = {}
        self.video = {}
        self.audio = {}

    def load_annotated(self, bah_feat_dir: str, splits=("train", "val", "test")):
        print("  Loading global caches (annotated splits)...")
        for split in splits:
            text_path = os.path.join(bah_feat_dir, "f2llm_full", f"{split}_index.pt")
            video_path = os.path.join(bah_feat_dir, "videomae_v2_full", f"{split}_index.pt")
            audio_path = os.path.join(bah_feat_dir, "wavlm_full", f"{split}.pt")

            self.text[split] = torch.load(text_path)
            self.video[split] = torch.load(video_path)
            self.audio[split] = torch.load(audio_path)
            print(f"    -> split {split:<5} cached.")


class BAHDataset(Dataset):
    """
    Dataset over an annotated split (train/val/test), built from the
    cached feature indices. Identical sample-building logic to the
    original script's BAHDataset.
    """

    def __init__(self, split: str, caches: FeatureCaches, cfg: Config):
        audio_data = caches.audio[split]
        text_index = caches.text[split]
        video_index = caches.video[split]

        self.samples = []
        for vp in text_index.keys():
            if vp not in video_index or vp not in audio_data:
                continue
            try:
                text = torch.load(text_index[vp]["file"])["tokens"].float()
                video = uniform_sample(
                    torch.load(video_index[vp]["file"])["tokens"].float(), cfg.n_video
                )
                audio = uniform_sample(audio_data[vp]["tokens"].float(), cfg.n_audio)
                label = text_index[vp].get("label", -1.0)
                if label is None:
                    label = -1.0
                self.samples.append((text, video, audio, label))
            except Exception:
                continue

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        text, video, audio, label = self.samples[idx]
        return text, video, audio, torch.tensor(label, dtype=torch.float32)


def make_collate_fn_annotated(cfg: Config):
    """Build a collate_fn closed over the configured feature dimensions."""

    def collate_fn_annotated(batch):
        texts, videos, audios, labels = zip(*batch)
        max_nt = max(t.shape[0] for t in texts)
        text_pad = torch.zeros(len(texts), max_nt, cfg.d_text)
        text_mask = torch.zeros(len(texts), max_nt, dtype=torch.bool)
        for i, t in enumerate(texts):
            n = t.shape[0]
            text_pad[i, :n, :] = t
            text_mask[i, :n] = True

        video_pad = torch.stack(list(videos))
        video_mask = torch.ones(len(videos), cfg.n_video, dtype=torch.bool)
        audio_pad = torch.stack(list(audios))
        audio_mask = torch.ones(len(audios), cfg.n_audio, dtype=torch.bool)
        return text_pad, text_mask, video_pad, video_mask, audio_pad, audio_mask, torch.stack(labels)

    return collate_fn_annotated


class TestDataset(Dataset):
    """
    Dataset over the official, unlabeled private test set. Identical
    logic to the original script's TestDataset: missing entries fall
    back to a zero-filled sample (so batching and video_path ordering
    always match the official split/test.txt line order, required by
    the submission protocol).
    """

    def __init__(self, cfg: Config):
        text_index = torch.load(os.path.join(cfg.test_feat_dir, "f2llm_full", "test_index.pt"))
        video_index = torch.load(os.path.join(cfg.test_feat_dir, "videomae_v2_full", "test_index.pt"))
        audio_data = torch.load(os.path.join(cfg.test_feat_dir, "wavlm_full", "test.pt"))

        self.video_paths = []
        with open(cfg.split_file) as f:
            for line in f:
                line = line.strip()
                if line:
                    self.video_paths.append(line.split(",", 2)[0].strip())

        self.samples = []
        for vp in self.video_paths:
            if vp not in text_index or vp not in video_index or vp not in audio_data:
                self.samples.append(None)
                continue
            try:
                text = torch.load(text_index[vp]["file"])["tokens"].float()
                video = uniform_sample(
                    torch.load(video_index[vp]["file"])["tokens"].float(), cfg.n_video
                )
                audio = uniform_sample(audio_data[vp]["tokens"].float(), cfg.n_audio)
                self.samples.append((text, video, audio))
            except Exception:
                self.samples.append(None)

        self._cfg = cfg

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        if self.samples[idx] is None:
            cfg = self._cfg
            return (
                torch.zeros(1, cfg.d_text),
                torch.zeros(cfg.n_video, cfg.d_video),
                torch.zeros(cfg.n_audio, cfg.d_audio),
            )
        return self.samples[idx]


def make_collate_fn_test(cfg: Config):
    """Build a collate_fn closed over the configured feature dimensions."""

    def collate_fn_test(batch):
        texts, videos, audios = zip(*batch)
        max_nt = max(t.shape[0] for t in texts)
        text_pad = torch.zeros(len(texts), max_nt, cfg.d_text)
        text_mask = torch.zeros(len(texts), max_nt, dtype=torch.bool)
        for i, t in enumerate(texts):
            n = t.shape[0]
            text_pad[i, :n, :] = t
            text_mask[i, :n] = True
        video_pad = torch.stack(list(videos))
        video_mask = torch.ones(len(videos), cfg.n_video, dtype=torch.bool)
        audio_pad = torch.stack(list(audios))
        audio_mask = torch.ones(len(audios), cfg.n_audio, dtype=torch.bool)
        return text_pad, text_mask, video_pad, video_mask, audio_pad, audio_mask

    return collate_fn_test

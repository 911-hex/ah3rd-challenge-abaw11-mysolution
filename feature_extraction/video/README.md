# VideoMAE V2 Full-Sequence Video Feature Extraction

Extracts the **complete** VideoMAE V2 token sequence for each video in the
BAH dataset (ABAW11 challenge), with **no pooling** (no CLS pooling, mean,
max, or aggregation). All frames and all chunk tokens are kept so they can
be used directly as Key/Value in multimodal cross-attention.

## Pipeline

1. Load **all** available face frames for a video (already cropped/aligned
   upstream - this script does not decode `.mp4` files or run face detection).
2. Split the frames into fixed-size chunks (VideoMAE V2 requires a fixed
   number of input frames per forward pass, default 16). The last chunk is
   padded by repeating its final frame so no frame is dropped.
3. Run each chunk through VideoMAE V2 and collect its full token sequence.
4. Concatenate the tokens of all chunks into `(num_tokens_total, hidden_dim)`.
5. Save **one file per video** (not one file per split), so that:
   - memory usage stays bounded on large datasets,
   - extraction can be resumed after an interruption (already extracted
     videos are automatically skipped).
6. Save a per-split index file mapping `video_path -> {file, label}`.

## Output format

Each `<split>/<video_id>.pt` file contains:

```python
{
    "tokens":      torch.Tensor,  # shape (num_tokens, hidden_dim)
    "n_frames":    int,           # frames actually used
    "n_chunks":    int,           # chunks processed
    "n_tokens":    int,
    "token_shape": tuple,
    "label":       int,
}
```

This is directly usable as `(B, num_tokens, hidden_dim)` for cross-attention
with a text or audio query.

## Project structure

```
.
├── config.py             # CLI argument parsing / configuration
├── video_utils.py         # Frame loading, chunking, split-file utilities
├── feature_extractor.py    # Model loading, extraction, verification
├── main.py                  # Entry point
└── requirements.txt
```

## Expected dataset layout

```
<data-root>/
├── cropped-aligned-faces/
│   └── <video_path>/*.jpg | *.png     # pre-extracted, pre-aligned face frames
└── split/
    ├── train.txt   # video_path,label
    ├── val.txt
    └── test.txt
```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
python main.py --data-root /path/to/BAH
```

Optional arguments:

| Argument       | Default                                         | Description                                  |
|----------------|---------------------------------------------------|------------------------------------------------|
| `--faces-dir`  | `<data-root>/cropped-aligned-faces`               | Directory with per-video face frames          |
| `--split-dir`  | `<data-root>/split`                               | Directory with split `.txt` files             |
| `--out-dir`    | `<data-root>/features_extract/videomae_v2_full`   | Output directory                              |
| `--model-id`   | `OpenGVLab/VideoMAEv2-Base`                        | HuggingFace model id                          |
| `--valid-size` | `256 256`                                          | Expected width/height for a valid face crop   |
| `--chunk-size` | `16`                                               | Frames per chunk (fixed by VideoMAE V2)       |
| `--device`     | `auto`                                             | `auto`, `cuda`, or `cpu`                      |
| `--splits`     | `train val test`                                   | Splits to process                             |

The script runs a quick sanity check on a synthetic chunk before launching
the full extraction, then processes and verifies each split in turn.

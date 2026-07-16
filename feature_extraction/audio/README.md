# WavLM-Large Full-Sequence Audio Feature Extraction

Extracts the **complete** WavLM-Large token sequence (`last_hidden_state`) for
each audio file in the BAH dataset (ABAW11 challenge), with **no pooling**
(no mean/max/CLS/attention pooling). The full temporal sequence is kept so it
can be used directly as Key/Value in multimodal cross-attention.

## Output format

For each video, the following dictionary is saved:

```python
{
    "tokens":        torch.Tensor,  # shape (Na, 1024), full token sequence
    "waveform_len":  int,           # input waveform length in samples
    "n_tokens":      int,           # number of WavLM tokens (Na)
    "hidden_dim":    int,           # hidden dimension (1024)
    "label":         int,
}
```

This is directly usable as `(B, Na, 1024)` for cross-attention with a text
query `(B, Nt, 1024)`.

## Project structure

```
.
├── config.py             # CLI argument parsing / configuration
├── audio_utils.py         # Audio loading and split-file utilities
├── feature_extractor.py    # Model loading, extraction, verification
├── main.py                  # Entry point
└── requirements.txt
```

## Expected dataset layout

```
<data-root>/
├── audio/
│   ├── train/<video_name>.wav
│   ├── val/<video_name>.wav
│   └── test/<video_name>.wav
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

| Argument       | Default                                    | Description                          |
|----------------|---------------------------------------------|---------------------------------------|
| `--audio-dir`  | `<data-root>/audio`                        | Directory with audio files            |
| `--split-dir`  | `<data-root>/split`                        | Directory with split `.txt` files     |
| `--out-dir`    | `<data-root>/features_extract/wavlm_full`  | Output directory                      |
| `--model-id`   | `microsoft/wavlm-large`                    | HuggingFace model id                  |
| `--target-sr`  | `16000`                                    | Target sample rate                    |
| `--device`     | `auto`                                     | `auto`, `cuda`, or `cpu`              |
| `--splits`     | `train val test`                           | Splits to process                     |

The script runs a quick sanity check on one file before launching the full
extraction, then processes and verifies each split in turn.

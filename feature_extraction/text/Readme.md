# F2LLM Full-Sequence Text Feature Extraction

Extracts the **complete** F2LLM token sequence for each video's associated
text in the BAH dataset (ABAW11 challenge), with **no pooling** (no
mean/max/CLS pooling). All contextualized token representations are kept
so they can be used directly as Query in multimodal cross-attention.

## Model

`codefuse-ai/F2LLM-v2-0.6B` - built on Qwen3-0.6B (decoder-only LLM),
fine-tuned for text embedding. Hidden dimension: 1024.

## Pipeline

1. Read the text associated with each video from the split file
   (`video_path,label,text`).
2. Tokenize with the official F2LLM tokenizer. No padding is applied at
   this stage - each sequence keeps its real, variable length; padding
   and attention masking are left to the training DataLoader's
   `collate_fn`.
3. Forward pass through F2LLM, keeping the full `last_hidden_state`
   (not just the final EOS summary token).
4. Save **one file per video** (not one file per split), so that:
   - memory usage stays bounded on large datasets,
   - extraction can be resumed after an interruption (already extracted
     videos are automatically skipped).
5. Save a per-split index file mapping `video_path -> {file, label}`.

## Output format

Each `<split>/<video_id>.pt` file contains:

```python
{
    "tokens":     torch.Tensor,  # shape (Nt, hidden_dim)
    "n_tokens":   int,           # sequence length
    "hidden_dim": int,           # 1024
    "text":       str,           # original text
    "label":      int,
}
```

This is directly usable as `(B, Nt, hidden_dim)` for cross-attention as
the Query, against video or audio Key/Value tensors.

## Project structure

```
.
├── config.py             # CLI argument parsing / configuration
├── text_utils.py           # Split-file reading utilities
├── feature_extractor.py     # Model loading, extraction, verification
├── main.py                    # Entry point
└── requirements.txt
```

## Expected dataset layout

```
<data-root>/
└── split/
    ├── train.txt   # video_path,label,text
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

| Argument       | Default                                   | Description                          |
|----------------|---------------------------------------------|----------------------------------------|
| `--split-dir`  | `<data-root>/split`                        | Directory with split `.txt` files     |
| `--out-dir`    | `<data-root>/features_extract/f2llm_full`  | Output directory                      |
| `--model-id`   | `codefuse-ai/F2LLM-v2-0.6B`                | HuggingFace model id                  |
| `--max-length` | `512`                                      | Max tokens passed to the tokenizer    |
| `--device`     | `auto`                                     | `auto`, `cuda`, or `cpu`              |
| `--splits`     | `train val test`                           | Splits to process                     |

The script runs a quick sanity check on one text sample before launching
the full extraction, then processes and verifies each split in turn.

# F2LLM Full-Sequence Text Feature Extraction - Official Test Set

Same model and processing logic as
[`feature_extraction/text`](../../feature_extraction/text), applied to the
official private test set. Differences:

- **Unlabeled data**: the `label` field is always `0` (placeholder).
- **Single split**: only `test` is processed.

Pipeline, output format, and per-video saving strategy (with resume
support) are identical to `feature_extraction/text` - see that module's
README for full details.

## Expected dataset layout

```
<test-root>/
└── split/
    └── test.txt   # video_path,label,text  (label column ignored)
```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
python main.py --test-root /path/to/test_set
```

Optional arguments:

| Argument       | Default                                   | Description                          |
|----------------|---------------------------------------------|----------------------------------------|
| `--split-dir`  | `<test-root>/split`                        | Directory containing `test.txt`        |
| `--out-dir`    | `<test-root>/features_extract/f2llm_full`  | Output directory                       |
| `--model-id`   | `codefuse-ai/F2LLM-v2-0.6B`                | HuggingFace model id                   |
| `--max-length` | `512`                                      | Max tokens passed to the tokenizer     |
| `--device`     | `auto`                                     | `auto`, `cuda`, or `cpu`               |
| `--split-name` | `test`                                     | Name of the split file to process      |

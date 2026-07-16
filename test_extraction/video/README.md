# VideoMAE V2 Full-Sequence Video Feature Extraction - Official Test Set

Same model and processing logic as
[`feature_extraction/video`](../../feature_extraction/video), applied to the
official private test set. Differences:

- **Unlabeled data**: the `label` field is always `0` (placeholder).
- **Single split**: only `test` is processed.

Pipeline, output format, and per-video saving strategy (with resume
support) are identical to `feature_extraction/video` - see that module's
README for full details.

## Prerequisite

Face frames for the test set videos must already be extracted and aligned
under `<test-root>/cropped-aligned-faces/<video_path>/*.jpg|png`, matching
the paths listed in `split/test.txt`.

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
python main.py --test-root /path/to/test_set
```

Optional arguments:

| Argument       | Default                                              | Description                                  |
|----------------|---------------------------------------------------------|--------------------------------------------------|
| `--faces-dir`  | `<test-root>/cropped-aligned-faces`                     | Directory with per-video face frames             |
| `--split-dir`  | `<test-root>/split`                                     | Directory containing `test.txt`                    |
| `--out-dir`    | `<test-root>/features_extract/videomae_v2_full`         | Output directory                                    |
| `--model-id`   | `OpenGVLab/VideoMAEv2-Base`                             | HuggingFace model id                                  |
| `--valid-size` | `256 256`                                                | Expected width/height for a valid face crop           |
| `--chunk-size` | `16`                                                     | Frames per chunk (fixed by VideoMAE V2)                |
| `--device`     | `auto`                                                   | `auto`, `cuda`, or `cpu`                                 |
| `--split-name` | `test`                                                   | Name of the split file to process                        |

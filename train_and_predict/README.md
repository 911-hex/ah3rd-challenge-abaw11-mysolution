# Multimodal Cross-Attention Model - Training, Hyperparameter Search, and Prediction

Trains the multimodal (text/video/audio) cross-attention model used for the
Ambivalence/Hesitancy (AH) Video Recognition Challenge (ABAW11 - ECCV 2026),
runs an Optuna hyperparameter search, and generates predictions for the
official private test set in the format required by the challenge
submission protocol.

## Architecture

- Per-modality linear projection + sinusoidal positional encoding.
- Bidirectional cross-attention between all three modality pairs
  (text↔video, text↔audio, video↔audio).
- Configurable pooling (mean / max / attention) per modality.
- Gated Multimodal Unit (GMU) fusion of the three pooled representations.
- MLP classifier -> single logit -> sigmoid -> binary prediction
  (presence/absence of Ambivalence/Hesitancy).

No architectural detail was changed compared to the original
implementation - only reorganized into modules.

## Pipeline (`main.py`)

1. Load cached feature indices for the annotated splits (`train`, `val`,
   `test`) from `feature_extraction/`'s output.
2. Combine `train` + `test` (both annotated) into a single training set,
   validated against `val` - matching the original script's strategy.
3. **Optuna hyperparameter search** (default: 50 trials, up to 15 epochs
   each, early stopping patience 5) over architecture and optimization
   hyperparameters.
4. **Final training** with the best hyperparameters (default: up to 100
   epochs, early stopping patience 15).
5. Save the final checkpoint and `best_params.json`.
6. Run inference on the official private test set (loaded from
   `test_extraction/`'s output) and write the submission file.

## Reproducibility note

The original script seeds `torch` and `numpy`, but not Optuna's sampler.
This module adds an explicit `TPESampler(seed=...)` in `main.py` so the
hyperparameter search itself is reproducible across runs - this does not
change the search space or any training computation, only makes Optuna's
internal randomness deterministic.

Even with all seeds fixed, PyTorch does not guarantee bit-for-bit
reproducibility across different GPUs, drivers, or library versions. For
a submission that must be **exactly** reproducible, the recommended
approach is:

1. Run `main.py` once to produce `best_model_pe_gmu.pt` and
   `best_params.json`.
2. Commit these two files to the repository (or attach them as a GitHub
   Release asset if the checkpoint is large).
3. Use `predict_only.py` (see below) to regenerate the submission file
   from those fixed artifacts - this skips training and Optuna entirely,
   so predictions are deterministic given the same checkpoint.

## Usage

### Full pipeline (search + train + predict)

```bash
pip install -r requirements.txt
python main.py --bah-root /path/to/BAH --test-root /path/to/test_set
```

### Predict only (from an existing checkpoint)

```bash
python predict_only.py \
    --bah-root /path/to/BAH \
    --test-root /path/to/test_set \
    --checkpoint-path best_model_pe_gmu.pt \
    --params-json-path best_params.json
```

## Submission file format

Per the ABAW11 AH Challenge protocol, the file is written to
`<test-root>/submissions/trial-<trial-id>.txt` (default `trial-0.txt`).

- Default (matches the original script's output): `video_id,label_prediction`
- With `--with-probabilities`: `video_id,proba_0,proba_1,label_prediction`
  (also enables the organizers to compute Average Precision, per the
  protocol). Both formats are accepted by the challenge; probabilities
  are computed from the same sigmoid output already used for the hard
  label - no model change.

Use `--trial-id 0..4` to produce up to 5 trial submissions, as allowed by
the protocol.

## Key CLI arguments

| Argument                | Default                        | Description                                        |
|--------------------------|-----------------------------------|--------------------------------------------------------|
| `--bah-root`             | required                          | Root of the annotated BAH dataset                        |
| `--test-root`            | required                          | Root of the official private test set                     |
| `--out-dir`              | `<test-root>/submissions`         | Output directory for submission files                      |
| `--checkpoint-path`      | `./best_model_pe_gmu.pt`          | Path to save/load the model checkpoint                       |
| `--params-json-path`     | `./best_params.json`              | Path to save/load the best hyperparameters                     |
| `--trial-id`             | `0`                                | Submission trial number (0-4)                                    |
| `--with-probabilities`   | off                                | Also write class probabilities in the submission file              |
| `--device`               | `auto`                             | `auto`, `cuda`, or `cpu`                                              |
| `--random-seed`          | `42`                               | Seed for torch/numpy/Optuna                                           |
| `--n-trials`             | `50`                               | Number of Optuna trials                                                |
| `--optuna-epochs`        | `15`                               | Max epochs per Optuna trial                                             |
| `--final-epochs`         | `100`                              | Max epochs for final training                                            |
| `--patience`             | `15`                               | Early stopping patience (final training)                                  |
| `--batch-size`           | `32`                               | Batch size                                                                  |

## Project structure

```
.
├── config.py           # CLI argument parsing / configuration
├── data.py               # Feature caches, Dataset/collate functions
├── model.py                # Model architecture (unchanged)
├── train.py                  # Training loop, evaluation, early stopping, Optuna objective
├── predict.py                  # Inference + submission file writing
├── main.py                       # Full pipeline entry point
├── predict_only.py                 # Predict from an existing checkpoint (no training)
└── requirements.txt
```

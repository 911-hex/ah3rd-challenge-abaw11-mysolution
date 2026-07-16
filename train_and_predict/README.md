# Multimodal Cross-Attention Model - Training, Hyperparameter Search, and Prediction

Trains the multimodal (text/video/audio) cross-attention model used for the
Ambivalence/Hesitancy (AH) Video Recognition Challenge (ABAW11 - ECCV 2026),
runs an Optuna hyperparameter search, and generates predictions for the
official private test set in the format required by the challenge
submission protocol.

## Two ways to get predictions

- **Retrain from scratch** (`main.py`): runs the full Optuna search and
  training pipeline, then predicts. Use this to reproduce the method
  end-to-end, or to retrain on different/updated data.
- **Use the released checkpoint** (`predict_only.py`): this repository
  includes the final trained checkpoint
  (`best_model_finale_predict.pt`) and its hyperparameters
  (`best_params_finale_predict.json`), so predictions can be regenerated
  directly, in seconds, without retraining - guaranteeing the exact same
  results as the submitted trial. This is the recommended option if you
  just want to reproduce the submitted predictions.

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
5. Save the final checkpoint and hyperparameters to the paths given by
   `--checkpoint-path` / `--params-json-path` (this repository commits
   `best_model_finale_predict.pt` / `best_params_finale_predict.json`
   as the result of this step - see "Two ways to get predictions" above).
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
this reason, the final trained checkpoint
(`best_model_finale_predict.pt`) and its hyperparameters
(`best_params_finale_predict.json`) are committed to this repository:

- Use `predict_only.py` (see below) to regenerate the exact submitted
  predictions from these fixed artifacts - this skips training and
  Optuna entirely, so predictions are deterministic given the same
  checkpoint.
- Alternatively, run `main.py` to retrain from scratch (e.g. on updated
  data); with the same seed, the Optuna search will select the same
  hyperparameters, though the final trained weights - and therefore
  predictions - may differ very slightly from the committed checkpoint
  on different hardware.

## Usage

### Full pipeline (search + train + predict)

```bash
pip install -r requirements.txt
python main.py --bah-root /path/to/BAH --test-root /path/to/test_set
```

### Predict only (from the committed checkpoint - recommended, fastest, exact reproduction)

```bash
python predict_only.py \
    --bah-root /path/to/BAH \
    --test-root /path/to/test_set \
    --checkpoint-path best_model_finale_predict.pt \
    --params-json-path best_params_finale_predict.json \
    --with-probabilities \
    --template-order /path/to/official_trial_template.txt
```

`best_model_finale_predict.pt` and `best_params_finale_predict.json`
are committed in this folder - no training required.

`--template-order` is optional but strongly recommended (see
"Matching the official video order" below). It also works with the full
pipeline (`main.py`), using the same flag.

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

## Matching the official video order

The ABAW11 protocol requires the submission to follow "the order of
videos" of the organizers' official example/template file (available
from the
[predictions-submissions](https://github.com/sbelharbi/ah3rd-challenge-abaw11/tree/main/predictions-submissions)
repository). The local `split/test.txt` order used during feature
extraction is **not** guaranteed to match that official order.

Pass `--template-order /path/to/official_trial_template.txt` (to either
`main.py` or `predict_only.py`) to have the submission automatically
reordered to match the template exactly before it is written to disk.
If a video from the template is missing from the predictions, the run
fails with a clear error rather than silently writing an incomplete or
misordered file. It is also recommended to validate the final file with
the organizers'
[validate_submission.py](https://github.com/sbelharbi/ah3rd-challenge-abaw11/blob/main/validate_submission.py)
script before submitting.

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
| `--template-order`       | none (local `split/test.txt` order)| Path to the organizers' official template; reorders the submission to match it exactly |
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

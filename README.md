# AH3rd Challenge - ABAW11 (ECCV 2026) - My Solution

Multimodal (text + video + audio) solution for the 3rd Edition of the
Ambivalence/Hesitancy (AH) Video Recognition Challenge, part of the 11th
Workshop on Affective Behavior Analysis in-the-wild (ABAW), ECCV 2026.

- Challenge website: https://affective-behavior-analysis-in-the-wild.github.io/11th
- Challenge section: https://affective-behavior-analysis-in-the-wild.github.io/11th/#counts1

## Overview

The model fuses three modalities through bidirectional cross-attention:

- **Text** - `codefuse-ai/F2LLM-v2-0.6B` (Qwen3-0.6B backbone), full token
  sequence, no pooling.
- **Video** - `OpenGVLab/VideoMAEv2-Base` over pre-extracted, aligned face
  frames, full token sequence (chunked, no pooling).
- **Audio** - `microsoft/wavlm-large` over mono 16kHz waveforms, full token
  sequence, no pooling.

Per-modality sequences are projected to a shared dimension, combined via
bidirectional cross-attention (text↔video, text↔audio, video↔audio),
pooled, fused with a Gated Multimodal Unit (GMU), and classified with an
MLP head to predict presence/absence of Ambivalence/Hesitancy.

Hyperparameters (architecture + optimization) were tuned via an Optuna
search over the annotated train/val/test splits before generating
predictions on the official private test set.

## Repository structure

```
.
├── preprocessing/
│   └── audio_from_video/       # ffmpeg: video -> mono 16kHz wav (train/val split-based)
│
├── feature_extraction/          # Annotated BAH dataset (train/val/test)
│   ├── audio/                     # WavLM-Large full-sequence extraction
│   ├── video/                     # VideoMAE V2 full-sequence extraction
│   └── text/                      # F2LLM full-sequence extraction
│
├── test_extraction/               # Official private test set (unlabeled)
│   ├── audio_from_video/            # ffmpeg: mirrored Videos/<ID>/<Visit> -> audio/<ID>/<Visit>
│   ├── audio/                        # Same WavLM extraction, mirrored-tree audio path resolution
│   ├── video/                        # Same VideoMAE V2 extraction, single "test" split
│   └── text/                         # Same F2LLM extraction, single "test" split
│
└── train_and_predict/             # Model, Optuna search, training, and prediction
    ├── config.py
    ├── data.py
    ├── model.py
    ├── train.py
    ├── predict.py
    ├── main.py                       # Full pipeline: search + train + predict
    └── predict_only.py                # Predict from an existing checkpoint (no retraining)
```

Each sub-module has its own `README.md`, `requirements.txt`, and CLI
arguments - see the linked folders for full details.

## End-to-end pipeline

```
Videos/*.mp4 (train/val)                Videos/<ID>/<Visit>/*.mp4 (official test set)
        │                                            │
        ▼                                            ▼
[preprocessing/audio_from_video]           [test_extraction/audio_from_video]
        │                                            │
        ▼                                            ▼
audio/*.wav                                 audio/<ID>/<Visit>/*.wav
        │                                            │
        ▼                                            ▼
[feature_extraction/{audio,video,text}]     [test_extraction/{audio,video,text}]
        │                                            │
        ▼                                            ▼
   features_extract/                          features_extract/
        │                                            │
        └───────────────────┬────────────────────────┘
                             ▼
                  [train_and_predict/main.py]
                             │
                             ▼
             submissions/trial-<i>.txt (ABAW11 format)
```

## Installation

Each module has its own `requirements.txt` (some modalities need
different library versions). Install per-module as needed, e.g.:

```bash
pip install -r feature_extraction/audio/requirements.txt
pip install -r feature_extraction/video/requirements.txt
pip install -r feature_extraction/text/requirements.txt
pip install -r train_and_predict/requirements.txt
```

`ffmpeg` must also be installed and available on `PATH` for the
`*/audio_from_video` preprocessing steps.

## Reproducing the submitted results

1. Run the preprocessing and extraction steps for the annotated dataset
   (`preprocessing/`, then `feature_extraction/`) and for the official
   test set (`test_extraction/`), pointing each script at your local
   dataset copies via `--data-root` / `--test-root`.
2. Run `train_and_predict/main.py` to reproduce the Optuna search,
   final training, and prediction (see that module's README for the
   reproducibility notes on Optuna seeding and GPU non-determinism).
3. Alternatively, run `train_and_predict/predict_only.py` with the
   committed `best_model_pe_gmu.pt` / `best_params.json` checkpoint to
   regenerate the exact submitted predictions without retraining.

## Submission protocol compliance

Predictions are written as `trial-<i>.txt` (i = 0-4) in the format
required by the challenge organizers:
`video_id,probability_of_class_0,probability_of_class_1,label_prediction`
(or `video_id,label_prediction` if probabilities are not requested), one
line per video in the private test set, in the order of `split/test.txt`.
See `train_and_predict/README.md` for details.

## Citation / arXiv

_A short paper describing this method will be linked here once submitted,
per the ABAW11 challenge protocol._

## License

_Add a license here (e.g. MIT) if you intend to make this repository
public._

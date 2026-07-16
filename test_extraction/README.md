# Test Set Feature Extraction (Official Private Test Set)

Same strategy and models as [`feature_extraction/`](../feature_extraction),
applied to the official, unlabeled private test set released for the
Ambivalence/Hesitancy (AH) Video Recognition Challenge (ABAW11 - ECCV 2026).

## Key differences vs. `feature_extraction/`

- **Unlabeled**: the private test set has no ground truth. All extracted
  entries carry `label = 0` as a placeholder - it is never used for
  anything and must be ignored downstream (predictions are produced by
  the model in [`prediction/`](../prediction), not by this label).
- **Single split**: only `test` is processed (no `train`/`val`).
- **Different directory layout for audio**: the official test set mirrors
  its video tree for audio (`Videos/<ID>/<Visit>/*.mp4` ->
  `audio/<ID>/<Visit>/*.wav`) instead of the flat
  `<audio_dir>/<split>/<video>.wav` layout used for train/val.

## Pipeline order

```
Videos/<ID>/<Visit>/*.mp4
        │
        ▼
[audio_from_video]   -->  audio/<ID>/<Visit>/*.wav
        │
        ▼
[audio]               -->  features_extract/wavlm_full/test.pt
[video]               -->  features_extract/videomae_v2_full/test/*.pt
[text]                -->  features_extract/f2llm_full/test/*.pt
```

`video` and `text` extraction do not depend on `audio_from_video` and can
run in parallel with it; only `audio` extraction requires the mirrored
`.wav` tree to exist first.

## Sub-modules

| Module                                          | Model              | Output                                   |
|--------------------------------------------------|----------------------|---------------------------------------------|
| [`audio_from_video/`](./audio_from_video)        | ffmpeg               | mirrored `.wav` tree                         |
| [`audio/`](./audio)                               | WavLM-Large          | `wavlm_full/test.pt`                          |
| [`video/`](./video)                               | VideoMAE V2 (Base)   | `videomae_v2_full/test/*.pt` + index          |
| [`text/`](./text)                                 | F2LLM-v2-0.6B        | `f2llm_full/test/*.pt` + index                 |

Each sub-module has its own `README.md`, `requirements.txt`, and CLI
arguments - see the linked folders for details.

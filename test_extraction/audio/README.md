# WavLM-Large Full-Sequence Audio Feature Extraction - Official Test Set

Same model and processing logic as
[`feature_extraction/audio`](../../feature_extraction/audio), applied to the
official private test set. Differences:

- **Unlabeled data**: the `label` field is always `0` (placeholder) - the
  private test set has no ground truth available to participants.
- **Single split**: only `test` is processed.
- **Different audio layout**: the test set mirrors its video tree for
  audio, e.g.:
  ```
  Videos/<ID>/<Visit>/<...>_Video.mp4
  audio/<ID>/<Visit>/<...>_Audio.wav
  ```
  instead of the flat `<audio_dir>/<split>/<video_name>.wav` layout used
  for train/val. The audio path for each entry is derived directly from
  its video path (see `audio_utils.get_audio_path`).

## Prerequisite

Run [`test_extraction/audio_from_video`](../audio_from_video) first to
produce the mirrored `audio/<ID>/<Visit>/*.wav` tree from
`Videos/<ID>/<Visit>/*.mp4`.

## Output format

Same as `feature_extraction/audio`:

```python
{
    "tokens":       torch.Tensor,  # shape (Na, 1024)
    "waveform_len": int,
    "n_tokens":     int,
    "hidden_dim":   int,
    "label":        int,           # always 0 (placeholder)
}
```

Saved as a single `test.pt` file mapping `video_path -> entry`.

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
python main.py --test-root /path/to/test_set
```

Optional arguments:

| Argument         | Default                                            | Description                                    |
|------------------|-------------------------------------------------------|---------------------------------------------------|
| `--split-dir`    | `<test-root>/split`                                   | Directory containing `test.txt`                    |
| `--out-dir`      | `<test-root>/features_extract/wavlm_full`             | Output directory                                    |
| `--video-subdir` | `Videos`                                               | Video subdirectory name used in split paths          |
| `--audio-subdir` | `audio`                                                | Mirrored audio subdirectory name                      |
| `--video-suffix` | `_Video.mp4`                                           | Suffix identifying a video file path                   |
| `--audio-suffix` | `_Audio.wav`                                           | Suffix used for the corresponding audio file            |
| `--model-id`     | `microsoft/wavlm-large`                                | HuggingFace model id                                     |
| `--target-sr`    | `16000`                                                | Target sample rate                                        |
| `--device`       | `auto`                                                 | `auto`, `cuda`, or `cpu`                                    |
| `--split-name`   | `test`                                                 | Name of the split file to process                          |

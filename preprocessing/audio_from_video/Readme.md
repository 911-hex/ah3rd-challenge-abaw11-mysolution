# Audio Extraction from Video (ffmpeg)

Extracts mono 16kHz WAV audio from BAH dataset videos using `ffmpeg`. This
is a **preprocessing step** that must run before
[`feature_extraction/audio`](../../feature_extraction/audio), which expects
`.wav` files as input.

```
video/*.mp4  -->  [this script]  -->  audio/*.wav  -->  feature_extraction/audio
```

## Requirements

- `ffmpeg` must be installed and available on your `PATH`.
  ```bash
  # Ubuntu / Debian
  sudo apt-get install ffmpeg

  # macOS (Homebrew)
  brew install ffmpeg
  ```
- No additional Python packages are required (uses only the standard library).

## Output

For each video, a mono WAV file is produced with:
- Sample rate: 16000 Hz (configurable, must match `TARGET_SR` used in
  `feature_extraction/audio`)
- Channels: 1 (mono)
- Codec: `pcm_s16le`

Files are written to `<out-dir>/<split>/<video_name>.wav`, matching the
layout expected by `feature_extraction/audio`.

## Expected dataset layout

```
<data-root>/
├── <video files, referenced by path in the split files>
└── split/
    ├── train.txt   # video_path,label[,text]
    ├── val.txt
    └── test.txt
```

## Usage

```bash
python main.py --data-root /path/to/BAH
```

Optional arguments:

| Argument        | Default              | Description                                          |
|-----------------|------------------------|--------------------------------------------------------|
| `--split-dir`   | `<data-root>/split`   | Directory with split `.txt` files                     |
| `--out-dir`     | `<data-root>/audio`   | Output directory for extracted `.wav` files            |
| `--sample-rate` | `16000`               | Output sample rate in Hz                               |
| `--channels`    | `1`                    | Number of output channels (1 = mono)                    |
| `--overwrite`   | off                    | Re-extract audio even if the `.wav` file already exists |
| `--splits`      | `train val test`       | Splits to process                                       |

Videos that are already extracted are skipped automatically (safe to
re-run after an interruption), unless `--overwrite` is passed.

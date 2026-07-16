# Test Set Audio Extraction from Video (mirrored tree)

Mirrors the official private test set's video directory tree into a
matching mono WAV audio tree, using `ffmpeg`.

```
Videos/<ID>/<Visit>/*.mp4  -->  [this script]  -->  audio/<ID>/<Visit>/*.wav
```

This differs from [`preprocessing/audio_from_video`](../../preprocessing/audio_from_video)
(used for train/val) because the official test set is organized as a
nested `<ID>/<Visit>/` directory tree rather than referenced through a
flat split file - this script walks that tree directly instead of reading
`split/test.txt`.

## Requirements

- `ffmpeg` must be installed and available on your `PATH`.
- No additional Python packages are required.

## Usage

```bash
python main.py --source-dir /path/to/test_set/Videos --target-dir /path/to/test_set/audio
```

Optional arguments:

| Argument         | Default        | Description                                             |
|------------------|------------------|-------------------------------------------------------------|
| `--video-suffix` | `_Video.mp4`    | Suffix identifying a video file to convert                  |
| `--audio-suffix` | `_Audio.wav`    | Suffix used for the corresponding output audio file          |
| `--sample-rate`  | `16000`         | Output sample rate in Hz (must match `test_extraction/audio`) |
| `--channels`     | `1`              | Number of output channels (1 = mono)                          |
| `--overwrite`    | off              | Re-extract audio even if the `.wav` file already exists        |

Already-extracted files are skipped automatically, unless `--overwrite` is
passed.

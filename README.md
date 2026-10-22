# Aquatic Crab Robot Vision

Python prototype for USB/file capture, animal-triggered clips, and offline animal reports. Existing `Computer Vision/` placeholders are preserved. No physical camera, underwater detection accuracy, or onboard hardware has been validated.

**Model limitation:** the default `yolo11n.pt` is a COCO detector. Its classes do not include fish, crabs, or the aquatic labels in the default configuration. The application prints the loaded model's actual classes and qualifying matches. With no matches it disables automatic triggers; camera preview and manual recording still work. To automatically record aquatic animals, supply an aquatic-trained Ultralytics detection model with appropriate labels. This repository does not include validated aquatic weights or claim species accuracy.

## Install on macOS

Use Python 3.11 or 3.12, then from this repository:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
```

The first model load may download weights and needs internet. Cache weights before offline deployment. Use trusted model files. Ultralytics licensing must be considered for your distribution/use: [official licensing](https://www.ultralytics.com/license). API references: [prediction](https://docs.ultralytics.com/modes/predict/), [classification](https://docs.ultralytics.com/tasks/classify/), [COCO classes](https://docs.ultralytics.com/datasets/detect/coco/).

## Connect and test the USB camera

Connect the GC0307 USB Camera P5733A via USB, allow camera access for Terminal/Python in macOS System Settings → Privacy & Security → Camera, and close other applications using the camera. This assumes the device exposes a macOS-compatible video capture interface; hardware compatibility has not been verified.

```sh
python main.py --camera-only --source 0
```

Try indexes `1` or `2` if `0` is the built-in webcam. Configure requested width, height, and FPS in `config.yaml`; the driver may negotiate different values. The preview shows detections, recording state, elapsed clip time, saved clips, and effective capture/inference loop FPS. `q` safely quits, `r` toggles manual recording, and `s` saves an original-frame PNG. Manual recording stays on until `r`, `q`, EOF, or interruption. Stopping manually resets detection streaks; persistent detections can trigger a new clip after the configured confirmation count.

## Automatic detection and recording

Set `detection.model` to your aquatic detection weights and `animal_classes` to exact labels from that model (matching is case-insensitive). Then:

```sh
python main.py
python main.py --headless
python main.py --source /absolute/path/underwater.mp4
```

Headless mode uses no keyboard UI; stop with Ctrl-C. `--camera-only --headless` tests decoding/capture without a model but cannot manually trigger clips. Video files terminate at EOF and may run faster or slower than real time. Timing uses frame index/FPS for files and a monotonic clock for USB cameras. OpenCV cannot reliably distinguish a file decode failure from EOF; variable-frame-rate videos should first be converted to constant frame rate.

The state machine is IDLE → RECORDING after three consecutive qualifying frames → COOLDOWN on missed detections. COOLDOWN still saves frames and returns to RECORDING if an animal reappears. Five seconds since the last detection closes the clip. A three-second in-memory buffer supplies original frames before the trigger; it includes the trigger frame exactly once. The configurable 120-frame memory cap can shorten pre-roll at high frame rates. At 640×480 RGB, 120 frames require roughly 106 MiB, plus inference and other buffers.

Clips go to `recordings/` by default, with UTC timestamp and random suffix names. MP4/mp4v is attempted first, AVI/MJPG if that writer cannot open. Videos contain unannotated frames, without audio. Output is resampled to the negotiated camera FPS using source timestamps, repeating frames when inference is slow to preserve elapsed playback time. It cannot recover frames missed during inference. Screenshots are also unannotated. Disk/write failures surfaced by OpenCV stop the application; OpenCV does not report every underlying encoder/disk error. Plan storage capacity before unattended use.

## Offline analysis

```sh
python analyze_recordings.py
python analyze_recordings.py --input recordings/example.mp4
python analyze_recordings.py --input /absolute/path/recordings
```

One JSON and one CSV are saved beside each video (`example.mp4.json`, `example.mp4.csv`). Reanalysis replaces those reports, not videos. Analysis samples at one-second intervals, detects animals, clips boxes to image bounds, crops them, and aggregates category/species evidence across distinct sampled frames. Two supporting frames are required by default. Multiple boxes in one frame count as one supporting frame per label. Reports include observation boxes, detector/classifier scores, timestamps in seconds relative to the clip, category, possible species, and support counts. There is no individual-animal tracking; multiple categories can be reported in one clip.

With `classification.model: null`, the working baseline reuses the detector's general animal categories and scores on its crops; it performs no independent species inference. It returns `unknown` for weak/insufficient evidence and never invents a species or score. No detections yields `unknown` with null confidence, not proof that no animal was present. The default COCO detector therefore yields unknown for the default aquatic allowlist. Report confidence is the mean model score across supporting frames, not a calibrated probability or field accuracy measurement.

To use a custom Ultralytics **classification** model, configure its path and an explicit mapping of its exact labels, for example:

```yaml
classification:
  model: models/aquatic_classifier.pt
  confidence: 0.7
  sample_seconds: 1
  min_observations: 2
  label_map:
    fish:
      category: fish
      species: null
```

Only add a species string for an actual species label supported and validated by your model. Unmapped or low-confidence predictions become unknown. Classification still depends on successful upstream detections; a classifier cannot recover animals missed by the detector. You can select a larger detector in a separate offline config via `--config offline.yaml`.

## Configuration and extensions

All operational settings live in `config.yaml`. YAML paths are relative to the configuration file; CLI `--source`/`--input` paths are relative to the working directory. Bare model names such as `yolo11n.pt` use Ultralytics lookup/download behavior. Custom paths such as `models/best.pt` resolve beside the config.

- `aquatic_vision/camera.py`: `Camera` protocol (`fps`, `read`, `close`) and `Frame(image, timestamp)`. Add another adapter and substitute it at the application composition point. Detection/recording/classification do not depend on USB hardware.
- `detection.py`: `Detector` protocol and YOLO adapter; returns boxes, labels, scores after explicit allowlist filtering.
- `recording.py`: state machine, bounded pre-roll, timestamp resampling, codec fallback. Sink injection enables tests without hardware/models.
- `classification.py`: classifier protocol, category baseline, optional mapped YOLO classifier.
- `analysis.py`: sampling, cropping, aggregation and JSON/CSV output.

PicoWbell DVP Camera + SD is **not assumed to be a laptop/OpenCV camera**. It may need firmware, a transport/decoder and a dedicated adapter, or SD-file transfer; verify its actual interface before integration.

## Raspberry Pi and field work

Create a Python environment on the target, install dependencies supported by its OS/architecture, copy config and cached model weights, select the camera adapter/index, and run `python main.py --headless`. Use `opencv-python-headless` instead of `opencv-python` for a display-free installation (do not install both; Ultralytics dependency resolution may install the GUI package again). Benchmark on the actual Pi before choosing resolution, model size, or inference acceleration. Validate thermals, power, storage, waterproofing, camera drivers and safe shutdown separately. CSI/Picamera2 and PicoWbell inputs need adapters; they are not implemented here.

Low camera resolution, turbidity, lighting, color shifts, occlusion and motion blur can greatly reduce detection and identification. Collect representative underwater footage, label a held-out test set, and measure false triggers/misses before deployment. Training data, aquatic detection weights, validated species models, and hardware testing remain required for a reliable field system.

## Verification

`python -m pytest -q` tests recording triggers, isolated false positives, detection gaps, timeout, original pre-roll frames, bounded memory, manual control/cleanup, connection failure/disconnection, unavailable models, empty class matches, real codec round trips/resampling, codec fallback, and valid classification reports with multi-frame evidence. Synthetic videos/mock detections validate software behavior only, not recognition quality.

Verified in this workspace on 2026-10-22: **15 tests passed**; both CLI entry points processed a synthetic video headlessly; offline JSON/CSV reports were generated; actual YOLO inference ran on a blank test frame. Loaded `yolo11n.pt` metadata confirmed 80 COCO classes and zero matches with the configured aquatic allowlist. Test environment: Python 3.14.3, OpenCV 4.14.0, NumPy 2.5.4, PyYAML 6.0.3, Ultralytics 8.4.183, pytest 9.1.1. USB hardware, interactive preview controls, and real underwater recognition remain untested.

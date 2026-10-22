# Aquatic Crab Robot Vision

A modular Python prototype for USB/file capture, aquatic-animal-triggered recording, and offline fish species reports. Existing `Computer Vision/` placeholders are preserved.

The default configuration now uses **both downloaded Marine Detect models** for detection and recording, and **Fishial v0.10.2 only for offline analysis**. No weights were replaced or retrained. Model loading and synthetic inference work; real-camera compatibility and underwater recognition accuracy remain unverified.

## Install on macOS

Use **Python 3.12** (recommended for Fishial TorchScript), then from this repository:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
```

The existing development environment uses Python 3.14.3. Tests and inference succeeded there, but PyTorch explicitly warns that `torch.jit.load` is unsupported on Python 3.14+ and may break. Use Python 3.12 for a new environment; do not convert or replace the weights to suppress that warning.

Install the downloaded bundles using [models/README.md](models/README.md), including checksum verification. Weights are excluded from Git. The supplied filenames with spaces are supported; YAML paths are strings and CLI paths should be quoted. No automatic download is needed with the configured local models.

## Camera test and live recording

Connect the GC0307 USB Camera P5733A, allow camera access for Terminal/Python in macOS System Settings → Privacy & Security → Camera, and close other applications using it. This assumes the device exposes a macOS-compatible video capture interface; physical compatibility has not been verified.

```sh
# Camera preview/manual recording without loading any models:
python main.py --camera-only --source 0
# Both Marine Detect models, automatic triggers and preview:
python main.py --source 0
# Process a prerecorded file:
python main.py --source "/absolute/path/underwater footage.mp4"
# No preview; stop using Ctrl-C:
python main.py --headless
```

Try index `1` or `2` if `0` is the built-in webcam. Configure requested resolution/FPS in `config.yaml`; hardware may negotiate different values. Preview shows boxes, labels, scores, recording status, elapsed clip time, saved-clip count and effective capture/inference loop FPS. `q` quits safely, `r` toggles manual recording, and `s` saves an original-frame PNG. Manual recording stays on until toggled, quit, EOF or interruption. Stopping manually resets the detection streak; a persistent animal can trigger another automatic clip after three more qualifying frames.

Both detectors run on each processed frame. Fish Inventory supplies 15 fish/invertebrate categories; MegaFauna supplies ray, shark and turtle. Only each model's explicitly configured allowlist can trigger recording. Duplicate same-label overlapping boxes are suppressed; different labels remain separate. Either model can satisfy the detection trigger. Models are loaded before the camera opens; an unavailable configured model produces an actionable error instead of silently disabling half the ensemble. `--camera-only` remains usable without any weights. Fishial is never loaded or run in the live application.

## Recording behavior

The existing state machine and defaults are preserved:

- **IDLE:** wait for three consecutive processed frames with qualifying detections.
- **RECORDING:** save original frames, including up to three seconds of pre-roll from the in-memory circular buffer.
- **COOLDOWN:** keep saving during gaps, return to RECORDING on detection, or close after five seconds since the last qualifying detection.

Clips are saved to `recordings/` with unique UTC timestamp filenames. MP4/mp4v is attempted first, then AVI/MJPG if the writer cannot open. Frames and screenshots are unannotated; no audio is recorded. `q`, Ctrl-C, EOF and camera failures release the camera and finalize an active clip.

The 120-frame buffer cap can shorten pre-roll at high frame rates. At 640×480 RGB, 120 frames occupy about 106 MiB, plus model/runtime memory. File timing uses frame index/FPS; USB timing uses a monotonic clock. Output is resampled to nominal camera FPS, repeating frames if inference is slow to preserve playback duration. Missed frames cannot be recovered. Running two detectors can lower capture throughput: the three-frame trigger counts processed frames, not a guaranteed wall-clock duration.

OpenCV cannot reliably distinguish file decode failure from EOF. Convert variable-frame-rate files to constant frame rate before precise timeline analysis. Some encoder/disk failures are not surfaced by OpenCV; validate storage capacity and output on the deployment system.

## Offline fish species analysis

```sh
python analyze_recordings.py
python analyze_recordings.py --input "recordings/example clip.mp4"
python analyze_recordings.py --input "/absolute/path/recordings"
```

Analysis samples frames at one-second intervals, runs both Marine Detect models, clips bounding boxes to frame bounds, and passes only configured **fish** labels to Fishial. Fish labels include fish families, ray and shark. Turtle, lobster, urchin, giant clam, sea cucumber and crown-of-thorns retain their detected category; no fish species is assigned to them.

Fishial's actual TorchScript bundle contains the architecture, reference embeddings and 866 species mappings. Its preprocessing and scoring were inspected in the supplied `inference.py` and `info.json`; [model integration notes](models/README.md) document the exact contract. The adapter uses the bundle's scientific labels, never invented species names.

Default Fishial scores are **cosine similarities**, with a provisional `0.7` rejection threshold. This threshold needs calibration on representative fish footage. Low scores, nonfinite outputs and unusable species mappings yield `unknown`. Animals outside Fishial's known species can still receive high scores; confidence thresholds are not reliable open-set detection.

Reports are written beside each clip as `example.mp4.json` and `example.mp4.csv`. Reanalysis replaces reports, not videos. Results include category, possible species, mean supporting score, score type, species status (`predicted`, `unknown`, or `unsupported`), supporting-frame count and clip-relative timestamps. JSON also includes per-crop observations and model configuration. Unsupported species remain null with an explicit unsupported status; insufficient evidence yields unknown with null aggregate confidence.

A prediction requires at least two distinct sampled frames; multiple boxes in one frame count once per category/species. Multiple species may be reported. This is label aggregation, not individual-animal tracking, and cannot distinguish multiple animals of the same species. Scores average supporting frames only and are not calibrated accuracy estimates. No detections produces unknown, not proof that no animal was present.

## Configuration and extension points

`config.yaml` controls camera source/resolution/FPS, each detector's model path and allowlist, detector confidence/device, recording timing/output, preview, and offline classifier settings. YAML paths resolve relative to the configuration file; CLI paths resolve relative to the working directory. All downloaded model paths are local and quoted in the default config.

- `aquatic_vision/camera.py`: `Camera` protocol and OpenCV USB/video adapter. Future sources supply `fps`, `read()` returning `Frame(image, timestamp)`, and `close()`.
- `detection.py`: YOLO detector, two-model ensemble, box deduplication and factory. The original single-model configuration remains supported.
- `recording.py`: unchanged recording state machine and encoder.
- `fishial.py`: TorchScript species adapter; no live dependency on Fishial inference.
- `classification.py`: replaceable classifier interface, detector-category baseline, optional mapped YOLO classification backend and factory.
- `analysis.py`: sampling, cropping, distinct-frame aggregation and reports.

To use category-only offline analysis, set `classification.backend: baseline`. To replace a detector, supply an actual compatible detection model and exact supported labels. For a different Fishial export, verify metadata, mapping, preprocessing and outputs before using it. Optional `classification.method: arcface_logits` uses softmax rather than similarity and requires its own threshold validation. Legacy YOLO classification is still available with `backend: yolo`, a classification weight path and an explicit `label_map`.

PicoWbell DVP Camera + SD is not assumed to be an OpenCV laptop camera. It may require firmware, transport/decoder and a dedicated adapter or SD-file transfer. No PicoWbell/CSI/Picamera2 adapter is implemented.

## Verification and deployment limitations

```sh
# Unit tests and real codec round trips; no weights needed:
python -m pytest -q
# Also load all three downloaded weights and run synthetic inference:
RUN_MODEL_TESTS=1 python -m pytest -q
```

Tests cover original trigger/pre-roll/timeout behavior, both detectors triggering, duplicate boxes, filtering, Fishial RGB preprocessing, class mappings, score thresholds, unsupported nonfish routing, multi-frame species reports, filenames with spaces, camera failures, unavailable models and codec round trips. Synthetic/mock checks verify software wiring, not fish recognition accuracy.

For Raspberry Pi, install supported dependencies on the target, copy the same verified bundles/config and use `--headless`. The two ~84 MiB detection weights and ~361 MiB Fishial bundle do not establish runtime memory use or feasible FPS. Fishial is intended for the retrieval laptop, not the robot. Benchmark the live detectors on actual onboard hardware before choosing resolution or acceleration. Validate power, thermals, storage, camera drivers and safe shutdown separately. Display-free systems can use a carefully managed headless OpenCV environment; do not install conflicting GUI/headless OpenCV packages together.

Low resolution, turbidity, lighting, color shifts, occlusion and blur can reduce detection and species quality. Real camera preview/controls, representative underwater recognition, threshold calibration, CPU throughput and Raspberry Pi deployment still need field testing. Ultralytics and downloaded-model licensing should be checked for the team's intended distribution; no model redistribution rights were supplied with these files.

### Local integration results (2026-10-22)

- Full suite with downloaded-weight tests enabled: **25 passed**, no failures; one PyTorch/Python 3.14 TorchScript compatibility warning.
- Loaded both actual Marine Detect files: 15 + 3 enabled classes. Ran real inference on synthetic blank imagery with no detections.
- Loaded the actual Fishial bundle: 866 mappings, expected embedding/logit shapes. A blank fish crop scored approximately 0.143 cosine similarity and correctly returned unknown at the configured 0.7 threshold.
- Both live-file modes (ensemble and camera-only) completed headlessly on a generated video whose path contained spaces. Offline CLI generated valid JSON/CSV; a separate forced-box synthetic test exercised real Fishial through frame sampling, cropping and report output.
- No real fish/species accuracy evaluation, physical USB capture, preview keyboard interaction, or Raspberry Pi testing was performed. No downloaded weights or vendor files were modified.

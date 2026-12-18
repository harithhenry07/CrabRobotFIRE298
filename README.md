# Aquatic Crab Robot

We built a four-legged robot to explore a question about the Chesapeake Bay watershed. **Which animals live around a shipwreck, and how do those sightings change over time?**

![Our blue, four-legged prototype on wet pebbles at the edge of Paint Branch](docs/media/shoreline.jpg)

[Research poster (PDF)](docs/media/fire-summit.pdf) · [Software setup](#install-on-macos) · [Robot simulation](#robot-control-software-simulation)

## Why a crab?

We tossed around a lot of ideas for our FIRE Bioinspired Robotics project at the University of Maryland. Liam loves crabs, so we took a closer look at how blue crabs move. Their low, wide stance and sideways steps looked like a good starting point for a robot that would have to cross loose rocks at the water’s edge.

We were concerned about how pollution might affect marine life around the shipwrecks at Mallows Bay on the Potomac River. Our first idea was to measure water quality with sensors. But even a detailed set of water readings would leave us wondering which animals were actually there. We switched to a camera and machine learning so we could compare sightings across visits. Missing a species on camera wouldn’t tell us whether it had disappeared.

## What we built and tested

We 3D-printed a chassis with four jointed legs and wired the servos to an Arduino Uno. We left the electronics bay open while we worked on the wiring and revised the mounts for the rear paddles.

<img src="docs/media/bench.jpg" width="560" alt="Side view of the printed chassis, exposed wiring and leg servos on our lab bench">

**In the lab**, we measured about 100° of shoulder motion and 50° of knee motion on one leg. All four legs moved side to side on the bench. Getting them to work together in a stable walk remained a challenge.

**At Paint Branch on December 4**, we took the assembled robot onto wet rocks at the stream’s edge. We didn’t see any fish that day, so we couldn’t evaluate fish recognition in the river. The trip gave us a first look at the prototype on uneven ground. A survey at the wreck is still ahead of us.

## How the robot looks for animals

We mounted the camera underneath the robot to look at the bottom. Our design splits the work into two stages.

1. **Find the animal.** The first stage spots a possible animal and is meant to aim the camera to keep it in view. The [live software](#camera-test-and-live-recording) runs two Marine Detect models and starts recording after three consecutive detections. Automatic camera aiming still needs to be connected to the detector.
2. **Identify it.** Once we retrieve the footage, [Fishial](#offline-fish-species-analysis) examines the fish in saved clips and suggests a species or returns `unknown`. Other animals, such as turtles, keep their broader labels.

## FIRE Summit

![Our team presenting the crab robot project beside our research poster at the FIRE Summit](docs/media/summit-team.jpg)

**Team** · Kabir Arora, Liam McGinty, Vinayak Jain and Harith Henry

**Faculty lead** · Dr. Lena Johnson

We presented *Crab-Inspired Robot for Shallow-Water Exploration and Fish Monitoring* at the FIRE Summit. We plan to submit a paper on the prototype and our testing to a research journal.

[![FIRE Summit poster showing the blue crab inspiration, robot design, joint measurements and field notes](docs/media/fire-summit-poster.png)](docs/media/fire-summit.pdf)

[Open the full research poster (PDF)](docs/media/fire-summit.pdf)

## What we’d change next

1. **Waterproof the robot.** We ran into fit issues with our CAD design. We’d redesign the enclosure and test the seals before submerging the electronics.
2. **Give the operator control.** We’d switch from our original plan for autonomous navigation to manual steering so we could guide the robot around debris and bring it back.
3. **Add a forward-facing camera.** The operator could see where the robot was heading while the camera underneath kept watching for animals.

---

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

## Robot control software (simulation)

The `robot_control/` package adds manual motion control and environmental sensing alongside the existing vision system. **All servo outputs and environmental readings are simulated.** The optional `--vision` flag runs the existing real camera/detection/recording application. Existing `main.py`, `analyze_recordings.py`, vision modules, model files and vision configuration are unchanged.

Architecture:

- `controller.py`: normalized commands, configurable joystick axes/buttons, optional local pygame gamepad adapter. Transport and motion are separate.
- `servos.py`: replaceable `ServoDriver` protocol, mock output driver, per-joint limits/calibration, atomic pose validation and rate-limited transitions.
- `motion.py`: joint-space gait with configurable leg phases, stance timing, step amplitude, speed, acceleration and turning; optional synchronized/differential paddles.
- `runtime.py`: motion state machine, command watchdog, control-loop deadline checks, latched stops and manual joint positioning.
- `sensors.py`: replaceable `Sensor` protocol, one independent worker per sensor, calibration, validity checking, UTC timestamps, CSV/JSON Lines logs and stale-reading supervision.
- `vision.py`: separate process running the existing headless vision CLI. Detection and automatic recording continue when movement stops. Fishial remains an offline analysis step using `analyze_recordings.py`; detections never generate movement commands.
- `__main__.py`: central application; polls input and safety at a configurable rate, collects worker status and prints JSON snapshots twice per second.

### Install and run simulation

Robot simulation uses only the Python standard library (Python 3.10+). The full vision environment and test dependencies remain in `requirements.txt`; use the Python 3.12 installation instructions above for the combined application. A local physical gamepad optionally requires `python -m pip install pygame` in that environment. No gamepad model or physical connection has been tested.

From the repository root:

```sh
# Six-second demo, including acceleration, turning and smooth deceleration:
python -m robot_control --simulate --demo
# Only this leg receives output writes:
python -m robot_control --simulate --demo --leg left_front
# JSON-line interactive control (all sensors/actuators remain simulated):
python -m robot_control --simulate
# Optional physical controller attached to this Mac; simulated robot output:
python -m robot_control --simulate --gamepad 0
# Simulated robot plus actual Marine Detect camera detection/recording:
python -m robot_control --simulate --demo --duration 30 --vision --source 0
# Camera/file integration without loading detection models:
python -m robot_control --simulate --demo --vision --camera-only --source '/path/to/test clip.mp4'
```

`--config` selects a robot JSON configuration; `--vision-config` selects the existing vision YAML. Robot log paths resolve relative to the robot configuration. `--leg` limits both gait and manual mode to that leg and prohibits paddle mode. `--duration` bounds a run; Ctrl-C stops motion before closing sensors and vision. The vision child gets SIGINT to finalize its recording; if it hangs, termination is bounded and a warning identifies possible clip truncation. A vision error latches robot ERROR; successful file EOF leaves robot control available.

Snapshots show operational state, stop reason, requested targets, simulated joint positions (degrees relative to neutral), vision status and sensor records. They are commanded estimates, not measured servo feedback. The demo deliberately produces fresh commands each tick; regular interactive input does not silently repeat a held command.

### Commands and individual joint/leg tests

In the interactive terminal, enter one JSON object per line. Command values are normalized: forward/turn in `[-1,1]`; speed and step in `[0,1]`. Positive forward means forward, positive turn requests a right turn in the example sign convention. Reverse and pivot turns use negative forward or nonzero turn. Physical directions require mechanical calibration.

```json
{"action":"start"}
{"forward":0.6,"turn":0,"speed":0.5,"step":0.7}
{"forward":0,"turn":0,"speed":0.5}
{"action":"estop"}
{"action":"reset"}
```

Send fresh commands faster than `command_timeout` (default 0.75 seconds). Typing by hand will generally trip this watchdog; use the demo or a streaming sender for sustained movement. A neutral movement command decelerates smoothly while heartbeats continue. `stop`, `estop`, input EOF/disconnection, invalid input and watchdog expiry inhibit motion immediately rather than running a deceleration trajectory. Do not lengthen the timeout on a physical robot merely to make typing easier.

For isolated positioning, launch with `--leg left_front`, reset if stopped, start in manual mode, then send a pose:

```json
{"action":"reset"}
{"action":"start","mode":"manual"}
{"type":"pose","angles":{"left_front_shoulder":15,"left_front_knee":10}}
```

Manual poses are rate limited and subject to the same watchdog. To keep a position armed, continue sending fresh `{"mode":"manual"}` or pose packets. A shoulder-only pose provides individual servo control; a shoulder/knee pair provides leg positioning. Unknown/inactive joints and out-of-range poses are rejected. Reset does not move or arm anything. A separate neutral `start` is required; held/non-neutral start input is rejected. Active sensor faults must clear before reset. Mode switching stops movement and requires reset plus a new start with `"mode":"walk"`, `"manual"` or `"paddle"`.

### Servo, gait and paddle configuration

`robot_config.json` is an **illustrative simulation fixture**, not a wiring specification. Its four legs, symbolic channels, 90° neutral positions and output ranges are placeholders. No pin numbers or physical bus channels are assigned. Add/remove legs and their joints to match the eventual robot. Unused joints receive no writes.

Each joint has its own `minimum`, `maximum`, `neutral`, `direction` (`1` or `-1`), calibration `offset`, output bounds and maximum slew `rate` in degrees/second. Output is `neutral + offset + direction * joint_angle`. Both ends of every configured joint range must fit the output bounds. Example shoulders span 100° (`-50..50`) and knees span 50° (`0..50`) based on the reported initial test; these are **not confirmed safe limits for other legs**. Configure each leg separately before physical use.

The gait operates in joint space without assuming link geometry. `dimensions_mm` remains null until measured; these fields are reserved metadata and are **not used for inverse kinematics**. `frequency_hz`, `stance_fraction`, per-leg `phase`, `side` and `acceleration` configure timing and alternating groups. Smooth trajectories plus independent servo slew limits constrain changes. Stable walking, support polygons, foot placement, collision avoidance and underwater thrust are not established by this simulation.

The default `gait.pattern: steering_step` follows the two-servo roles described with the November 13 design photo:

- The existing `shoulder` channel is the **top steering servo**. It holds `leg.steering_center + steering_angle * turn` rather than cycling each step. Optional per-leg `steering_center` defaults to zero and defines the calibrated forward heading. Steering is independent of gait phase and speed; a turn command can therefore steer while stepping speed is zero. The shared servo rate limiter smooths heading changes.
- The existing `knee` channel is the **leg stroke servo**, not necessarily an anatomical knee. It cycles through a smooth push/return angular trajectory. At full straight-ahead command, full speed and full step, `stroke_center: 20` and `stroke_amplitude: 15` request 5..35 degrees relative to neutral. These are simulation settings, not measurements from the photo. Speed/acceleration scale drive; `step` scales the entire stroke toward zero. Neutral movement commands ramp the stroke back to zero.
- Left-front/right-rear share a phase; right-front/left-rear follow half a cycle later. Turning also changes the signed drive of the two sides. Reverse changes stroke order within the same range. Actual forward, reverse and turning propulsion depend on linkage/contact behavior and are not verified by an angle generator.

Channel names remain `*_shoulder` and `*_knee` to preserve saved mappings and manual commands. Calibrate each joint's physical `direction`, neutral and offset; a photo does not establish those values. The steering center plus both steering extremes, and the complete leg stroke range, must fit each joint's limits. The lower servo's actual push/recovery mechanism and foot clearance still need measurement: a reciprocal arc alone does not establish net locomotion. There is no automatic lift/contact model in `steering_step`.

Set `gait.pattern: sweep_lift` to use the original pattern: the shoulder sweeps using `shoulder_amplitude`, and the knee lifts during recovery using `knee_lift`. Configurations without a pattern retain that original behavior. The previously generated in-chat 3D preview contains recorded **old sweep/lift** trajectories and does not automatically update when Python/configuration changes.

Paddles default to `enabled: false`. To inspect simulated output, enable them in a copy of the config and start with `"mode":"paddle"`; all subsequent movement packets must also specify that mode. `stroke_degrees` is the oscillation half-amplitude and `frequency_hz` the cycle frequency. Left/right use a shared phase with differential amplitudes for turning; individual paddle positioning is available through the `ServoBank` API. No specific paddle linkage or net thrust direction is assumed. Walking and paddling are mutually exclusive operating modes.

### Sensors and safety

Simulated interfaces cover temperature, turbidity, pH, depth and battery voltage plus leak detection. Depth is a synthetic depth channel; no pressure-to-depth conversion, atmospheric correction or water-density assumption has been invented. Each sensor config supplies a simulated raw value, unit, polling period, linear `scale`/`offset`, calibrated valid range and optional `trip_below`/`trip_above` thresholds. Real nonlinear pH/turbidity calibration belongs in the eventual sensor adapter.

Each run creates a uniquely named `.csv` and `.jsonl` pair in `robot_logs/` (ignored by Git). JSON Lines contains one JSON object per sample. Records include UTC time, name, unit, raw/calibrated values, validity and errors; invalid values are null, never NaN. Disconnected/failed sensors retry initialization on later polls. Other sensor workers and motion continue even if one sensor stalls. Sensor adapters must implement bounded I/O and cancellation before hardware deployment.

Battery and leak readings are marked required in the fixture. Missing, invalid or stale required readings inhibit motion, as do configured threshold violations and reported logging failures. Leak is boolean `0`/`1`, with `1` tripping the stop. Battery low-voltage cutoff is deliberately unset because chemistry/cell count are unknown. The numeric sensor ranges and healthy readings are simulation examples, not environmental limits or hardware ratings. Optional invalid sensors remain visible in logs without stopping motion. No sensor data is used for navigation.

States are IDLE (disarmed), WALKING, PADDLING, MANUAL, STOPPED and ERROR. Safety events clear motion targets and latch the stop. Reconnection never automatically restarts movement. An excessive control-loop gap also stops movement. The mock driver's `safe_stop()` inhibits further writes; it does **not** demonstrate a physical torque-off, holding, braking or neutral-return policy. A hardware adapter must implement an approved safe response for the loaded mechanism, independent watchdog/output inhibit, startup position handling and a physical emergency-stop circuit. Python scheduling and host communications are not a real-time safety guarantee.

### Connecting a physical controller later

The optional pygame adapter reads a controller attached to the host, polls fresh axes/buttons and detects device removal. `controller.axes`, `buttons`, `deadzone`, `default_speed` and optional `speed_axis` configure mappings. Button actions are start/stop/emergency stop/reset/mode; start/reset/mode use press edges, emergency stop and stop use held state. The example indices are illustrative. Verify mapping with mocked outputs first.

A future transport can deliver normalized `Command` objects to `Robot.accept()` or JSON lines to stdin. Raw joystick packets use:

```json
{"type":"joystick","axes":[0,-0.5],"buttons":[0,0,0,0,0],"connected":true}
```

The stdin adapter is a local test/bridge interface, not a network protocol. Use local monotonic receipt times; the sender must maintain fresh controller/link health and must not replay cached movement as fresh heartbeats. Production transport needs framing, authentication where appropriate, sequence/replay handling, latency limits and end-to-end loss detection. Choose a tether or other validated underwater communication method after hardware review; no underwater Bluetooth or Wi-Fi operation is assumed. Hot-plug reconnection in the optional gamepad adapter requires restarting the application.

### Hardware details still required

Before adding firmware or real drivers, supply:

- Controller board/microcontroller, OS, servo driver model and supported bus/protocol, actual channel allocation and electrical specifications.
- Servo models, power/current requirements, pulse/frequency specifications, safe output limits, feedback capability and approved emergency-stop behavior under load.
- Final leg count, linkage geometry, measured joint ranges, neutral positions, signs, load/support constraints and collision limits.
- Paddle hardware/linkage, safe stroke/frequency and experimentally measured propulsion behavior.
- Sensor models/interfaces, units, calibration procedures, sampling limits, pressure reference and water-density requirements.
- Battery chemistry/cell count, cutoff policy, leak sensor behavior, power isolation and physical emergency-stop design.
- Controller model/mappings, chosen underwater transport, on-robot compute platform and camera integration/performance measurements.

### Robot verification

```sh
python -m pytest -q
RUN_MODEL_TESTS=1 python -m pytest -q
```

Tests exercise joint calibration/limits, atomic poses, slew rates, alternating gait/reverse/turning, variable leg count, isolated-leg outputs, joystick mappings, stop/reset latching, input loss, missed deadlines, driver errors, paddle gating/coordination, sensor calibration/logging/invalid/stale readings, blocked sensor isolation, and vision integration. The suite includes the unchanged vision tests and a real camera-only child process on synthetic video. Downloaded-model tests remain opt-in. None of these tests establish physical locomotion, gamepad compatibility, sensor accuracy or real hardware safety.

Robot integration verification (2026-10-27): **71 tests passed** with `RUN_MODEL_TESTS=1`, including real downloaded-weight synthetic inference. The existing Python 3.14/TorchScript compatibility warning remains; Python 3.12 is recommended. A combined CLI smoke run also completed real Marine Detect inference on synthetic video while simulated movement and sensor logging ran concurrently. No physical hardware was tested.

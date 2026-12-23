# Developer Guide: Gesture-Controlled Virtual Gamepad

> Documentation licence: [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
> Code licence: Apache 2.0 (see `LICENSE`).

## 1. Overview

A webcam tracks both hands and the program exposes a **virtual Xbox 360
gamepad**, so games (Steam or any game that supports an Xbox controller) can
be played with hand gestures and no controller hardware.

- Each hand moves inside its own **ring** on the screen; the palm position
  relative to the ring centre drives that hand's stick.
- Each finger is a button; turning the back of the hand to the camera is a
  trigger.
- Neutral pose (relaxed open hand, palm to the camera) gives no input.

| Control | Left hand | Right hand |
|---|---|---|
| Stick | Left stick | Right stick |
| Index | D-pad up | A |
| Middle | D-pad down | B |
| Ring | D-pad left | X |
| Little | D-pad right | Y |
| Thumb | LB | RB |
| Back of hand to camera | LT | RT |
| Fist | L3 (stick click) | R3 (stick click) |
| V sign (index and middle straight) | Select | Start |

The finger-to-button and shape layout lives in `config.yaml` (`controls`).

Research question: which gesture-recognition approach gives the best
trade-off between accuracy, false activations and latency for real-time game
control. The rule baseline described here is the first approach; learned
models plug into the same interface (section 6.4).

## 2. Architecture

The program is a pipeline of four **agents**, each running in its own thread
of one Python process:

```
PerceptionAgent --tracked--> RecognitionAgent --recognized--> ControlAgent
 camera + MediaPipe           features + model                 hysteresis, sticks
                                                                 |        |
                         OutputAgent (60 Hz) <------state--------+        |
                         debug window (main thread) <---view--------------+
                         debug window --commands (queue)--> ControlAgent
```

| Agent | Perceives | Acts / produces | Code |
|---|---|---|---|
| Perception | camera frames | 21 landmarks per hand, hand side | `agents/perception.py`, `tracking.py` |
| Recognition | landmarks | features, per-finger score in [0, 1] | `agents/recognition.py`, `features.py`, `models/` |
| Control | scores, palm side, palm position | one `GamepadState` | `agents/control.py`, `control.py`, `filters.py` |
| Output | newest `GamepadState` | virtual gamepad updates at a fixed 60 Hz | `agents/output.py`, `output/` |

### 2.1 Communication between agents

- Agents exchange small immutable dataclasses (`messages.py`). Each message
  carries `times`, a dict of `time.perf_counter()` stamps added by every stage
  (`capture`, `tracked`, `recognized`, `controlled`, `sent`), so the delay of
  every stage is measurable.
- Between two agents there is a **`LatestSlot`** (`latest.py`): a mailbox for
  one message where a new message replaces an unread old one. Delay can never
  build up; a slow stage skips frames, and skipped messages are counted
  (`LatestSlot.dropped`).
- The output agent does not wait for messages: every 1/60 s it sends the
  newest state (`LatestSlot.peek`). If no new frame arrived for
  `pipeline.stale_after_s`, it sends a released pad (fail-safe).
- Commands from the window to the control agent (place the rings again) go
  through a normal `queue.Queue`, because none may be lost.
- Threads share one `threading.Event` as the stop signal. An exception in an
  agent is stored, the stop signal is set and the main thread reports it.

### 2.2 Why threads

OpenCV capture and MediaPipe inference run in native code and release the
GIL, and the Python parts of the pipeline take well under a millisecond, so
threads in one process are enough. The gains are a fixed output rate
independent of the camera, a debug window that cannot slow down the control,
and per-stage latency measurement.

An earlier single-loop version (`scripts/rules_demo.py`, removed after the
pipeline replaced it; still in the git history) served as the latency
baseline.

## 3. Installation

Python 3.12, dependencies managed with [uv](https://docs.astral.sh/uv/)
(`pyproject.toml`, `uv.lock`).

```
uv sync                  # the program
uv sync --group train    # also TensorFlow/Keras, only to train models (~1.4 GB)
```

Training needs the `train` group; using a trained model does not (the
forward pass is numpy). A plain `uv sync` removes the group again.

Download the MediaPipe hand model to the path given in `config.yaml`
(`paths.hand_model`, default `models/hand_landmarker.task`) with
`uv run python scripts/download_model.py`, or by hand from:
<https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task>

Platform-specific output:

- **Windows** (games, latency measurements): `vgamepad` is installed by
  `uv sync`; it needs the ViGEmBus driver. The camera uses the MSMF backend
  (about 29 FPS at 640x480; DirectShow gave about 15 FPS).
- **Linux** (development): `python-evdev` creates the pad through uinput; the
  user needs write access to `/dev/uinput`.

`data/` (calibrations, recordings, latency logs) and `models/` are not in
git. Paths in the config may be absolute to point to a shared partition.

## 4. Running

| Command | Purpose |
|---|---|
| `uv run python scripts/calibrate.py --user NAME` | per-user calibration (section 6.3) |
| `uv run python scripts/run.py --output auto` | main program, threaded pipeline, MLP finger model |
| `uv run python scripts/run.py --model rule --user NAME --output auto` | the same with the rule baseline (needs calibration) |
| `uv run python scripts/run.py ... --log-latency` | also save per-frame stage times to CSV |
| `uv run python scripts/run.py ... --log-frames` | also save per-frame finger angles, scores and buttons to CSV (`run_..._frames.csv`) |
| `uv run python scripts/record_dataset.py --participant P03 --condition normal` | record one labelled dataset session (section 6.10) |
| `uv run python scripts/record_dataset.py --participant P03 --flip-only` | short session (about 3 min): only finger presses on a flipped hand |
| `uv run python scripts/download_model.py` | fetch the MediaPipe hand model |
| `uv run python scripts/check_recordings.py [--csv FILE]` | unpack participants' zips and check every session (section 6.10) |
| `uv run python scripts/evaluate.py --model rule` | metrics of a finger model on the recorded sessions (section 6.11) |
| `uv run python scripts/train.py [--test-participants P03]` | train the MLP and the 1D-CNN and compare them with the rule (section 6.12) |
| `uv run python scripts/train.py --model mlp --final` | train the MLP of the live program on every session |
| `uv run --group train python scripts/compare_features.py` | compare the feature sets: every person as test, 3 seeds (section 6.11) |
| `uv run --group build python scripts/build_exe.py` | standalone program in `dist/GestureGamepad/` + zip for a release; build on Windows for the .exe (section 3) |

`--output`: `none`, `console`, `evdev` (Linux), `vgamepad` (Windows), or
`auto` (the virtual pad of the current OS).

In `run.py`: at the start hold each hand still for `stick.place_hold_s`
seconds without pressing anything to place its stick ring; `r` places both
rings again; `q`/Esc quits.

## 5. Configuration (`config.yaml`)

Loaded by `config.py` (`yaml.safe_load`). Relative paths are resolved from
the repository root, not from the working directory.

| Section | Keys | Meaning |
|---|---|---|
| `paths` | `hand_model`, `calibration_dir`, `latency_dir` | model weights, per-user calibrations, latency CSVs |
| `camera` | `index`, `width`, `height`, `mirror` | capture device; `mirror` flips the image like a mirror |
| `hand_tracking` | `num_hands`, `min_detection_confidence`, `min_presence_confidence`, `min_tracking_confidence` | MediaPipe thresholds: palm detector score; hand-presence score below which detection runs again; box overlap needed to keep tracking |
| `controls` | `fingers.L/R`, `palm_flip` | finger and palm-flip to button mapping |
| `rules` | `press_at`, `release_at` | hysteresis thresholds on the finger score |
| `palm` | `back_press`, `back_release`, `edge_zone` | hysteresis on palm side; edge-on zone where finger buttons are frozen |
| `stick` | `place_hold_s`, `place_tolerance`, `radius`, `dead_zone`, `min_cutoff`, `beta` | ring placement, ring size, dead zone, One Euro filter |
| `pipeline` | `output_hz`, `stale_after_s`, `stats_window_s` | output rate, fail-safe timeout, statistics window |

## 6. Modules

### 6.1 Perception: `tracking.py`

- `open_camera` opens the device (MSMF on Windows) and requests the
  configured resolution. The request is not verified.
- `create_landmarker` loads MediaPipe Hand Landmarker in `VIDEO` mode:
  synchronous calls, tracking between frames, so the palm detector runs only
  when a hand is lost. Timestamps passed to it must increase strictly.
- Two landmark sets per hand, both `(21, 3)` numpy arrays:
  `image_points` (x, y normalised to the frame, z relative depth) and
  `world_points` (metres, origin near the hand centre).
- `side_labels` assigns `L`/`R` by position on screen, taking `mirror` into
  account. MediaPipe's handedness label is not used because it can swap when
  a hand turns its back to the camera, which is exactly the trigger gesture.
- `HandTracker.read()` returns a `TrackedFrame` (BGR image, timestamp,
  hands by side). The frame is converted BGR→RGB before inference.

Known limits: the `capture` stamp is taken when `read()` returns, so camera
exposure and driver buffering are not included in measured latency; if
processing is slower than the camera, buffered frames add hidden delay.

### 6.2 Features: `features.py`

`compute_features` turns one hand's landmarks into `HandFeatures`:

| Feature | Computed from | Definition | Invariant to |
|---|---|---|---|
| `bend[finger]` (index..pinky) | `world_points` | sum of angles between consecutive bones, wrist→MCP→PIP→DIP→tip | position, size, rotation |
| `bend[thumb]` | `world_points` | `100·(1 − d(thumb tip, pinky MCP) / d(index MCP, pinky MCP))`; the thumb folds by rotating at its base, joint angles barely change | size, distance |
| `palm_facing` | `image_points` in pixels | sine of the angle between wrist→index MCP and wrist→pinky MCP (2D cross product), sign corrected for hand side and mirroring; about +0.5 palm, −0.5 back, ~0 edge-on | position, size |
| `palm_center` | `image_points` in pixels | mean of wrist and four MCP joints (they barely move when fingers bend) | finger bending |
| `scale` | `image_points` in pixels | wrist → middle MCP distance | finger bending |

Normalised image coordinates are converted to pixels first because the
frame is not square. `FEATURE_VERSION` is stored with calibrations; a
calibration made with another version is refused.

### 6.3 Calibration: `calibration.py`, `scripts/calibrate.py`

Six poses are recorded for both hands at once: neutral, then each finger
bent on its own. Each pose has a 4.5 s preparation phase to read the
instruction and take the pose (frames discarded, to keep transition frames
out) and 2 s of recording (2.5 s and 1.5 s at first, too fast for new
participants). For every pose the
**median** bend of every finger is stored (robust to single bad frames),
giving a 6×5 matrix per hand in `<calibration_dir>/<user>.yaml`; raw
landmarks go to `<user>_raw.npz` for later feature experiments.

The rule model uses the neutral row and the diagonal. Off-diagonal values
measure how much other fingers move along (finger coupling), which bounds
the false activation margin.

### 6.4 Rule baseline: `models/rule.py`

`RuleModel.predict(features) -> {Finger: score}` with
`score = clip((bend − neutral) / (bent − neutral), 0, 1)`: per-finger,
per-user min-max scaling. Fingers with a non-positive calibrated range
always score 0; an uncalibrated hand returns `{}` (treated as no input).

Any recognition model must provide the same `predict` method; the rest of
the pipeline does not change. Note that a rule score is a geometric
fraction, while a learned model's output is a probability, so thresholds
must be chosen per model for a fair comparison.

### 6.5 Control: `control.py`, `filters.py`

- `Hysteresis`: a two-threshold switch (on at `press_at`, off at
  `release_at`) against flicker when a score hovers near one threshold.
- `HandController`: one switch per finger plus the palm flip (on `−facing`).
  Hand lost or not calibrated → all its buttons released (fail-safe).
  Within `edge_zone` the finger switches keep their state.
- `ShapeLayer`: whole-hand shapes (`controls.shapes`, palm to the camera
  only). When the bent fingers form a shape for `shapes.hold_s`, its button
  replaces the finger buttons of that hand; fingers still bent afterwards
  stay mute until they straighten. The fingers of a closing hand do not
  arrive together, so a finger button waits up to `shapes.wait_s`, but only
  while at least 3 fingers score above `shapes.closing_score`: a finger bent
  on its own is not delayed. Replayed on the recordings with models that
  never saw the person: 59 of 64 fists and 9 of 10 V signs recognised (few
  V signs, so a rough estimate); unwanted finger presses during fists fell
  from 307 to 26; single presses found 485 instead of 491 of 534, on average
  6 ms later; 35 unasked R3/L3 presses in 104 minutes, 15 of them in the
  blocks that ask for fists and shapes. The metrics in section 7 are
  measured before this layer.
- `OneEuroFilter` (Casiez, Roussel, Vogel, CHI 2012): exponential smoothing
  whose cutoff frequency grows with the (smoothed) speed:
  `cutoff = min_cutoff + beta·|speed|`. Strong smoothing at rest removes
  jitter; weak smoothing during fast moves avoids lag. Reset when the hand
  is lost.
- `StickMapper`: places the ring where the filtered palm is held still for
  `place_hold_s` without any button of that hand (centre = mean position,
  radius = `radius` × median hand scale), then maps the palm offset to
  `[-1, 1]` (image y inverted) through a radial dead zone with rescaling.
  The ring is never moved automatically.
- `GamepadController`: both hands → one frozen `GamepadState`; `view()`
  methods give frozen copies for the debug window.

Known limits: the ring is fixed in pixels, so moving towards or away from
the camera changes stick sensitivity (press `r`); one frame without a hand
releases its buttons; there is no minimum press duration.

### 6.6 Messages: `messages.py`

The protocol between agents. All messages are frozen dataclasses.

- `Button` (`StrEnum`): the 16 digital inputs; triggers are digital in this
  version. `Stick` = `(x, y)`, each in `[-1, 1]`, x right, y up (Xbox
  convention).
- `GamepadState`: the **full** state at one moment (sticks and the set of
  held buttons), not a list of changes. Sending it again is harmless and a
  lost message is repaired by the next one, which is what makes latest-only
  slots and a fixed-rate output possible. `GamepadState()` is the neutral
  pad. `timestamp` and `times` are excluded from equality, so `==` compares
  inputs only. Stick ranges are validated on creation.
- `TrackedMsg` (perception → recognition), `RecognizedMsg`
  (recognition → control). The camera frame travels by reference for the
  debug window; messages must not be modified after sending.

### 6.7 Output layer: `output/`

The only platform-specific part. `GamepadOutput` (`base.py`) is an abstract
class with `send(state)` (apply the whole state; called at 60 Hz) and
`close()`; it is a context manager so the virtual device is always removed.
`create_output(name)` picks an implementation and imports it lazily
(`evdev` exists only on Linux, `vgamepad` only on Windows).

| Implementation | Platform | How |
|---|---|---|
| `VgamepadOutput` | Windows | `vgamepad` → ViGEmBus driver → virtual Xbox 360 pad seen through XInput. Each `send` resets the report, sets the full state and calls `update()`. |
| `EvdevOutput` | Linux | uinput device with the name, USB ids, buttons and axes of the kernel's Xbox 360 driver (xpad), so SDL and Steam apply the Xbox mapping. Sticks are 16-bit axes with y inverted (Linux y grows down), triggers 0–255, D-pad is a hat axis pair; `syn()` makes one report atomic. |
| `ConsoleOutput` | any | prints the state when it changes |
| `NullOutput` (`agents/output.py`) | any | sends nothing; for measuring the pipeline |

To check an output end to end, run `run.py --output auto` and look at the
pad in Steam's controller settings (or `joy.cpl` on Windows).

D-pad: opposite directions may be held together (as sent on Windows). On
Linux the D-pad of an Xbox 360 pad is a hat axis pair that cannot hold up
and down at once, so there they cancel out; Linux is only used for
development. Triggers are sent as fully pressed or released.

Known risk: ViGEmBus is no longer maintained by its author; it works on the
test machine, but future Windows updates may break it.

### 6.8 Pipeline and agents: `latest.py`, `latency.py`, `agents/`, `pipeline.py`

- `LatestSlot`: one-message mailbox guarded by a `threading.Condition`.
  `put` replaces the message and wakes the reader; `get(timeout)` waits for a
  message not yet taken (one reader per slot); `peek` returns the newest
  message without waiting or taking it. `dropped` counts messages replaced
  before they were read.
- `Agent` (`agents/base.py`): a `threading.Thread` whose `run` calls the
  subclass's `loop`, stores any exception in `error` and sets the shared stop
  event. Resources (camera, virtual pad) are opened inside the thread that
  uses them. Loops wait at most `POLL_S` (0.1 s) for a message, then check
  the stop event.
- `PerceptionAgent`: `HandTracker.read()` → `TrackedMsg`; counts camera FPS.
- `RecognitionAgent`: features + `model.predict` → `RecognizedMsg`.
- `ControlAgent`: applies window commands between frames, runs
  `GamepadController`, publishes `GamepadState` and a `ControlSnapshot`.
- `OutputAgent`: every `1/output_hz` s sends the newest state, or the
  neutral state if it is older than `stale_after_s`; records the stage
  delays the first time each state is sent. The next tick is scheduled from
  the previous deadline, not from "now", so sleep errors do not accumulate;
  after falling behind by more than a period it restarts from now instead of
  sending a burst. Sends the neutral state before closing.
- `latency.py`: `stage_delays_ms` turns `times` into delays per stage
  (`perception`, `recognition`, `control`, `output`, `total`);
  `LatencyStats` keeps a sliding window and reports median and 95th
  percentile, optionally every sample for CSV; `RateMeter` gives events per
  second. All use `time.perf_counter()` and a lock.
- `Pipeline`: creates the slots, measurement objects and agents and connects
  them; a context manager that starts all agents and on exit sets the stop
  event and joins them. `error` returns the first agent error.

Threads, not processes: Python code holds the GIL, but OpenCV and MediaPipe
release it in native code and the Python stages take well under 1 ms.

### 6.9 Debug window: `overlay.py`, `scripts/run.py`

OpenCV windows must be driven from the main thread, so `run.py` keeps only
the window there: it takes the newest `ControlSnapshot`, draws on a copy of
the frame (landmarks, rings, hand panels from `overlay.py`) and adds camera
FPS, output rate, median/p95 delay per stage and dropped messages.
`cv2.waitKey` both reads keys and keeps the window responsive. Keys and
window closing end the loop; `r` is sent to the control agent as a command.
With `--log-latency` the per-frame stage times are written after the
pipeline has stopped.

### 6.10 Dataset recording: `recording/`, `scripts/record_dataset.py`

Participants record at home (different cameras and rooms).
Participants are pseudonyms `P01`, `P02`,
...; the mapping to real people is kept outside the repository.

- `recording/protocol.py`: the session timeline (~6.6 min, protocol
  version 5), built from a seed that is saved with the recording
  (`build_protocol(seed, version)` also rebuilds version 4, so old sessions
  are still checked against their seed). Blocks:
  rest (15 s, three times, to measure false activations and fatigue), every
  finger alone twice, 4 two-button combinations, 3 palm flips (left, right,
  both; 6 in version 4), every finger bent on a flipped hand (version 5: one
  hand at a time, the hand stays flipped and relaxed between the presses;
  before, a flipped hand always had straight fingers and the MLP learned
  "flipped = nothing bent", so buttons died while LT/RT was held), fists (left,
  right, both) and 3 named hand shapes with 3-4 bent fingers (thumb up,
  point, V sign, horns), and 5 presses while the hands move around guide
  rings (drawn around each hand when the block starts, with a dot to follow,
  one lap per 3 s). Fists and shapes are there so later buttons built from
  several fingers (L3/R3 = fist, maybe Start/Select) have training data:
  otherwise no frame would have more than two bent fingers. Every pose is
  held 1.5-3 s and followed by a 4-5 s rest, with the next pose shown the
  whole time (versions 1-2 were too fast to read).
  The window shows a countdown bar,
  and the participant changes pose when it is full: cued timing is far more
  precise than reacting to "now". Frames within 0.25 s of a change of target
  are labelled `transition` and ignored by training and metrics.
- `recording/writer.py`: one folder per session, every file aligned by frame
  index: `landmarks.npz` (float32, NaN where a hand is not seen),
  `labels.csv` (phase, segment, target flag per finger, flips, movement,
  visibility), `meta.yaml` (participant, condition, seed, versions, FPS,
  aborted flag), `hand_L.mp4`/`hand_R.mp4` (128x128 crops for the CNN,
  black when the hand is missing; never the full frame; `--no-images` turns
  them off) and a copy of the participant's calibration.
- The script refuses to start without a calibration for the participant
  (the rule baseline is evaluated on the same data) and packs each session
  into `<recordings_dir>/<participant>_<session>.zip` for sending.

`scripts/check_recordings.py` (logic in `recording/check.py`) first unpacks
participants' zips, accepting only the expected `P??/S??_*/file` layout
inside the zip's own session folder (the zips come from other computers, so
no absolute paths or `..`; and a duplicated zip such as
`P05_S01_normal (1).zip`, when two people used the same ID, is skipped
instead of overwriting the first session), then
checks each session: integrity (all files agree on the frame count; labels
match the timeline rebuilt from the seed), capture (FPS, longest pause,
share of frames with each hand) and agreement with the rule baseline using
the participant's calibration (asked-for bends seen as bent, fingers bent
at rest, palm flips seen, and from protocol 5 bends seen on a flipped
hand, `flip_press_agree`). Agreement is not accuracy, the rule model has
its own errors, but a low value flags swapped hands, a participant lagging
behind the bar or a shallow calibration. Nothing is deleted.

Splits are by participant, never by frame or segment: neighbouring frames
are almost identical, so a random split would leak test data into training.

On-screen texts of the recording and calibration windows come from
`ui_text.py` in the language of `ui.language` in `config.yaml` (`ru` by
default, `en`). OpenCV cannot draw Cyrillic, so they are drawn with Pillow
and a system TrueType font (Arial on Windows, DejaVu/Noto/Liberation on
Linux); without such a font the texts fall back to English drawn by OpenCV.
The protocol keeps only keys (finger, shape, side), `Target.text(ui)`
builds the sentence.

### 6.11 Dataset and evaluation: `dataset.py`, `evaluation.py`, `scripts/evaluate.py`

`dataset.py` turns session folders into arrays. One sample is one hand in
one frame; the left hand is mirrored (x -> -x) so one model serves both
hands. Three feature sets (`FEATURE_SETS`, chosen with
`recognition.features` in `config.yaml` or `train.py --features`), all
ending with the five bend values of `features.py` divided by 100 (columns
63-67):

| Set | Landmarks (63 numbers) | Extra |
|---|---|---|
| `palm` | in the hand's own axes: origin at the wrist, y = wrist -> middle knuckle, x = across the knuckles made perpendicular to y, z = out of the palm; divided by the hand size | - |
| `camera` | relative to the wrist, divided by the hand size, in the camera's axes | - |
| `camera_facing` | as `camera` | palm facing (the first models) |

Why: with `camera_facing`, and with only straight-fingered flipped hands in
the data (protocol 4), the MLP learned that a flipped hand never bends a
finger, so buttons died while LT/RT was held. `palm` removes the
front/back difference by rotation (on the recorded data the flipped and
the normal relaxed hand moved from 2.2 to 1.2 times the normal spread
apart); `camera` only drops the facing input and relies on protocol 5 data.
Leave-one-person-out on 4 people, 3 seeds, unflipped hands only: MLP
`camera_facing` F1 0.75 and 2.3 false presses per minute, `palm` 0.73 and
4.5. With protocol 5 data (2026-12-23, 6 people, 3 seeds; flipped-hand
presses exist for 3 of them), MLP:

| Set | F1 | F1, flipped hand | False presses / min |
|---|---|---|---|
| `palm` | 0.73 | 0.44 | 3.6 |
| `camera` | 0.74 | 0.45 | 2.5 |
| `camera_facing` (used now) | 0.74 | 0.46 | 2.5 |

`camera` and `camera_facing` differ less than the noise between runs
(`scripts/compare_features.py`). The measured
palm side is always kept as `SessionData.facing` for the controller and
the metrics. A saved network stores its column names, so `NumpyNet` knows
its feature set and the live program computes the same features
(`MLPModel.features`); networks trained before the sets existed load as
`camera_facing`. Features are computed with the same functions as the live
pipeline, so training and live features cannot drift apart. `windows()`
cuts causal windows of consecutive frames (past and present only, never
across a frame where the hand was lost) for the sequence model. Sessions of
protocol versions 1-2 and aborted sessions are skipped.

`evaluation.py` gives the same metrics for every model (anything with
`scores(session) -> (M, 5)` in [0, 1]):
- frame metrics on trusted frames: precision, recall, F1 and confusion
  counts per finger, threshold 0.5, apart for unflipped hands (the main
  numbers) and for flipped ones (`macro_f1_flipped`, from protocol 5 on);
- event metrics: the scores of the whole session go through the live
  `HandController` (hysteresis, release when the hand is lost, hold when
  edge-on). A press event that overlaps no asked-for stretch of that finger
  is a false press (reported per minute, overall and in rest frames); an
  asked-for stretch without a press is a missed press; the press delay is
  measured from the moment the bar asked for the press, so it includes the
  participant's own timing and is meant for comparing models, not as the
  system latency.

`scripts/evaluate.py` prints the tables and saves a JSON per run in
`paths.results_dir`.

### 6.12 Learned models: `models/mlp.py`, `models/cnn1d.py`, `models/numpy_net.py`, `scripts/train.py`

- **MLP** (one frame): dense 68 (69 with `camera_facing`) -> 64 -> 32 -> 5, ReLU, dropout 0.2.
- **1D-CNN** (time): a causal window of the last 15 frames (half a second)
  of one hand, `dataset.padded_windows` (every frame gets a window; missing
  history right after the hand appears repeats its oldest frame, as the
  live buffer will). Conv1D 16 kernel 1 (a per-frame dense layer), two
  Conv1D 16 kernel 5 ("valid": 15 -> 11 -> 7 positions), flatten, dropout
  0.3, dense 5. Kept small (about 4 300 weights): a first version with
  23 000 learned the few thousand windows of one session by heart and then
  answered "never bent".

Both end in five sigmoids (multi-label: several fingers can be bent at
once) and are trained with a weighted binary cross-entropy: a bent finger
is rare (1-3 % of the frames), so missing one costs 5 times more
(`POS_WEIGHT`); without it the models learned to answer "never bent". Inputs
are standardised with the training mean and standard deviation (saved with
the weights). Training rows are trusted frames, flipped hands included
(with relaxed fingers up to protocol 4, also bent from protocol 5). A fifth of the training chunks is validation for early
stopping (patience 15); the seed is fixed.

Split: `--test-participants` (all sessions of these people are the test
set), `--test-sessions`, or, while there are too few sessions, 30 s chunks
inside each session (even train, odd test; `dataset.chunk_split`), reported
as a development split. Whole chunks rather than random frames, because
neighbouring frames are near copies and a random split leaks them into
training. Settings should be chosen on validation data, never on the test
set.

Keras (uv group `train`) is used only for training. `export_layers` turns
the Keras layers into a small description plus weights, `save_net` writes
them to `models/<model>.npz` (not in git) and `NumpyNet` runs dense, conv1d
and flatten layers in numpy; the training script checks that numpy and
Keras give the same output. Cost on the development machine: about 0.02 ms
(MLP) and 0.06 ms (1D-CNN) per hand and frame. The script evaluates the
rule and every trained model on the same test data and saves the table to
`paths.results_dir`. `--no-save` keeps `models/` as it is (experiments).

`scripts/compare_features.py` runs `train.py --no-save` for every feature
set, every participant as the test person and several seeds (one training
run can be lucky with few people; the 1D-CNN moved by about 0.1 F1 between
seeds), and prints the mean per feature set and model (F1, flipped-hand
F1, false presses per minute, missed presses), plus CSV and Markdown
tables in `paths.results_dir`.

### 6.13 Workflow: from participants' zips to a trained model

1. Put the zips into `paths.recordings_dir` (`data/recordings/`).
2. `uv run python scripts/check_recordings.py`: unpacks new zips, one line
   per session; look at BAD and WARN lines before training.
3. `uv run python scripts/evaluate.py --model rule`: rule baseline on all
   sessions (no training involved, so every session is fair test data).
4. `uv sync --group train` once, then
   `uv run python scripts/train.py --test-participants P03`: trains the MLP
   and the 1D-CNN on everybody else and tests them and the rule on that
   person. Repeat with other people in the
   test set to see how much the numbers vary, or run
   `scripts/compare_features.py` for all people, feature sets and seeds.
5. Set the chosen `recognition.features`, then
   `uv run python scripts/train.py --final --model mlp cnn1d` for the live
   program.

## 7. Measurement

In-process latency (`run.py --log-latency`, one CSV row per frame): stamps
`capture`, `tracked`, `recognized`, `controlled`, `sent` and the stage
delays in ms. First measurement, Linux, headless, rule model, 6 s:

| Stage | Median ms | p95 ms |
|---|---|---|
| perception (MediaPipe) | 15.1 | 15.9 |
| recognition | 0.0 | 0.1 |
| control | 0.1 | 0.1 |
| output (wait for the 60 Hz tick) | 9.0 | 14.0 |
| total | 24.3 | 28.5 |

Camera 30 FPS, output 60 Hz, no dropped messages between agents. These
numbers start when `read()` returns a frame and end when the state is
handed to the driver: camera exposure and transfer, and the game's own
input handling, are not included. End-to-end latency will be measured with
a slow-motion phone video showing the hand and the screen.

### 7.1 Recognition quality

`scripts/compare_features.py`, 2026-12-23: 6 people, 18 complete sessions,
104 minutes. Leave-one-person-out (the tested person is never in training),
mean over people, for the learned models also over 3 seeds. Learned models
with the `camera_facing` features:

| Model | F1 | F1, flipped hand* | False presses / min | ... at rest | Missed | Delay ms** |
|---|---|---|---|---|---|---|
| rule | 0.62 | 0.33 | 5.5 | 4.1 | 8% | 293 |
| MLP (live program) | 0.74 | 0.46 | 2.5 | 2.0 | 8% | 291 |
| 1D-CNN | 0.66 | 0.38 | 3.5 | 2.4 | 10% | 367 |

\* Only 3 people have finger presses on a flipped hand. \*\* From the change
on the screen to the press, so it includes the person's own reaction.

Limits: only 6 people; the feature set was chosen on the same people it is
reported for, which makes the numbers slightly optimistic; the effect of
light and distance was not measured separately; the flipped hand is the
weak spot. The final model is trained on everybody and has no test set of
its own.

## 8. Tests

```
uv run pytest
```

Tests do not need a camera or a virtual pad: `LatestSlot`, latency
statistics, the 60 Hz output agent with a recording output, hand side
labelling, the per-frame log, the recording protocol, the session writer
(file alignment, hand crops at the frame edge) and the session check
(frame count mismatch, labels changed against the seed, unsafe zips), the
dataset loader (mirroring, causal windows) and the event metrics (true,
false and missed presses, delay).

## 9. External resources

| Resource | Use | Licence |
|---|---|---|
| [MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker) | hand landmarks | Apache 2.0 |
| [OpenCV](https://opencv.org/) | camera capture, drawing | Apache 2.0 |
| [vgamepad](https://github.com/yannbouteiller/vgamepad) + [ViGEmBus](https://github.com/nefarius/ViGEmBus) | virtual Xbox 360 pad on Windows | MIT / BSD-3-Clause |
| [python-evdev](https://github.com/gvalkov/python-evdev) | virtual pad on Linux (uinput) | BSD-3-Clause |
| [One Euro filter](https://gery.casiez.net/1euro/) | stick smoothing | paper: Casiez, Roussel, Vogel, CHI 2012 |
| [HaGRID](https://github.com/hukenovs/hagrid) | planned: pre-training and robustness checks | to be verified before publishing models |

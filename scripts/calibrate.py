"""Per-user calibration of finger bend angles.

The window asks for one pose at a time, for both hands at once: first a
relaxed open hand, then each finger bent on its own. Every pose has a
"get ready" pause (frames of the transition are not used) and then about
1.5 s of recording. The median bend of every finger is saved to
<calibration_dir>/<user>.yaml, and the raw landmarks of every recorded frame
to <user>_raw.npz, so new features can be tested later on the same data.

Run:  uv run python scripts/calibrate.py [--user NAME] [--config config.yaml]
Keys: SPACE starts, q or Esc aborts without saving.
"""

import argparse
import statistics
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from gamepad.calibration import NEUTRAL, Calibration, HandCalibration, calibration_path
from gamepad.config import DEFAULT_CONFIG, load_config
from gamepad.features import Finger, compute_features
from gamepad.overlay import GREEN, RED, WHITE, YELLOW, draw_hand, put_banner, put_text
from gamepad.tracking import HandTracker, image_size

STEPS = [
    (NEUTRAL, "Relax both hands: open, palms to the camera"),
    (Finger.THUMB.value, "Fold both THUMBS across the palm"),
    (Finger.INDEX.value, "Bend both INDEX fingers"),
    (Finger.MIDDLE.value, "Bend both MIDDLE fingers"),
    (Finger.RING.value, "Bend both RING fingers"),
    (Finger.PINKY.value, "Bend both LITTLE fingers"),
]
PREPARE_S = 2.5    # time to take the pose; these frames are thrown away
RECORD_S = 1.5     # time the pose is recorded
MIN_SAMPLES = 10   # fewer frames with a hand than this = the step failed for that hand
MIN_MARGIN = 30.0  # degrees between relaxed and bent; less = warn


def build_calibration(samples: dict) -> tuple[Calibration, list[str]]:
    """samples[pose][side] = list of HandFeatures, one per frame.

    The median is used instead of the mean: one frame where MediaPipe got
    the hand wrong would shift a mean, but not a median."""
    hands, problems = {}, []
    for side in ("L", "R"):
        missing = [pose for pose, _ in STEPS if len(samples[pose][side]) < MIN_SAMPLES]
        if missing:
            problems.append(f"{side} hand: not enough frames in {', '.join(missing)}, hand not calibrated")
            continue
        poses = {
            pose: {f: statistics.median(feat.bend[f] for feat in samples[pose][side]) for f in Finger}
            for pose, _ in STEPS
        }
        hands[side] = HandCalibration(poses)
    return Calibration(hands), problems


def print_summary(calibration: Calibration) -> None:
    for side, hand in calibration.hands.items():
        print(f"\n{side} hand    relaxed   bent   margin")
        for f in Finger:
            m = hand.margin(f)
            warn = "  <- weak, repeat calibration" if m < MIN_MARGIN else ""
            print(f"  {f.value:<7} {hand.neutral(f):6.0f} {hand.bent(f):7.0f} {m:7.0f}{warn}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--user", default="default", help="name of the calibration file")
    args = parser.parse_args()
    cfg = load_config(args.config)

    samples = defaultdict(lambda: defaultdict(list))  # samples[pose][side] -> list
    raw = defaultdict(list)  # raw["index_R_world"] -> list of (21, 3) arrays
    step = -1          # -1 = waiting for SPACE
    step_start = 0.0
    finished = False

    with HandTracker(cfg) as tracker:
        while (tf := tracker.read()) is not None:
            frame = tf.image
            for hand in tf.hands.values():
                draw_hand(frame, hand)

            if step == -1:
                put_banner(frame, "Show both hands, press SPACE to start", YELLOW)
            else:
                pose, prompt = STEPS[step]
                elapsed = tf.timestamp - step_start
                put_banner(frame, f"{step + 1}/{len(STEPS)}  {prompt}", WHITE)
                if elapsed < PREPARE_S:
                    put_text(frame, f"get ready {PREPARE_S - elapsed:.1f}", (10, 70), 0.8, YELLOW, 2)
                elif elapsed < PREPARE_S + RECORD_S:
                    put_text(frame, "RECORDING - hold still", (10, 70), 0.8, RED, 2)
                    for side, hand in tf.hands.items():
                        feat = compute_features(hand.image_points, hand.world_points,
                                                side, tracker.mirrored, image_size(frame))
                        samples[pose][side].append(feat)
                        raw[f"{pose}_{side}_image"].append(hand.image_points)
                        raw[f"{pose}_{side}_world"].append(hand.world_points)
                else:
                    step += 1
                    step_start = tf.timestamp
                    if step == len(STEPS):
                        finished = True
                        break
                seen = " ".join(sorted(tf.hands)) or "none"
                put_text(frame, f"hands seen: {seen}", (10, 100), 0.6,
                         GREEN if len(tf.hands) == 2 else RED, 2)

            cv2.imshow("Calibration (SPACE start, q abort)", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" ") and step == -1:
                step, step_start = 0, tf.timestamp
    cv2.destroyAllWindows()

    if not finished:
        print("Calibration aborted, nothing saved.")
        return
    calibration, problems = build_calibration(samples)
    for p in problems:
        print("WARNING:", p)
    if not calibration.hands:
        print("No hand calibrated, nothing saved.")
        return
    print_summary(calibration)
    path = calibration_path(cfg, args.user)
    calibration.save(path)
    raw_path = path.with_name(f"{path.stem}_raw.npz")
    # One array of shape (frames, 21, 3) per pose, hand and coordinate type.
    np.savez_compressed(raw_path, **{k: np.stack(v) for k, v in raw.items()})
    print(f"\nSaved {path}\nSaved {raw_path}")


if __name__ == "__main__":
    main()

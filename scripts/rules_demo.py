"""Rule baseline live: finger scores, hysteresis, pressed buttons and sticks.

The camera image is in the middle; the left and right hand panels are on
side bars so they never cover the hands. Each panel has one bar per finger
(its score from 0 = relaxed to 1 = bent) with two marks: where the button
is pressed (red) and released (yellow).

Stick rings: at the start, hold each hand still for a few seconds with no
button pressed; an arc around the palm fills up and the ring is placed
there. Outer circle = full deflection, inner circle = dead zone, green line =
the stick. Press r to place both rings again.

Optionally the state is sent to a real (virtual) gamepad.

Run:  uv run python scripts/rules_demo.py [--user NAME] [--output none|console|evdev|vgamepad|auto]
Keys: r places the stick rings again, q or Esc quits. The window can be resized.
"""

import argparse
import contextlib
from pathlib import Path

import cv2

from gamepad.calibration import Calibration, calibration_path
from gamepad.config import DEFAULT_CONFIG, load_config
from gamepad.control import GamepadController
from gamepad.features import compute_features
from gamepad.messages import Button
from gamepad.models.rule import RuleModel
from gamepad.output import OUTPUT_NAMES, create_output
from gamepad.overlay import (GREEN, SIDE_W, compose_canvas, draw_hand, draw_hand_panel,
                             draw_ring, put_banner)
from gamepad.tracking import HandTracker, image_size

WINDOW = "Rule baseline (r: place rings, q: quit)"
WINDOW_SCALE = 1.5  # initial window size relative to the canvas


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--user", default="default")
    parser.add_argument("--output", choices=("none",) + OUTPUT_NAMES, default="none")
    args = parser.parse_args()
    cfg = load_config(args.config)

    cal_path = calibration_path(cfg, args.user)
    if not cal_path.exists():
        raise SystemExit(f"No calibration at {cal_path}. Run scripts/calibrate.py first.")
    calibration = Calibration.load(cal_path)
    for side in ("L", "R"):
        if side not in calibration.hands:
            print(f"WARNING: {side} hand is not calibrated, its buttons are ignored.")
    model = RuleModel(calibration)
    controller = GamepadController(cfg)

    # WINDOW_NORMAL: the window can be resized with the mouse, the image scales.
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    window_sized = False

    output = create_output(args.output) if args.output != "none" else contextlib.nullcontext()
    with HandTracker(cfg) as tracker, output as out:
        while (tf := tracker.read()) is not None:
            frame = tf.image
            features, scores = {}, {}
            for side, hand in tf.hands.items():
                draw_hand(frame, hand)
                features[side] = compute_features(hand.image_points, hand.world_points,
                                                  side, tracker.mirrored, image_size(frame))
                scores[side] = model.predict(features[side])
            state = controller.update(features, scores, tf.timestamp)
            if out is not None:
                out.send(state)

            sticks = {"L": state.left_stick, "R": state.right_stick}
            for side, mapper in controller.sticks.items():
                draw_ring(frame, mapper.view(), sticks[side])

            # Canvas: [left panel | camera image | right panel]
            w, h = image_size(frame)
            canvas = compose_canvas(frame)
            for side, x0 in (("L", 10), ("R", SIDE_W + w + 10)):
                draw_hand_panel(canvas, x0, side, features.get(side), scores.get(side, {}),
                                controller.hands[side].view(), controller.sticks[side].view(),
                                sticks[side], cfg["rules"])
            pressed = " ".join(b.value for b in Button if b in state.pressed) or "-"
            put_banner(canvas, f"pressed: {pressed}", GREEN, y=h - 12)

            if not window_sized:
                cv2.resizeWindow(WINDOW, int(canvas.shape[1] * WINDOW_SCALE),
                                 int(canvas.shape[0] * WINDOW_SCALE))
                window_sized = True
            cv2.imshow(WINDOW, canvas)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("r"):
                controller.reset_rings()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

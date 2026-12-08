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
import numpy as np

from gamepad.calibration import Calibration, calibration_path
from gamepad.config import DEFAULT_CONFIG, load_config
from gamepad.control import GamepadController, HandController, StickMapper
from gamepad.features import Finger, HandFeatures, compute_features
from gamepad.messages import Button, Stick
from gamepad.models.rule import RuleModel
from gamepad.output import OUTPUT_NAMES, create_output
from gamepad.overlay import GRAY, GREEN, RED, WHITE, YELLOW, draw_hand, put_banner, put_text
from gamepad.tracking import HandTracker, image_size

WINDOW = "Rule baseline (r: place rings, q: quit)"
WINDOW_SCALE = 1.5  # initial window size relative to the canvas
SIDE_W = 250        # width of each side bar, pixels
BAR_W = 100


def draw_panel(canvas, x0: int, side: str, feat: HandFeatures | None, scores: dict[Finger, float],
               ctrl: HandController, mapper: StickMapper, stick: Stick, cfg: dict) -> None:
    y = 30
    put_text(canvas, f"{side} hand", (x0, y), 0.7, YELLOW, 2)
    if feat is None:
        put_text(canvas, "not visible", (x0, y + 30), 0.5, GRAY, 1)
        return
    if not scores:
        put_text(canvas, "not calibrated", (x0, y + 30), 0.5, RED, 1)
        return
    press_x = x0 + 110 + int(cfg["rules"]["press_at"] * BAR_W)
    release_x = x0 + 110 + int(cfg["rules"]["release_at"] * BAR_W)
    y += 10
    for finger in Finger:
        y += 24
        button = ctrl.finger_buttons[finger]
        on = ctrl.fingers[finger].state
        put_text(canvas, f"{finger.value:<6} {button.value}", (x0, y), 0.42, GREEN if on else WHITE, 1)
        bar = int(scores[finger] * BAR_W)
        cv2.rectangle(canvas, (x0 + 110, y - 10), (x0 + 110 + bar, y), GREEN if on else GRAY, -1)
        cv2.rectangle(canvas, (x0 + 110, y - 10), (x0 + 110 + BAR_W, y), WHITE, 1)
        cv2.line(canvas, (press_x, y - 13), (press_x, y + 3), RED, 2)
        cv2.line(canvas, (release_x, y - 13), (release_x, y + 3), YELLOW, 1)
    y += 32
    status = "EDGE (frozen)" if ctrl.edge_on else ("back" if feat.palm_facing < 0 else "palm")
    put_text(canvas, f"facing {feat.palm_facing:+.2f} {status}", (x0, y), 0.45,
             YELLOW if ctrl.edge_on else WHITE, 1)
    y += 24
    flipped = ctrl.flip.state
    put_text(canvas, f"{ctrl.flip_button.value}: {'ON' if flipped else 'off'}", (x0, y), 0.5,
             GREEN if flipped else GRAY, 2 if flipped else 1)
    y += 30
    if mapper.center is None:
        put_text(canvas, f"stick: hold still {mapper.place_progress:4.0%}", (x0, y), 0.5, YELLOW, 1)
    else:
        put_text(canvas, f"stick ({stick[0]:+.2f}, {stick[1]:+.2f})", (x0, y), 0.5, WHITE, 1)


def draw_ring(frame, mapper: StickMapper, stick: Stick) -> None:
    if mapper.center is None:
        # Not placed yet: an arc around the palm fills up while it is held still.
        if mapper.filtered_palm is not None:
            px, py = (int(c) for c in mapper.filtered_palm)
            cv2.circle(frame, (px, py), 30, GRAY, 1)
            cv2.ellipse(frame, (px, py), (30, 30), -90, 0, 360 * mapper.place_progress, YELLOW, 4)
        return
    cx, cy = (int(c) for c in mapper.center)
    r = int(mapper.radius)
    cv2.circle(frame, (cx, cy), r, WHITE, 1)                           # full deflection
    cv2.circle(frame, (cx, cy), int(r * mapper.dead_zone), GRAY, 1)    # dead zone
    if mapper.filtered_palm is not None:
        px, py = (int(c) for c in mapper.filtered_palm)
        cv2.circle(frame, (px, py), 6, YELLOW, -1)                     # smoothed palm
    end = (int(cx + stick[0] * r), int(cy - stick[1] * r))  # stick y is up, image y is down
    cv2.line(frame, (cx, cy), end, GREEN, 3)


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
                draw_ring(frame, mapper, sticks[side])

            # Canvas: [left panel | camera image | right panel]
            w, h = image_size(frame)
            canvas = np.zeros((h, w + 2 * SIDE_W, 3), dtype=np.uint8)
            canvas[:, SIDE_W:SIDE_W + w] = frame
            for side, x0 in (("L", 10), ("R", SIDE_W + w + 10)):
                draw_panel(canvas, x0, side, features.get(side), scores.get(side, {}),
                           controller.hands[side], controller.sticks[side], sticks[side], cfg)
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

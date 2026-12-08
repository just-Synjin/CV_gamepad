"""Rule baseline live: calibrated finger scores, hysteresis and pressed buttons.

Each hand gets a panel with one bar per finger (its score from 0 = relaxed
to 1 = bent) and two marks: where the button is pressed and where it is
released. Pressed buttons are listed at the bottom. Optionally the state is
sent to a real (virtual) gamepad.

Run:  uv run python scripts/rules_demo.py [--user NAME] [--output none|console|evdev|vgamepad|auto]
Quit: q or Esc in the window.
"""

import argparse
import contextlib
from pathlib import Path

import cv2

from gamepad.calibration import Calibration, calibration_path
from gamepad.config import DEFAULT_CONFIG, load_config
from gamepad.control import GamepadController, HandController
from gamepad.features import Finger, compute_features
from gamepad.messages import Button
from gamepad.models.rule import RuleModel
from gamepad.output import OUTPUT_NAMES, create_output
from gamepad.overlay import BLACK, GRAY, GREEN, RED, WHITE, YELLOW, draw_hand, put_banner, put_text
from gamepad.tracking import HandTracker

BAR_W = 100


def draw_panel(frame, side: str, scores: dict[Finger, float], ctrl: HandController,
               facing: float, cfg: dict) -> None:
    x0 = 10 if side == "L" else frame.shape[1] - 240
    y = 60
    cv2.rectangle(frame, (x0 - 5, y - 20), (x0 + 230, y + 160), BLACK, -1)
    put_text(frame, f"{side} hand", (x0, y), 0.6, YELLOW, 2)
    if not scores:
        put_text(frame, "not calibrated", (x0, y + 25), 0.5, RED, 1)
        return
    press_x = x0 + 110 + int(cfg["rules"]["press_at"] * BAR_W)
    release_x = x0 + 110 + int(cfg["rules"]["release_at"] * BAR_W)
    for finger in Finger:
        y += 22
        button = ctrl.finger_buttons[finger]
        on = ctrl.fingers[finger].state
        put_text(frame, f"{finger.value:<6} {button.value}", (x0, y), 0.42, GREEN if on else WHITE, 1)
        bar = int(scores[finger] * BAR_W)
        cv2.rectangle(frame, (x0 + 110, y - 10), (x0 + 110 + bar, y), GREEN if on else GRAY, -1)
        cv2.rectangle(frame, (x0 + 110, y - 10), (x0 + 110 + BAR_W, y), WHITE, 1)
        cv2.line(frame, (press_x, y - 13), (press_x, y + 3), RED, 2)      # press mark
        cv2.line(frame, (release_x, y - 13), (release_x, y + 3), YELLOW, 1)  # release mark
    y += 26
    flipped = ctrl.flip.state
    status = "EDGE (frozen)" if ctrl.edge_on else ("back" if facing < 0 else "palm")
    put_text(frame, f"facing {facing:+.2f} {status}", (x0, y), 0.45, YELLOW if ctrl.edge_on else WHITE, 1)
    y += 20
    put_text(frame, f"{ctrl.flip_button.value}: {'ON' if flipped else 'off'}", (x0, y), 0.5,
             GREEN if flipped else GRAY, 2 if flipped else 1)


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
            print(f"WARNING: {side} hand is not calibrated and will be ignored.")
    model = RuleModel(calibration)
    controller = GamepadController(cfg)

    output = create_output(args.output) if args.output != "none" else contextlib.nullcontext()
    with HandTracker(cfg) as tracker, output as out:
        while (tf := tracker.read()) is not None:
            frame = tf.image
            features, scores = {}, {}
            for side, hand in tf.hands.items():
                draw_hand(frame, hand)
                features[side] = compute_features(hand.image_points, hand.world_points,
                                                  side, tracker.mirrored)
                scores[side] = model.predict(features[side])
            state = controller.update(features, scores, tf.timestamp)
            if out is not None:
                out.send(state)

            for side, feat in features.items():
                draw_panel(frame, side, scores[side], controller.hands[side], feat.palm_facing, cfg)
            pressed = " ".join(b.value for b in Button if b in state.pressed) or "-"
            put_banner(frame, f"pressed: {pressed}", GREEN, y=frame.shape[0] - 12)

            cv2.imshow("Rule baseline (q to quit)", frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

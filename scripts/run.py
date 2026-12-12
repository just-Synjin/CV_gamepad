"""Gesture gamepad, threaded pipeline: the main program.

Four agents run in their own threads (perception, recognition, control,
output at 60 Hz, see src/gamepad/pipeline.py). This main thread only shows
the debug window: hands, stick rings, finger scores, pressed buttons, camera
FPS, output rate, delay of every stage (median / 95th percentile) and
dropped messages.

Run:  uv run python scripts/run.py [--user NAME] [--output none|console|evdev|vgamepad|auto]
                                   [--model rule|mlp] [--log-latency] [--log-frames]
      --model picks the finger model (default: recognition.model in config.yaml).
      rule needs the user's calibration (scripts/calibrate.py); mlp needs
      models/mlp.npz (scripts/train.py --final) and no calibration.
      --log-latency writes one CSV row per frame into paths.latency_dir.
      --log-frames writes finger angles, scores and buttons per frame
      (run_..._frames.csv next to it), to trace false presses.
Keys: r places the stick rings again, q or Esc quits (closing the window too).
"""

import argparse
import sys
from datetime import datetime
from pathlib import Path

import cv2

from gamepad.agents.control import RESET_RINGS, ControlSnapshot
from gamepad.calibration import Calibration, calibration_path
from gamepad.config import DEFAULT_CONFIG, load_config, resolve_path
from gamepad.latency import STAGES
from gamepad.messages import Button
from gamepad.models.mlp import MLPModel
from gamepad.models.rule import RuleModel
from gamepad.output import OUTPUT_NAMES
from gamepad.overlay import (GRAY, GREEN, WHITE, YELLOW, SIDE_W, compose_canvas, draw_hand,
                             draw_hand_panel, draw_ring, put_banner, put_text)
from gamepad.pipeline import Pipeline
from gamepad.tracking import image_size

WINDOW = "Gesture gamepad (r: place rings, q: quit)"
WINDOW_SCALE = 1.5
STATS_Y = 330  # where the measurement block starts in the side panels


def draw_snapshot(snap: ControlSnapshot, cfg: dict):
    """The debug canvas for one frame, drawn only from the frozen snapshot."""
    frame = snap.frame.image.copy()  # draw on a copy, never on a message
    state = snap.state
    sticks = {"L": state.left_stick, "R": state.right_stick}
    for hand in snap.frame.hands.values():
        draw_hand(frame, hand)
    for side, ring in snap.rings.items():
        draw_ring(frame, ring, sticks[side])
    w, h = image_size(frame)
    canvas = compose_canvas(frame)
    for side, x0 in (("L", 10), ("R", SIDE_W + w + 10)):
        draw_hand_panel(canvas, x0, side, snap.features.get(side), snap.scores.get(side, {}),
                        snap.hands[side], snap.rings[side], sticks[side], cfg["rules"])
    pressed = " ".join(b.value for b in Button if b in state.pressed) or "-"
    put_banner(canvas, f"pressed: {pressed}", GREEN, y=h - 12)
    return canvas


def load_model(name: str, cfg: dict, user: str):
    """The finger model the recognition agent will run."""
    if name == "mlp":
        path = resolve_path(cfg["paths"]["models_dir"]) / "mlp.npz"
        if not path.exists():
            raise SystemExit(f"No model at {path}. Run scripts/train.py --model mlp --final first.")
        model = MLPModel(path)
        print(f"MLP trained {model.info.get('trained', '?')} on "
              f"{len(model.info.get('split', {}).get('sessions', []))} sessions, "
              f"{model.features} features")
        return model
    cal_path = calibration_path(cfg, user)
    if not cal_path.exists():
        raise SystemExit(f"No calibration at {cal_path}. Run scripts/calibrate.py first.")
    calibration = Calibration.load(cal_path)
    for side in ("L", "R"):
        if side not in calibration.hands:
            print(f"WARNING: {side} hand is not calibrated, its buttons are ignored.")
    return RuleModel(calibration)


def draw_stats(canvas, pipe: Pipeline, model_name: str) -> None:
    """Rates and drops in the left panel, stage delays in the right one."""
    x_left, x_right = 10, canvas.shape[1] - SIDE_W + 10
    y = STATS_Y
    put_text(canvas, f"model {model_name}", (x_left, y - 24), 0.45, YELLOW)
    put_text(canvas, f"camera {pipe.camera_fps.rate():5.1f} FPS", (x_left, y), 0.45, WHITE)
    put_text(canvas, f"output {pipe.output_rate.rate():5.1f} Hz", (x_left, y + 20), 0.45, WHITE)
    put_text(canvas, "dropped messages:", (x_left, y + 46), 0.42, GRAY)
    for i, slot in enumerate(pipe.slots):
        put_text(canvas, f"  {slot.name:<11}{slot.dropped:6d}", (x_left, y + 66 + 18 * i), 0.42, GRAY)

    put_text(canvas, "delay ms  median   p95", (x_right, y), 0.42, YELLOW)
    summary = pipe.latency.summary()
    for i, (name, _, _) in enumerate(STAGES):
        med, p95 = summary.get(name, (float("nan"), float("nan")))
        color = WHITE if name == "total" else GRAY
        put_text(canvas, f"{name:<12}{med:6.1f} {p95:6.1f}", (x_right, y + 20 + 18 * i), 0.42, color)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--user", default="default")
    # The built program (scripts/build_exe.py) is started by a double click,
    # so there the virtual pad must be on without any option.
    frozen = getattr(sys, "frozen", False)
    parser.add_argument("--output", choices=("none",) + OUTPUT_NAMES,
                        default="auto" if frozen else "none")
    parser.add_argument("--model", choices=("rule", "mlp"), default=None,
                        help="finger model (default: recognition.model in config.yaml)")
    parser.add_argument("--log-latency", action="store_true",
                        help="save every frame's stage times to a CSV file")
    parser.add_argument("--log-frames", action="store_true",
                        help="save every frame's finger angles, scores and buttons to a CSV file")
    args = parser.parse_args()
    cfg = load_config(args.config)

    model = load_model(args.model or cfg["recognition"]["model"], cfg, args.user)

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    window_sized = False
    started = datetime.now()
    with Pipeline(cfg, model, args.output,
                  keep_latency_samples=args.log_latency, log_frames=args.log_frames) as pipe:
        while not pipe.stop.is_set():
            # Wait for the next snapshot. The window may be slower than the
            # camera: it then simply skips frames (counted as "view" drops),
            # the gamepad itself is not affected.
            snap = pipe.view.get(timeout=0.1)
            if snap is not None:
                canvas = draw_snapshot(snap, cfg)
                draw_stats(canvas, pipe, model.name)
                if not window_sized:
                    cv2.resizeWindow(WINDOW, int(canvas.shape[1] * WINDOW_SCALE),
                                     int(canvas.shape[0] * WINDOW_SCALE))
                    window_sized = True
                cv2.imshow(WINDOW, canvas)
            # waitKey also lets the window process its events; without it
            # the window freezes even while the agents keep working.
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("r"):
                pipe.commands.put(RESET_RINGS)
            if window_sized and cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break  # window closed with the mouse
    cv2.destroyAllWindows()

    if args.log_latency:
        path = resolve_path(cfg["paths"]["latency_dir"]) / f"run_{started:%Y%m%d_%H%M%S}.csv"
        rows = pipe.latency.save_csv(path)
        print(f"Saved {rows} latency rows to {path}")
    if args.log_frames:
        path = resolve_path(cfg["paths"]["latency_dir"]) / f"run_{started:%Y%m%d_%H%M%S}_frames.csv"
        rows = pipe.frame_log.save_csv(path)
        print(f"Saved {rows} frame rows to {path}")
    if pipe.error is not None:
        raise SystemExit(f"Stopped because an agent crashed: {pipe.error!r}")


if __name__ == "__main__":
    if getattr(sys, "frozen", False):
        # Started by a double click: keep the console open on an error,
        # otherwise it closes before the message can be read.
        try:
            main()
        except (Exception, SystemExit) as exc:  # not Ctrl+C: that is a normal way to quit
            if not (isinstance(exc, SystemExit) and exc.code in (None, 0)):
                import traceback
                traceback.print_exc()
                input("\nPress Enter to close.")
            raise
    else:
        main()

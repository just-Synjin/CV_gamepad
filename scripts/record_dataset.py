"""Record one labelled dataset session (about 5 minutes) for one participant.

The window tells the participant what to do and when: the current pose in
big letters, the next one below it, and a bar that fills up until the
change. Change pose when the bar is full, not when you have read the text.
Every camera frame is saved with the pose that was asked for at that moment
(see gamepad/recording/protocol.py for the timeline and gamepad/recording/
writer.py for the files). At the end the session folder is also packed into
a zip file, ready to be sent.

Before the first session of a participant run the calibration with the same
name:  uv run python scripts/calibrate.py --user P03

Run:  uv run python scripts/record_dataset.py --participant P03 --condition normal
      [--flip-only] [--seed N] [--no-images] [--config config.yaml]
--flip-only: short session (about 3 minutes), only finger presses on a flipped
      hand; the folder is called S.._flip.
Conditions: normal, lowlight, backlight, far, close, other.
Keys: SPACE starts, q or Esc stops early (what was recorded is kept, marked aborted).
"""

import argparse
import math
import random
import re
import shutil
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from gamepad.calibration import calibration_path
from gamepad.config import DEFAULT_CONFIG, load_config, resolve_path
from gamepad.overlay import BLACK, GRAY, GREEN, RED, WHITE, YELLOW, draw_hand
from gamepad.recording.protocol import Protocol, build_flip_protocol, build_protocol
from gamepad.recording.writer import SessionWriter, next_session_dir
from gamepad.tracking import HandTracker
from gamepad.ui_text import UIText

WINDOW = "Recording (SPACE start, q stop)"
CONDITIONS = ("normal", "lowlight", "backlight", "far", "close", "other")
WARN_BEFORE_S = 1.5  # NEXT turns yellow this long before a change (and during every rest)
ORANGE = (0, 160, 255)
HEADER_H = 96        # dark strip at the top that holds the text
GUIDE_RADIUS = 0.4   # ring radius in hand sizes (wrist -> middle knuckle): small, hand stays in frame
GUIDE_LAP_S = 3.0    # one lap of the dot around the ring
PALM_POINTS = [0, 5, 9, 13, 17]  # wrist and the four knuckles


class MoveGuide:
    """Rings for the blocks where the hands must keep moving.

    When such a block starts, each ring is placed around the hand where it
    is at that moment and then stays fixed; a dot runs around it and the
    hand follows the dot. Rings placed at fixed spots on the screen would
    not match where a participant holds the hands."""

    def __init__(self) -> None:
        self.rings: dict[str, tuple[tuple[int, int], int]] = {}  # side -> (centre, radius) in pixels

        self.palms: dict[str, tuple[int, int]] = {}  # where each palm is now

    def update(self, tf, active: bool) -> None:
        self.palms.clear()
        if not active:
            self.rings.clear()  # next moving block: placed again around the hands
            return
        h, w = tf.image.shape[:2]
        for side, hand in tf.hands.items():
            px = hand.image_points[:, :2] * (w, h)
            cx, cy = px[PALM_POINTS].mean(axis=0)
            self.palms[side] = (int(cx), int(cy))
            if side not in self.rings:
                radius = max(GUIDE_RADIUS * float(np.linalg.norm(px[9] - px[0])), 30.0)
                self.rings[side] = ((int(cx), int(cy)), int(radius))

    def draw(self, frame, t: float) -> None:
        angle = 2 * math.pi * t / GUIDE_LAP_S
        for (cx, cy), r in self.rings.values():
            cv2.circle(frame, (cx, cy), r, ORANGE, 2)
            dot = (int(cx + r * math.cos(angle)), int(cy + r * math.sin(angle)))
            cv2.circle(frame, dot, 9, ORANGE, -1)
        for palm in self.palms.values():  # the point that has to follow the dot
            cv2.circle(frame, palm, 6, WHITE, -1)
            cv2.circle(frame, palm, 6, ORANGE, 2)


def fmt_time(seconds: float) -> str:
    return f"{int(seconds) // 60}:{int(seconds) % 60:02d}"


def draw_prompt(frame, ui: UIText, protocol: Protocol, t: float, hands_seen: int) -> None:
    """Current pose, next pose and the bar that fills until the change."""
    h, w = frame.shape[:2]
    i = protocol.index_at(t)
    if i is None:
        return
    seg = protocol.segments[i]
    run_start, change_at, following = protocol.run_at(t)
    fraction = min(max((t - run_start) / max(change_at - run_start, 1e-6), 0.0), 1.0)
    active = bool(seg.target.bent or seg.target.flipped)

    cv2.rectangle(frame, (0, 0), (w, HEADER_H), BLACK, -1)
    cv2.rectangle(frame, (0, h - 36), (w, h), BLACK, -1)
    cv2.rectangle(frame, (0, h - 36), (int(w * fraction), h), YELLOW, -1)  # change pose when full
    texts = []
    now = ui.tr("now", text=seg.target.text(ui))
    texts.append((now, (10, 8), ui.fit_size(now, 32, w - 20), GREEN if active else WHITE))
    if following is not None:
        # While resting, the next pose is what matters: show it bright the
        # whole time, so there is time to read it before the bar is full.
        # A flipped hand with relaxed fingers between flipped presses is a
        # rest too.
        resting = not seg.target.bent and (not seg.target.flipped or seg.kind == "flip_single")
        soon = resting or change_at - t < WARN_BEFORE_S
        nxt = ui.tr("next", text=following.target.text(ui))
        texts.append((nxt, (10, 54), ui.fit_size(nxt, 26, w - 20), YELLOW if soon else GRAY))
        # Seconds left, white on a black box: readable over the yellow bar.
        left = f"{change_at - t:.1f}"
        cv2.rectangle(frame, (w // 2 - 32, h - 34), (w // 2 + 32, h - 2), BLACK, -1)
        texts.append((left, (w // 2 - 24, h - 32), 24, WHITE))
    if seg.target.move:
        texts.append((ui.tr("follow_dots"), (10, HEADER_H + 8), 24, ORANGE))
    if seg.kind == "intro":
        texts.append((ui.tr("get_ready", sec=seg.end_s - t), (10, HEADER_H + 8), 24, YELLOW))
    texts.append((f"{fmt_time(t)} / {fmt_time(protocol.duration_s)}", (w - 120, HEADER_H + 8),
                  20, WHITE))
    if hands_seen < 2:
        warn = ui.tr("show_both")
        texts.append((warn, ((w - ui.width(warn, 30)) // 2, h // 2 - 15), 30, RED))
    ui.draw(frame, texts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--participant", required=True, help="pseudonym like P03, never a real name")
    parser.add_argument("--condition", choices=CONDITIONS, default="normal")
    parser.add_argument("--flip-only", action="store_true",
                        help="short session: only finger presses on a flipped hand")
    parser.add_argument("--seed", type=int, default=None, help="default: random, saved in meta.yaml")
    parser.add_argument("--no-images", action="store_true", help="do not save hand crops")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    if not re.fullmatch(r"P\d{2}", args.participant):
        raise SystemExit("Participant must look like P01, P02, ... (no real names in the data).")
    cfg = load_config(args.config)
    ui = UIText(cfg.get("ui", {}).get("language", "ru"))

    cal_file = calibration_path(cfg, args.participant)
    if not cal_file.exists():
        raise SystemExit(f"No calibration for {args.participant}. First run:\n"
                         f"  uv run python scripts/calibrate.py --user {args.participant}")

    seed = args.seed if args.seed is not None else random.SystemRandom().randrange(1_000_000)
    protocol = build_flip_protocol(seed) if args.flip_only else build_protocol(seed)
    recordings = resolve_path(cfg["paths"]["recordings_dir"])
    folder = next_session_dir(recordings, args.participant,
                              "flip" if args.flip_only else args.condition)
    meta = {
        "participant": args.participant,
        "session": folder.name,
        "condition": args.condition,
        "started": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "camera": {k: cfg["camera"][k] for k in ("index", "width", "height", "mirror")},
    }
    print(f"Session {args.participant}/{folder.name}, seed {seed}, "
          f"about {protocol.duration_s / 60:.1f} min")

    writer: SessionWriter | None = None
    guide = MoveGuide()
    start = 0.0
    finished = False
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    with HandTracker(cfg) as tracker:
        while (tf := tracker.read()) is not None:
            view = tf.image.copy()  # draw on a copy: crops are cut from the clean frame
            for hand in tf.hands.values():
                draw_hand(view, hand)

            if writer is None:
                cv2.rectangle(view, (0, 0), (view.shape[1], 40), BLACK, -1)
                ui.draw(view, [
                    (ui.tr("start"), (10, 8), 26, YELLOW),
                    (f"{args.participant}  {folder.name}  ~{protocol.duration_s / 60:.0f} min",
                     (10, 50), 20, WHITE),
                    (ui.tr("hands_seen", n=len(tf.hands)), (10, 78), 20,
                     GREEN if len(tf.hands) == 2 else RED),
                ])
            else:
                t = tf.timestamp - start
                if t >= protocol.duration_s:
                    finished = True
                    break
                writer.add(tf, t)
                i = protocol.index_at(t)
                guide.update(tf, active=i is not None and protocol.segments[i].target.move)
                guide.draw(view, t)
                draw_prompt(view, ui, protocol, t, len(tf.hands))

            cv2.imshow(WINDOW, view)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" ") and writer is None:
                writer = SessionWriter(folder, protocol, meta, save_images=not args.no_images)
                start = tf.timestamp
    cv2.destroyAllWindows()

    if writer is None:
        print("Not started, nothing saved.")
        return
    writer.close(aborted=not finished, calibration_file=cal_file)
    status = "complete" if finished else "STOPPED EARLY (kept, marked aborted)"
    print(f"Saved {writer.frames} frames to {folder} - {status}")

    # zip with the participant folder inside: P03/S02_lowlight/...
    archive = shutil.make_archive(str(recordings / f"{args.participant}_{folder.name}"), "zip",
                                  root_dir=recordings, base_dir=f"{args.participant}/{folder.name}")
    size_mb = Path(archive).stat().st_size / 1e6
    print(f"Packed {archive} ({size_mb:.1f} MB) - send this file.")


if __name__ == "__main__":
    main()

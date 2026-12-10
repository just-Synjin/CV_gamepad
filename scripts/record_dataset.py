"""Record one labelled dataset session (about 4 minutes) for one participant.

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
      [--seed N] [--no-images] [--config config.yaml]
Conditions: normal, lowlight, backlight, far, close, other.
Keys: SPACE starts, q or Esc stops early (what was recorded is kept, marked aborted).
"""

import argparse
import random
import re
import shutil
from datetime import datetime
from pathlib import Path

import cv2

from gamepad.calibration import calibration_path
from gamepad.config import DEFAULT_CONFIG, load_config, resolve_path
from gamepad.overlay import BLACK, GRAY, GREEN, RED, WHITE, YELLOW, draw_hand, put_banner, put_text
from gamepad.recording.protocol import Protocol, build_protocol
from gamepad.recording.writer import SessionWriter, next_session_dir
from gamepad.tracking import HandTracker

WINDOW = "Recording (SPACE start, q stop)"
CONDITIONS = ("normal", "lowlight", "backlight", "far", "close", "other")
WARN_BEFORE_S = 1.5  # the "NEXT" line lights up this long before a change


def fmt_time(seconds: float) -> str:
    return f"{int(seconds) // 60}:{int(seconds) % 60:02d}"


def draw_prompt(frame, protocol: Protocol, t: float, hands_seen: int) -> None:
    """Current pose, next pose and the bar that fills until the change."""
    h, w = frame.shape[:2]
    i = protocol.index_at(t)
    if i is None:
        return
    seg = protocol.segments[i]
    run_start, change_at, following = protocol.run_at(t)
    fraction = min(max((t - run_start) / max(change_at - run_start, 1e-6), 0.0), 1.0)

    active = bool(seg.target.bent or seg.target.flipped)
    put_banner(frame, "NOW: " + seg.target.text(), GREEN if active else WHITE, y=34)
    if following is not None:
        soon = change_at - t < WARN_BEFORE_S
        put_text(frame, "NEXT: " + following.target.text(), (10, 70), 0.6,
                 YELLOW if soon else GRAY, 2)
    if seg.kind == "intro":
        put_text(frame, f"get ready {seg.end_s - t:.1f}", (10, 100), 0.7, YELLOW, 2)

    # The countdown bar along the bottom: change pose when it is full.
    cv2.rectangle(frame, (0, h - 28), (w, h), BLACK, -1)
    cv2.rectangle(frame, (0, h - 28), (int(w * fraction), h), YELLOW, -1)
    put_text(frame, f"{fmt_time(t)} / {fmt_time(protocol.duration_s)}", (w - 120, 100), 0.6, WHITE, 2)
    if hands_seen < 2:
        put_text(frame, "SHOW BOTH HANDS", (w // 2 - 120, h // 2), 0.9, RED, 2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--participant", required=True, help="pseudonym like P03, never a real name")
    parser.add_argument("--condition", choices=CONDITIONS, default="normal")
    parser.add_argument("--seed", type=int, default=None, help="default: random, saved in meta.yaml")
    parser.add_argument("--no-images", action="store_true", help="do not save hand crops")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    if not re.fullmatch(r"P\d{2}", args.participant):
        raise SystemExit("Participant must look like P01, P02, ... (no real names in the data).")
    cfg = load_config(args.config)

    cal_file = calibration_path(cfg, args.participant)
    if not cal_file.exists():
        raise SystemExit(f"No calibration for {args.participant}. First run:\n"
                         f"  uv run python scripts/calibrate.py --user {args.participant}")

    seed = args.seed if args.seed is not None else random.SystemRandom().randrange(1_000_000)
    protocol = build_protocol(seed)
    recordings = resolve_path(cfg["paths"]["recordings_dir"])
    folder = next_session_dir(recordings, args.participant, args.condition)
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
    start = 0.0
    finished = False
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    with HandTracker(cfg) as tracker:
        while (tf := tracker.read()) is not None:
            view = tf.image.copy()  # draw on a copy: crops are cut from the clean frame
            for hand in tf.hands.values():
                draw_hand(view, hand)

            if writer is None:
                put_banner(view, "Show both hands, press SPACE to start", YELLOW)
                put_text(view, f"{args.participant}  {folder.name}  ~{protocol.duration_s / 60:.0f} min",
                         (10, 70), 0.6, WHITE, 2)
                put_text(view, f"hands seen: {len(tf.hands)}", (10, 100), 0.6,
                         GREEN if len(tf.hands) == 2 else RED, 2)
            else:
                t = tf.timestamp - start
                if t >= protocol.duration_s:
                    finished = True
                    break
                writer.add(tf, t)
                draw_prompt(view, protocol, t, len(tf.hands))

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

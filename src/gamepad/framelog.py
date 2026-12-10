"""Per-frame log of what the recognizer saw and what the gamepad did.

The latency CSV says *how fast* each frame went through the pipeline; this
log says *what happened* in it: finger bend angles and scores per hand,
palm side, sticks and the buttons held. With it a false press can be traced
back: which finger, how far above the threshold, while the hand was moving
or at rest.

Filled by the control agent (one row per camera frame), saved by run.py
with --log-frames. Rows stay in memory until the end: 10 minutes at 30 FPS
is about 18 000 small rows, a few MB.
"""

import csv
import threading
from pathlib import Path

from gamepad.features import Finger, HandFeatures
from gamepad.messages import Button, GamepadState

SIDES = ("L", "R")


class FrameLog:
    def __init__(self) -> None:
        self._rows: list[dict[str, float | int | str]] = []
        self._lock = threading.Lock()

    def add(self, features: dict[str, HandFeatures], scores: dict[str, dict[Finger, float]],
            state: GamepadState) -> None:
        row: dict[str, float | int | str] = {"capture": state.times.get("capture", state.timestamp)}
        for side in SIDES:
            feat = features.get(side)
            row[f"{side}_visible"] = int(feat is not None)
            for finger in Finger:
                # Empty cell = hand not visible (or not calibrated): not the same as 0.
                row[f"{side}_{finger}_bend"] = "" if feat is None else round(feat.bend[finger], 2)
                score = scores.get(side, {}).get(finger)
                row[f"{side}_{finger}_score"] = "" if score is None else round(score, 3)
            row[f"{side}_facing"] = "" if feat is None else round(feat.palm_facing, 3)
        for name in ("left_stick", "right_stick"):
            x, y = getattr(state, name)
            row[f"{name}_x"], row[f"{name}_y"] = round(x, 3), round(y, 3)
        for button in Button:
            row[button.value] = int(button in state.pressed)
        with self._lock:
            self._rows.append(row)

    def save_csv(self, path: Path) -> int:
        """Write all rows, one per frame. Returns the row count."""
        with self._lock:
            rows = list(self._rows)
        if not rows:
            return 0
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        return len(rows)

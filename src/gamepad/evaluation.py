"""Metrics that are the same for every finger model (rule, MLP, 1D-CNN, ...).

A model is anything with a `name` and `scores(session) -> (M, 5)` array: a
score in [0, 1] per finger for every row of the session ("how bent").

Two families of metrics:

Frame metrics: every trusted ("hold") row and every finger is one yes/no
decision, score >= 0.5 = "bent". Precision, recall, F1 and the confusion
counts per finger, counted apart for hands with the palm to the camera
(the main numbers) and for flipped hands (back to the camera, LT/RT held).
Flipped hands with bent fingers exist only from protocol version 5 on.

Event metrics, what a player feels: the scores of the whole session, in time
order and with the transition frames, go through the same HandController
as in the game (hysteresis, release when the hand is lost, hold when the
hand is edge-on). Every time a button goes down is a *press event*.
- A press is *true* if it overlaps a stretch where that finger was asked to
  be bent, otherwise it is a *false press*. False presses are counted per
  minute, overall and in rest (no finger asked, palm not flipped).
- An asked-for press that no event overlaps is a *missed press*.
- *Press delay*: from the moment the bar asked for the press to the moment
  the button went down (can be negative if the participant was early).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np

from gamepad.calibration import Calibration
from gamepad.control import HandController
from gamepad.dataset import FEATURE_NAMES, FINGERS, SessionData
from gamepad.features import HandFeatures
from gamepad.messages import Button
from gamepad.models.rule import RuleModel
from gamepad.recording.protocol import SIDES

BEND_COLS = [FEATURE_NAMES.index(f"bend_{f.value}") for f in FINGERS]
SCORE_BENT = 0.5


class RulePredictor:
    """The rule baseline with each session's own calibration (copied into the
    session folder when it was recorded). Uses RuleModel itself, so the
    numbers are those of the live program."""

    name = "rule"

    def scores(self, s: SessionData) -> np.ndarray:
        model = RuleModel(Calibration.load(s.folder / "calibration.yaml"))
        out = np.zeros((len(s.X), len(FINGERS)), np.float32)
        for i, (x, side, facing) in enumerate(zip(s.X, s.side, s.facing)):
            feat = HandFeatures(side=str(side), bend={f: float(x[c]) * 100.0
                                                      for f, c in zip(FINGERS, BEND_COLS)},
                                palm_center=(0.0, 0.0), palm_facing=float(facing), scale=1.0)
            scores = model.predict(feat)
            out[i] = [scores.get(f, 0.0) for f in FINGERS]
        return out


# --- frame metrics -----------------------------------------------------------

@dataclass
class Counts:
    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0

    def add(self, pred: np.ndarray, true: np.ndarray) -> None:
        self.tp += int(np.sum(pred & true))
        self.fp += int(np.sum(pred & ~true))
        self.fn += int(np.sum(~pred & true))
        self.tn += int(np.sum(~pred & ~true))

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else float("nan")

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else float("nan")

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r > 0 else float("nan")


def frame_counts(s: SessionData, scores: np.ndarray, flipped: bool = False) -> dict[str, Counts]:
    """Confusion counts per finger on trusted rows of unflipped (or flipped) hands."""
    rows = s.hold & (s.flip == int(flipped))
    pred = scores[rows] >= SCORE_BENT
    true = s.y[rows].astype(bool)
    result = {}
    for j, finger in enumerate(FINGERS):
        c = Counts()
        c.add(pred[:, j], true[:, j])
        result[finger.value] = c
    return result


# --- event metrics -----------------------------------------------------------

@dataclass
class Events:
    presses: int = 0
    false_presses: int = 0
    false_at_rest: int = 0
    asked: int = 0           # asked-for presses (target stretches)
    missed: int = 0
    delays_ms: list[float] = field(default_factory=list)
    minutes: float = 0.0
    rest_minutes: float = 0.0
    false_by_kind: dict[str, int] = field(default_factory=dict)

    def merge(self, other: "Events") -> None:
        for name in ("presses", "false_presses", "false_at_rest", "asked", "missed",
                     "minutes", "rest_minutes"):
            setattr(self, name, getattr(self, name) + getattr(other, name))
        self.delays_ms += other.delays_ms
        for k, v in other.false_by_kind.items():
            self.false_by_kind[k] = self.false_by_kind.get(k, 0) + v

    @property
    def false_per_min(self) -> float:
        return self.false_presses / self.minutes if self.minutes else float("nan")

    @property
    def false_per_min_rest(self) -> float:
        return self.false_at_rest / self.rest_minutes if self.rest_minutes else float("nan")

    @property
    def miss_rate(self) -> float:
        return self.missed / self.asked if self.asked else float("nan")


def _stretches(on: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) of every run of True."""
    padded = np.concatenate([[False], on, [False]]).astype(np.int8)
    edges = np.flatnonzero(np.diff(padded))
    return list(zip(edges[::2], edges[1::2]))


def session_events(s: SessionData, scores: np.ndarray, rules_cfg: dict, palm_cfg: dict) -> Events:
    """Run the game's HandController over the session, frame by frame, and
    compare the button presses with what was asked."""
    ev = Events()
    n = s.n_frames or int(s.frame.max()) + 1
    for side in SIDES:
        rows = np.flatnonzero(s.side == side)
        if len(rows) == 0:
            continue
        # Full frame range of this hand: row index per frame, -1 = hand not seen.
        row_of = np.full(n, -1)
        row_of[s.frame[rows]] = rows
        # Labels and time also for frames without the hand: carry the last known.
        filled = np.maximum.accumulate(np.where(row_of >= 0, np.arange(n), -1))
        filled[filled < 0] = s.frame[rows[0]]
        src = row_of[filled]
        target = s.y[src].astype(bool)              # (n, 5)
        flip_target = s.flip[src].astype(bool)
        kind = s.kind[src]
        phase = s.phase[src]
        t = s.t[src]

        buttons = {f: Button.A for f in FINGERS}  # names do not matter here
        hand = HandController(buttons, Button.RT, rules_cfg, palm_cfg)
        state = np.zeros((n, len(FINGERS)), bool)
        for k in range(n):
            r = row_of[k]
            if r < 0:
                hand.update(None, {})
            else:
                feat = SimpleNamespace(palm_facing=float(s.facing[r]))
                hand.update(feat, {f: float(scores[r, j]) for j, f in enumerate(FINGERS)})
            state[k] = [hand.fingers[f].state for f in FINGERS]

        counted = phase != "intro"
        dt = float(np.median(np.diff(s.t[rows]))) if len(rows) > 1 else 1 / 30
        rest = counted & ~target.any(axis=1) & ~flip_target
        ev.minutes += counted.sum() * dt / 60
        ev.rest_minutes += rest.sum() * dt / 60

        for j in range(len(FINGERS)):
            asked = _stretches(target[:, j] & counted)
            pressed = _stretches(state[:, j] & counted)
            ev.presses += len(pressed)
            ev.asked += len(asked)
            for a, b in pressed:
                if not target[a:b, j].any():
                    ev.false_presses += 1
                    ev.false_at_rest += bool(rest[a])
                    ev.false_by_kind[str(kind[a])] = ev.false_by_kind.get(str(kind[a]), 0) + 1
            for a, b in asked:
                hits = [pa for pa, pb in pressed if pa < b and pb > a]
                if not hits:
                    ev.missed += 1
                else:
                    ev.delays_ms.append((t[hits[0]] - t[a]) * 1000)
    return ev


# --- one model over many sessions ---------------------------------------------

@dataclass
class Result:
    model: str
    frame: dict[str, Counts]
    frame_flipped: dict[str, Counts]  # the same on flipped hands
    events: Events
    per_session: dict[str, tuple[dict[str, Counts], Events]]

    def summary(self) -> dict[str, float]:
        delays = self.events.delays_ms
        return {
            "macro_f1": macro_f1(self.frame),
            "macro_f1_flipped": macro_f1(self.frame_flipped),
            "false_per_min": self.events.false_per_min,
            "false_per_min_rest": self.events.false_per_min_rest,
            "miss_rate": self.events.miss_rate,
            "delay_ms_median": float(np.median(delays)) if delays else float("nan"),
            "delay_ms_p90": float(np.percentile(delays, 90)) if delays else float("nan"),
        }


def macro_f1(counts: dict[str, Counts]) -> float:
    """Mean F1 of the fingers that have one (nan if none has)."""
    f1s = [c.f1 for c in counts.values() if not np.isnan(c.f1)]
    return float(np.mean(f1s)) if f1s else float("nan")


def _add_counts(total: dict[str, Counts], counts: dict[str, Counts]) -> None:
    for k, c in counts.items():
        for name in ("tp", "fp", "fn", "tn"):
            setattr(total[k], name, getattr(total[k], name) + getattr(c, name))


def evaluate(model, sessions: list[SessionData], cfg: dict) -> Result:
    total = {f.value: Counts() for f in FINGERS}
    total_flipped = {f.value: Counts() for f in FINGERS}
    events = Events()
    per_session = {}
    for s in sessions:
        scores = model.scores(s)
        counts = frame_counts(s, scores)
        _add_counts(total, counts)
        _add_counts(total_flipped, frame_counts(s, scores, flipped=True))
        ev = session_events(s, scores, cfg["rules"], cfg["palm"])
        events.merge(ev)
        per_session[s.group] = (counts, ev)
    return Result(model.name, total, total_flipped, events, per_session)

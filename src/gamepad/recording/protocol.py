"""Recording protocol: the timeline of poses a participant is asked to show.

A session is a list of Segments that follow each other without gaps. Each
segment has one constant *target*: which fingers should be bent, which
palms flipped, and whether the hands should move around the stick rings.
The window shows the current and the next segment with a countdown bar, so
the participant changes pose *on the beat* instead of reacting to a
command (reaction to "now!" is 200-400 ms late, which would make the first
frames of every press wrongly labelled; this is called label noise).

Frames close to a boundary between two different targets are still
recorded but marked as "transition": the hand is moving between poses and
the label there is not trustworthy. Training and metrics ignore them; a
sequence model may still see them as context.

The timeline is random (order of fingers, hold times) but fully defined by
the seed, which is saved with the recording, so a session can be rebuilt.
Only pure logic here, no camera: see tests/test_protocol.py.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from itertools import product

from gamepad.features import Finger

# 2: slower (v1 was too fast to read: 1-2 s gaps, NEXT lit only 1.5 s ahead),
#    no 0.3 s taps (with +-0.25 s transitions they had no trusted frame).
# 3: rests and holds longer again (v2 still did not leave time to read the
#    next pose and get ready).
# 4: fists and hand shapes with 3-4 bent fingers, so that later buttons
#    built from them (L3/R3 = fist, maybe Start/Select) have training data.
# 5: fingers bent while that hand is flipped (back of the hand to the camera,
#    as when holding LT/RT and pressing a button). Before, a flipped hand
#    always had straight fingers, and the MLP learned "flipped = nothing
#    bent". Palm-only flips once instead of twice, to keep the length.
PROTOCOL_VERSION = 5
SIDES = ("L", "R")
SIDE_NAMES = {"L": "LEFT", "R": "RIGHT"}

INTRO_S = 5.0          # get ready, not labelled
NEUTRAL_BLOCK_S = 15.0  # long rest: false activations, and fatigue over the session
MOVE_REST_S = 15.0      # rest while moving the hands around the rings
TRANSITION_S = 0.25     # +- around every change of target: label not trusted
# Holds long enough to read the next pose while holding this one.
HOLD_CHOICES_S = (1.5, 2.0, 2.5, 3.0)
# Relaxed hand between two presses: time to read the next pose and get
# ready. The window shows the next pose during the whole gap.
GAP_RANGE_S = (4.0, 5.0)
SINGLE_REPEATS = 2
COMBOS_PER_SESSION = 4
SHAPES_PER_SESSION = 3
MOVING_PRESSES = 5
FLIP_REPEATS = {4: 2, 5: 1}  # palm-only flips: each hand and both, this many times
# Short extra session (mode "flip"): only presses on a flipped hand.
FLIP_ROUNDS = 2        # rounds per hand; every finger once per round
FLIP_REST_S = 8.0      # both hands relaxed, palms to the camera, between the rounds
MODES = ("full", "flip")

Key = tuple[str, Finger]  # ("R", Finger.INDEX)


@dataclass(frozen=True)
class Target:
    """What the hands should do during one segment."""

    bent: frozenset[Key] = frozenset()      # fingers bent; all others straight
    flipped: frozenset[str] = frozenset()   # sides with the back of the hand to the camera
    move: bool = False                      # hands travel around the stick rings
    shape: str = ""                         # key of SHAPES: shown by name instead of fingers

    def text(self, ui=None) -> str:
        """Short instruction for the window, in the language of `ui`
        (a ui_text.UIText; None = English).

        Fingers are grouped per hand: "LEFT THUMB+INDEX + RIGHT PINKY",
        in Russian "ЛЕВАЯ: большой+указательный + ПРАВАЯ: мизинец";
        all five bent is a fist."""
        ui = ui or _english()
        parts = []
        for side in SIDES:
            name = SIDE_NAMES[side]
            fingers = [f for f in Finger if (side, f) in self.bent]  # thumb..pinky order
            if self.shape and fingers:
                what = ui.tr(f"shape_{self.shape}")
            elif len(fingers) == len(Finger):
                what = ui.tr("fist")
            elif fingers:
                what = "+".join(ui.tr(f.value) for f in fingers)
            else:
                continue
            parts.append(ui.tr("hand_fingers", side=ui.tr(name), fingers=what))
        if len(self.flipped) == len(SIDES):
            parts.append(ui.tr("flip_both"))
        else:
            parts += [ui.tr("flip", side=SIDE_NAMES[s]) for s in sorted(self.flipped)]
        # Movement is not in the text: the window shows it on its own line,
        # so the pose text stays short enough to read at a glance.
        return " + ".join(parts) if parts else ui.tr("relax")


def _english():
    from gamepad.ui_text import UIText  # imported late: the protocol itself needs no drawing code
    return UIText("en")


NEUTRAL = Target()

# Natural hand shapes with 3-4 fingers bent (the fingers named are the ones
# that stay straight). The data otherwise has at most two bent fingers, and
# a learned model can fail on shapes it has never seen.
# Order matters: the seed picks shapes by position in this list.
SHAPES = {
    "point": (Finger.INDEX,),                 # only the index finger straight
    "thumb_up": (Finger.THUMB,),
    "v_sign": (Finger.INDEX, Finger.MIDDLE),
    "horns": (Finger.INDEX, Finger.PINKY),
}


@dataclass(frozen=True)
class Segment:
    start_s: float
    end_s: float
    target: Target
    kind: str  # intro, neutral, single, combo, flip, flip_single, fist, shape, move_rest, move_single

    @property
    def labelled(self) -> bool:
        return self.kind != "intro"


@dataclass(frozen=True)
class Protocol:
    seed: int
    segments: list[Segment] = field(default_factory=list)
    version: int = PROTOCOL_VERSION
    mode: str = "full"  # one of MODES

    @property
    def duration_s(self) -> float:
        return self.segments[-1].end_s if self.segments else 0.0

    def index_at(self, t: float) -> int | None:
        """Index of the segment that contains time t (seconds from start), None after the end."""
        for i, seg in enumerate(self.segments):
            if seg.start_s <= t < seg.end_s:
                return i
        return None

    def run_at(self, t: float) -> tuple[float, float, Segment | None]:
        """The stretch of time around t where the pose stays the same:
        (start, end, next segment with a different pose or None).

        Neighbouring segments may ask for the same pose (rest, then rest);
        for the hand that is one long rest, so the countdown bar in the
        window runs to the next *real* change of pose."""
        i = self.index_at(t)
        if i is None:
            return self.duration_s, self.duration_s, None
        target = self.segments[i].target
        first = last = i
        while first > 0 and self.segments[first - 1].target == target:
            first -= 1
        while last + 1 < len(self.segments) and self.segments[last + 1].target == target:
            last += 1
        following = self.segments[last + 1] if last + 1 < len(self.segments) else None
        return self.segments[first].start_s, self.segments[last].end_s, following

    def phase_at(self, t: float) -> str:
        """"intro", "hold" (label trusted), "transition" (near a change) or "done"."""
        i = self.index_at(t)
        if i is None:
            return "done"
        seg = self.segments[i]
        if not seg.labelled:
            return "intro"
        # Only boundaries where the target really changes count: two
        # neutral segments in a row are one long rest for the hand.
        prev_differs = i > 0 and self.segments[i - 1].target != seg.target
        next_differs = i + 1 < len(self.segments) and self.segments[i + 1].target != seg.target
        if (prev_differs and t - seg.start_s < TRANSITION_S) or \
           (next_differs and seg.end_s - t < TRANSITION_S):
            return "transition"
        return "hold"


class _Builder:
    def __init__(self, rng: random.Random) -> None:
        self.rng = rng
        self.t = 0.0
        self.segments: list[Segment] = []

    def add(self, target: Target, duration: float, kind: str) -> None:
        self.segments.append(Segment(round(self.t, 3), round(self.t + duration, 3), target, kind))
        self.t += duration

    def press(self, target: Target, kind: str, rest: Target = NEUTRAL) -> None:
        """Relaxed gap, then the pose for a random hold time."""
        self.add(rest, self.rng.uniform(*GAP_RANGE_S), kind)
        self.add(target, self.rng.choice(HOLD_CHOICES_S), kind)


def all_keys() -> list[Key]:
    return [(side, finger) for side in SIDES for finger in Finger]


def hand(side: str, straight: tuple[Finger, ...] = ()) -> frozenset[Key]:
    """Bent fingers of one hand: all except `straight` (nothing straight = fist)."""
    return frozenset((side, f) for f in Finger if f not in straight)


def _flip_round(b: _Builder, side: str) -> None:
    """Every finger of one flipped hand once, in random order. Between the
    presses the hand stays flipped and relaxed, so the participant does not
    have to turn it and bend a finger in the same short moment."""
    flipped = Target(flipped=frozenset({side}))
    fingers = list(Finger)
    b.rng.shuffle(fingers)
    for finger in fingers:
        b.press(Target(bent=frozenset({(side, finger)}), flipped=flipped.flipped),
                "flip_single", rest=flipped)


def build_flip_protocol(seed: int) -> Protocol:
    """Short session (about 3 minutes) with presses on a flipped hand only.

    The full session has just one such press per finger. Here the hands take
    turns, with a rest after every round, so that neither gets tired."""
    b = _Builder(random.Random(seed))
    b.add(NEUTRAL, INTRO_S, "intro")
    b.add(NEUTRAL, FLIP_REST_S, "neutral")
    sides = list(SIDES)
    b.rng.shuffle(sides)
    for side in sides * FLIP_ROUNDS:
        _flip_round(b, side)
        b.add(NEUTRAL, FLIP_REST_S, "neutral")
    return Protocol(seed=seed, segments=b.segments, mode="flip")


def build_protocol(seed: int, version: int = PROTOCOL_VERSION) -> Protocol:
    """One session, about 6.5 minutes. Same seed and version -> same timeline.

    `version` rebuilds the timeline of an older recording (4 or 5), so the
    check of old sessions against their seed keeps working."""
    if version not in FLIP_REPEATS:
        raise ValueError(f"cannot rebuild protocol version {version}")
    rng = random.Random(seed)
    b = _Builder(rng)
    b.add(NEUTRAL, INTRO_S, "intro")
    b.add(NEUTRAL, NEUTRAL_BLOCK_S, "neutral")

    # Every finger on its own, in random order.
    singles = all_keys() * SINGLE_REPEATS
    rng.shuffle(singles)
    for key in singles:
        b.press(Target(bent=frozenset({key})), "single")

    # Two buttons at once. Pairs across the hands, plus thumb + finger on one
    # hand (bending two long fingers of one hand alone is hard to do).
    cross = [frozenset({("L", a), ("R", c)}) for a, c in product(Finger, Finger)]
    same = [frozenset({(s, Finger.THUMB), (s, f)}) for s in SIDES for f in Finger if f != Finger.THUMB]
    for bent in rng.sample(cross + same, COMBOS_PER_SESSION):
        b.press(Target(bent=bent), "combo")

    # Palm flips: each hand alone and both together.
    flips = [frozenset({"L"}), frozenset({"R"}), frozenset(SIDES)] * FLIP_REPEATS[version]
    rng.shuffle(flips)
    for flipped in flips:
        b.press(Target(flipped=flipped), "flip")

    if version >= 5:
        # Every finger of a flipped hand (LT/RT held + a button), one hand at a time.
        sides = list(SIDES)
        rng.shuffle(sides)
        for side in sides:
            _flip_round(b, side)

    # Fists (left, right, both) and a few hand shapes with 3-4 bent fingers.
    fists = [hand("L"), hand("R"), hand("L") | hand("R")]
    shapes = rng.sample([Target(bent=hand(side, straight), shape=name)
                         for side in SIDES for name, straight in SHAPES.items()],
                        SHAPES_PER_SESSION)
    multi = [(Target(bent=bent), "fist") for bent in fists] + [(t, "shape") for t in shapes]
    rng.shuffle(multi)
    for target, kind in multi:
        b.press(target, kind)

    b.add(NEUTRAL, NEUTRAL_BLOCK_S, "neutral")

    # Hard cases: the hands move as when steering, with and without presses.
    moving = Target(move=True)
    b.add(moving, MOVE_REST_S, "move_rest")
    for key in rng.sample(all_keys(), MOVING_PRESSES):
        b.press(Target(bent=frozenset({key}), move=True), "move_single", rest=moving)

    # Last rest: compare with the first one to see fatigue.
    b.add(NEUTRAL, NEUTRAL_BLOCK_S, "neutral")
    return Protocol(seed=seed, segments=b.segments, version=version)

"""Messages passed between pipeline stages.

Every message is a small immutable dataclass. `times` records when each
stage finished with it ({"capture": t0, "tracked": t1, ...}, time.perf_counter()
seconds), so the delay of every stage can be measured (see latency.py).
Convention: never change a message or its `times` after sending; the next
stage builds a new dict: {**msg.times, "my_stage": now}.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # only for type hints: tracking.py loads MediaPipe, heavy and not needed here
    from gamepad.features import Finger, HandFeatures
    from gamepad.tracking import TrackedFrame


class Button(StrEnum):
    """Digital inputs of the virtual Xbox gamepad.

    Triggers are digital in the first version (fully pressed or released).
    """

    A = "A"
    B = "B"
    X = "X"
    Y = "Y"
    LB = "LB"
    RB = "RB"
    LT = "LT"
    RT = "RT"
    DPAD_UP = "DPAD_UP"
    DPAD_DOWN = "DPAD_DOWN"
    DPAD_LEFT = "DPAD_LEFT"
    DPAD_RIGHT = "DPAD_RIGHT"
    L3 = "L3"          # left stick click
    R3 = "R3"          # right stick click
    START = "START"    # "Menu" on newer pads
    SELECT = "SELECT"  # "Back" / "View"


Stick = tuple[float, float]


@dataclass(frozen=True)
class GamepadState:
    """Full gamepad state at one moment: what is held *now*, not what changed.

    Sticks are (x, y) in [-1, 1]; x > 0 is right, y > 0 is up (Xbox convention).
    """

    left_stick: Stick = (0.0, 0.0)
    right_stick: Stick = (0.0, 0.0)
    pressed: frozenset[Button] = frozenset()
    # compare=False: two states with the same inputs are equal even if they
    # were created at different times.
    timestamp: float = field(default_factory=time.perf_counter, compare=False)
    times: dict[str, float] = field(default_factory=dict, compare=False)

    def __post_init__(self) -> None:
        for name in ("left_stick", "right_stick"):
            x, y = getattr(self, name)
            if not (-1.0 <= x <= 1.0 and -1.0 <= y <= 1.0):
                raise ValueError(f"{name} out of range [-1, 1]: {(x, y)}")


@dataclass(frozen=True)
class TrackedMsg:
    """Perception -> recognition: one camera frame with the hands found in it."""

    frame: TrackedFrame
    times: dict[str, float]


@dataclass(frozen=True)
class RecognizedMsg:
    """Recognition -> control: features and finger scores per hand.

    The frame travels along only for the debug window."""

    frame: TrackedFrame
    features: dict[str, HandFeatures]          # by side "L"/"R"; missing = hand not visible
    scores: dict[str, dict[Finger, float]]     # 0 relaxed .. 1 bent; {} = hand not calibrated
    times: dict[str, float]

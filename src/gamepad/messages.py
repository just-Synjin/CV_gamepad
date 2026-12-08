"""Messages passed between pipeline stages.

Every message is a small immutable dataclass with a timestamp, so the delay
of each stage can be measured later.
"""

import time
from dataclasses import dataclass, field
from enum import StrEnum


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

    def __post_init__(self) -> None:
        for name in ("left_stick", "right_stick"):
            x, y = getattr(self, name)
            if not (-1.0 <= x <= 1.0 and -1.0 <= y <= 1.0):
                raise ValueError(f"{name} out of range [-1, 1]: {(x, y)}")

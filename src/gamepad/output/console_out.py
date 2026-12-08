"""Debug output: prints the gamepad state to the terminal."""

from gamepad.messages import Button, GamepadState
from gamepad.output.base import GamepadOutput


def format_state(state: GamepadState) -> str:
    lx, ly = state.left_stick
    rx, ry = state.right_stick
    # Iterate over the enum to get a stable order (A B X Y LB ...).
    buttons = " ".join(b for b in Button if b in state.pressed) or "-"
    return f"[{state.timestamp:9.3f}] L({lx:+.2f},{ly:+.2f}) R({rx:+.2f},{ry:+.2f}) | {buttons}"


class ConsoleOutput(GamepadOutput):
    """Prints a line only when the state changes, otherwise 60 lines per
    second would flood the terminal."""

    def __init__(self) -> None:
        self._last: GamepadState | None = None

    def send(self, state: GamepadState) -> None:
        if state == self._last:
            return
        self._last = state
        print(format_state(state), flush=True)

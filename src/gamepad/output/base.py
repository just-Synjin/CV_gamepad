"""Common interface for every gamepad output (console, Windows, Linux)."""

from abc import ABC, abstractmethod

from gamepad.messages import GamepadState


class GamepadOutput(ABC):
    """Receives full gamepad states and makes them visible to the outside world.

    Use as a context manager so the output is always closed (a virtual device
    is removed) even if the program crashes:

        with ConsoleOutput() as out:
            out.send(state)
    """

    @abstractmethod
    def send(self, state: GamepadState) -> None:
        """Apply the whole state. Called at a fixed rate (60 Hz)."""

    def close(self) -> None:
        """Release resources. Default: nothing to release."""

    def __enter__(self) -> "GamepadOutput":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

"""Control agent: scores and palm positions -> one gamepad state.

Wraps GamepadController (hysteresis per finger, palm flip, stick rings).
The controller is used only from this thread; other threads get frozen
copies: the GamepadState for the output and a ControlSnapshot for the
window. Commands from the window (place the rings again) come through a
queue and are applied here, between two frames, never in the middle of one.
"""

import dataclasses
import queue
import threading
import time
from dataclasses import dataclass

from gamepad.agents.base import POLL_S, Agent
from gamepad.control import GamepadController, HandView, RingView
from gamepad.features import Finger, HandFeatures
from gamepad.framelog import FrameLog
from gamepad.latest import LatestSlot
from gamepad.messages import GamepadState, RecognizedMsg
from gamepad.tracking import TrackedFrame

RESET_RINGS = "reset_rings"


@dataclass(frozen=True)
class ControlSnapshot:
    """Everything the debug window draws for one frame."""

    frame: TrackedFrame
    features: dict[str, HandFeatures]
    scores: dict[str, dict[Finger, float]]
    state: GamepadState
    hands: dict[str, HandView]
    rings: dict[str, RingView]


class ControlAgent(Agent):
    def __init__(self, controller: GamepadController, inp: LatestSlot[RecognizedMsg],
                 state_out: LatestSlot[GamepadState], view_out: LatestSlot[ControlSnapshot],
                 commands: queue.Queue, stop: threading.Event,
                 frame_log: FrameLog | None = None) -> None:
        super().__init__("control", stop)
        self.controller = controller
        self.inp, self.state_out, self.view_out = inp, state_out, view_out
        self.commands = commands
        self.frame_log = frame_log

    def loop(self) -> None:
        while self.running:
            self._apply_commands()
            msg = self.inp.get(timeout=POLL_S)
            if msg is None:
                continue
            state = self.controller.update(msg.features, msg.scores, msg.frame.timestamp)
            # A frozen dataclass cannot be changed, replace() makes a copy with new times.
            state = dataclasses.replace(state, times={**msg.times, "controlled": time.perf_counter()})
            self.state_out.put(state)
            if self.frame_log is not None:
                self.frame_log.add(msg.features, msg.scores, state)
            self.view_out.put(ControlSnapshot(
                frame=msg.frame, features=msg.features, scores=msg.scores, state=state,
                hands={side: h.view() for side, h in self.controller.hands.items()},
                rings={side: s.view() for side, s in self.controller.sticks.items()},
            ))

    def _apply_commands(self) -> None:
        while True:
            try:
                command = self.commands.get_nowait()
            except queue.Empty:
                return
            if command == RESET_RINGS:
                self.controller.reset_rings()

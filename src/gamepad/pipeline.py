"""Wires the four agents together with LatestSlots and runs them.

    PerceptionAgent --tracked--> RecognitionAgent --recognized--> ControlAgent
                                                                  |  |
                          OutputAgent (60 Hz) <------state--------+  |
                          debug window (main thread) <---view--------+
                          debug window --commands (queue)--> ControlAgent

Use as a context manager: the agents start on enter and are always stopped
on exit, also after an error, so the camera is released and the virtual
pad removed.

    with Pipeline(cfg, model, "vgamepad") as pipe:
        snap = pipe.view.get(timeout=0.1)
"""

import queue
import threading

from gamepad.agents.control import ControlAgent, ControlSnapshot
from gamepad.agents.output import NullOutput, OutputAgent
from gamepad.agents.perception import PerceptionAgent
from gamepad.agents.recognition import RecognitionAgent
from gamepad.control import GamepadController
from gamepad.framelog import FrameLog
from gamepad.latency import LatencyStats, RateMeter
from gamepad.latest import LatestSlot
from gamepad.messages import GamepadState, RecognizedMsg, TrackedMsg
from gamepad.output import create_output


class Pipeline:
    def __init__(self, cfg: dict, model, output_name: str = "none",
                 keep_latency_samples: bool = False, log_frames: bool = False) -> None:
        pcfg = cfg["pipeline"]
        self.stop = threading.Event()

        # The "buses" between the stages.
        self.tracked: LatestSlot[TrackedMsg] = LatestSlot("tracked")
        self.recognized: LatestSlot[RecognizedMsg] = LatestSlot("recognized")
        self.state: LatestSlot[GamepadState] = LatestSlot("state")
        self.view: LatestSlot[ControlSnapshot] = LatestSlot("view")
        # Commands are a real queue: each one must arrive, none may be dropped.
        self.commands: queue.Queue[str] = queue.Queue()

        # Measurements, written by the agents, read by the window.
        window_s = pcfg["stats_window_s"]
        self.latency = LatencyStats(window_s, keep_all=keep_latency_samples)
        self.camera_fps = RateMeter(window_s)
        self.output_rate = RateMeter(window_s)
        # What happened in every frame (scores, buttons), only when asked: see framelog.py.
        self.frame_log = FrameLog() if log_frames else None

        def make_output():
            return NullOutput() if output_name == "none" else create_output(output_name)

        self.agents = [
            PerceptionAgent(cfg, self.tracked, self.stop, self.camera_fps),
            RecognitionAgent(model, cfg["camera"]["mirror"], self.tracked, self.recognized,
                             self.stop),
            ControlAgent(GamepadController(cfg), self.recognized, self.state, self.view,
                         self.commands, self.stop, self.frame_log),
            OutputAgent(make_output, self.state, self.stop, pcfg["output_hz"],
                        pcfg["stale_after_s"], self.latency, self.output_rate),
        ]

    @property
    def slots(self) -> list[LatestSlot]:
        """Slots whose drop counter means something. `state` is left out: the
        output only peeks at it on its own clock, so in its eyes every state
        is "dropped", and repeating or skipping states there is intended."""
        return [self.tracked, self.recognized, self.view]

    @property
    def error(self) -> BaseException | None:
        """The first agent error, if any agent crashed."""
        return next((a.error for a in self.agents if a.error is not None), None)

    def start(self) -> None:
        for agent in self.agents:
            agent.start()

    def close(self, timeout_s: float = 3.0) -> None:
        self.stop.set()
        for agent in self.agents:
            # join() waits until the thread has finished, so the camera is
            # closed and the virtual pad removed before the program exits.
            agent.join(timeout_s)
            if agent.is_alive():
                print(f"WARNING: agent {agent.name} did not stop within {timeout_s} s")

    def __enter__(self) -> "Pipeline":
        self.start()
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

"""Perception agent: camera + MediaPipe -> landmarks of both hands."""

import threading
import time

from gamepad.agents.base import Agent
from gamepad.latency import RateMeter
from gamepad.latest import LatestSlot
from gamepad.messages import TrackedMsg
from gamepad.tracking import HandTracker


class PerceptionAgent(Agent):
    def __init__(self, cfg: dict, out: LatestSlot[TrackedMsg], stop: threading.Event,
                 fps: RateMeter) -> None:
        super().__init__("perception", stop)
        self.cfg, self.out, self.fps = cfg, out, fps

    def loop(self) -> None:
        # The camera is opened in this thread, the one that reads it: some
        # camera backends (MSMF on Windows) do not like being used from
        # another thread than the one that opened them.
        with HandTracker(self.cfg) as tracker:
            while self.running:
                # read() waits for the next camera frame (~34 ms at 29 FPS),
                # then runs MediaPipe on it.
                frame = tracker.read()
                if frame is None:
                    raise RuntimeError("Camera stopped delivering frames")
                self.fps.tick()
                self.out.put(TrackedMsg(frame, {"capture": frame.timestamp,
                                                "tracked": time.perf_counter()}))

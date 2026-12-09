"""Output agent: sends the newest gamepad state at a fixed rate (60 Hz).

The camera gives ~29 frames per second and its timing jitters; games poll
the pad on their own clock. This loop does not wait for new frames: every
tick it sends whatever state is newest (the same one again if no new frame
came). So the pad is refreshed evenly and a slow frame never blocks it.
"""

import threading
import time

from gamepad.agents.base import Agent
from gamepad.latency import LatencyStats, RateMeter
from gamepad.latest import LatestSlot
from gamepad.messages import GamepadState
from gamepad.output.base import GamepadOutput

NEUTRAL = GamepadState()  # sticks centred, nothing pressed


class NullOutput(GamepadOutput):
    """Sends nothing: run the whole pipeline and measure it without a pad."""

    def send(self, state: GamepadState) -> None:
        pass


class OutputAgent(Agent):
    def __init__(self, make_output, inp: LatestSlot[GamepadState], stop: threading.Event,
                 hz: float, stale_after_s: float, latency: LatencyStats, rate: RateMeter) -> None:
        """make_output: function that creates the GamepadOutput. It is called
        inside this thread so the virtual device lives and dies with it."""
        super().__init__("output", stop)
        self.make_output = make_output
        self.inp = inp
        self.period = 1.0 / hz
        self.stale_after_s = stale_after_s
        self.latency, self.rate = latency, rate

    def loop(self) -> None:
        with self.make_output() as out:
            last_sent = None
            next_tick = time.perf_counter()
            while self.running:
                state = self.inp.peek()
                now = time.perf_counter()
                if state is None or now - state.timestamp > self.stale_after_s:
                    # No fresh frames (camera stalled, startup): release
                    # everything rather than hold a button nobody controls.
                    out.send(NEUTRAL)
                else:
                    out.send(state)
                    if state is not last_sent:  # first time this state goes out
                        self.latency.add({**state.times, "sent": time.perf_counter()})
                        last_sent = state
                self.rate.tick()
                next_tick = self._sleep_until(next_tick + self.period)
            out.send(NEUTRAL)  # leave the pad released when stopping

    def _sleep_until(self, deadline: float) -> float:
        """Sleep until `deadline` and return it as the base of the next tick.

        The next tick is counted from the planned time, not from "now":
        sleep() always oversleeps a little, and counting from "now" would add
        that error every tick, so the loop would run below 60 Hz.
        If we are already late by more than a whole period (the PC was busy),
        do not try to catch up with a burst of sends, start again from now.
        """
        delay = deadline - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
            return deadline
        return time.perf_counter() if -delay > self.period else deadline

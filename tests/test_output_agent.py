"""Output agent without a camera or a real pad: rate, staleness, latency."""

import threading
import time

from gamepad.agents.output import NEUTRAL, OutputAgent
from gamepad.latency import LatencyStats, RateMeter
from gamepad.latest import LatestSlot
from gamepad.messages import Button, GamepadState
from gamepad.output.base import GamepadOutput


class RecordingOutput(GamepadOutput):
    def __init__(self) -> None:
        self.sent: list[tuple[float, GamepadState]] = []

    def send(self, state: GamepadState) -> None:
        self.sent.append((time.perf_counter(), state))


def run_agent(slot, seconds, stale_after_s=0.5):
    out = RecordingOutput()
    stop = threading.Event()
    latency = LatencyStats(window_s=10.0)
    agent = OutputAgent(lambda: out, slot, stop, hz=60, stale_after_s=stale_after_s,
                        latency=latency, rate=RateMeter(10.0))
    agent.start()
    time.sleep(seconds)
    stop.set()
    agent.join(1.0)
    assert agent.error is None
    return out, latency


def test_sends_at_about_60_hz_and_repeats_the_last_state():
    slot = LatestSlot("state")
    state = GamepadState(pressed=frozenset({Button.A}), times={"capture": time.perf_counter()})
    slot.put(state)
    out, _ = run_agent(slot, seconds=1.0, stale_after_s=5.0)
    pressed = [s for _, s in out.sent if s == state]
    assert 55 <= len(pressed) <= 62           # one state, sent again every tick
    assert out.sent[-1][1] == NEUTRAL         # released when stopping


def test_stale_state_is_replaced_by_neutral():
    slot = LatestSlot("state")
    old = GamepadState(pressed=frozenset({Button.A}), timestamp=time.perf_counter() - 10)
    slot.put(old)
    out, _ = run_agent(slot, seconds=0.2)
    assert all(s == NEUTRAL for _, s in out.sent)

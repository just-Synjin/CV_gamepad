"""Measuring the pipeline: delay per stage and how often things happen.

Every message carries `times`: when each stage finished with it, from
time.perf_counter() (a clock that only goes forward and has sub-millisecond
resolution; time.time() can jump when the system clock is adjusted).
The difference between two stamps is the delay of the stage in between.

All classes here are written from one thread and read from another (the
window), so each one guards its data with a Lock.
"""

import csv
import statistics
import threading
import time
from collections import deque
from pathlib import Path

# Stages in pipeline order: (name, from stamp, to stamp).
STAGES = (
    ("perception", "capture", "tracked"),       # MediaPipe on the frame
    ("recognition", "tracked", "recognized"),   # features + model, incl. waiting in the slot
    ("control", "recognized", "controlled"),    # hysteresis, sticks
    ("output", "controlled", "sent"),           # waiting for the next 60 Hz tick
    ("total", "capture", "sent"),               # frame read -> state in the virtual pad
)


def stage_delays_ms(times: dict[str, float]) -> dict[str, float]:
    """Stamps of one message -> delay of every stage in milliseconds."""
    return {name: (times[end] - times[start]) * 1000.0
            for name, start, end in STAGES if start in times and end in times}


class LatencyStats:
    """Stage delays over the last `window_s` seconds: median and 95th percentile.

    Median = the typical delay. p95 = "95 % of frames were faster than this":
    it shows the occasional slow frames that the median hides and that a
    player feels as stutter.
    Optionally keeps every sample for a CSV file (see save_csv).
    """

    def __init__(self, window_s: float = 2.0, keep_all: bool = False) -> None:
        self.window_s = window_s
        self._samples: deque[tuple[float, dict[str, float]]] = deque()
        self._all: list[dict[str, float]] | None = [] if keep_all else None
        self._lock = threading.Lock()

    def add(self, times: dict[str, float]) -> None:
        delays = stage_delays_ms(times)
        now = time.perf_counter()
        with self._lock:
            self._samples.append((now, delays))
            while self._samples and now - self._samples[0][0] > self.window_s:
                self._samples.popleft()
            if self._all is not None:
                self._all.append({**times, **{f"{k}_ms": v for k, v in delays.items()}})

    def summary(self) -> dict[str, tuple[float, float]]:
        """{stage: (median ms, p95 ms)} over the window."""
        with self._lock:
            samples = [d for _, d in self._samples]
        result = {}
        for name, _, _ in STAGES:
            values = [d[name] for d in samples if name in d]
            if len(values) >= 2:
                p95 = statistics.quantiles(values, n=20)[-1]  # 19 cut points, last = 95 %
                result[name] = (statistics.median(values), p95)
        return result

    def save_csv(self, path: Path) -> int:
        """Write every kept sample, one row per frame. Returns the row count."""
        with self._lock:
            rows = list(self._all or [])
        if not rows:
            return 0
        path.parent.mkdir(parents=True, exist_ok=True)
        fields = list(dict.fromkeys(k for row in rows for k in row))  # union, in order
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        return len(rows)


class RateMeter:
    """Events per second over the last `window_s` seconds (camera FPS, output Hz)."""

    def __init__(self, window_s: float = 2.0) -> None:
        self.window_s = window_s
        self._events: deque[float] = deque()
        self._lock = threading.Lock()

    def tick(self) -> None:
        with self._lock:
            self._events.append(time.perf_counter())
            self._forget_old()

    def rate(self) -> float:
        with self._lock:
            self._forget_old()  # if events stopped, the rate must fall to 0
            if len(self._events) < 2:
                return 0.0
            span = self._events[-1] - self._events[0]
            return (len(self._events) - 1) / span if span > 0 else 0.0

    def _forget_old(self) -> None:
        """Drop events older than the window. Call with the lock held."""
        now = time.perf_counter()
        while self._events and now - self._events[0] > self.window_s:
            self._events.popleft()

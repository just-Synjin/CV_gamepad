"""One Euro filter: smoothing that adapts to speed.

A plain moving average has one fixed trade-off: strong smoothing removes
jitter but makes fast movements lag, weak smoothing keeps them fast but
jittery. The One Euro filter changes the strength on the fly: when the hand
barely moves it smooths a lot (jitter disappears), when it moves fast it
smooths little (no lag). Casiez, Roussel, Vogel, CHI 2012.

Parameters:
    min_cutoff  smoothing at rest, in Hz. Lower = steadier but more lag.
    beta        how fast smoothing fades with speed. Higher = less lag when moving.
    d_cutoff    smoothing of the speed estimate itself; 1 Hz is usually fine.
"""

import math

import numpy as np


def _alpha(cutoff: float, dt: float) -> float:
    """Weight of the new sample in an exponential smoother with this cutoff."""
    tau = 1.0 / (2.0 * math.pi * cutoff)
    return 1.0 / (1.0 + tau / dt)


class OneEuroFilter:
    """Filters a vector (e.g. an (x, y) position). Timestamps in seconds."""

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.0, d_cutoff: float = 1.0) -> None:
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.reset()

    def reset(self) -> None:
        self._x: np.ndarray | None = None   # last filtered value
        self._dx = None                      # last filtered speed
        self._t: float | None = None

    def __call__(self, x, t: float) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if self._x is None:  # first sample: nothing to smooth with yet
            self._x, self._dx, self._t = x, np.zeros_like(x), t
            return x
        dt = t - self._t
        if dt <= 0:  # same or older timestamp: keep the last value
            return self._x
        # 1. Speed, smoothed with a fixed cutoff.
        dx = (x - self._x) / dt
        a_d = _alpha(self.d_cutoff, dt)
        self._dx = a_d * dx + (1 - a_d) * self._dx
        # 2. The faster the movement, the higher the cutoff = the less smoothing.
        cutoff = self.min_cutoff + self.beta * float(np.linalg.norm(self._dx))
        a = _alpha(cutoff, dt)
        self._x = a * x + (1 - a) * self._x
        self._t = t
        return self._x

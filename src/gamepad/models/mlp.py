"""MLP finger model: looks at one frame of one hand.

Input: the 69 features of dataset.py. Output: one probability per finger
(thumb..pinky) that it is bent; five independent sigmoids, not a softmax,
because several fingers can be bent at the same time (multi-label).
Trained in scripts/train.py, run in numpy (numpy_net.py).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from gamepad.dataset import SessionData
from gamepad.models.numpy_net import NumpyNet


class MLPModel:
    name = "mlp"

    def __init__(self, path: Path) -> None:
        self.net = NumpyNet(path)
        self.info = self.net.info

    def predict_batch(self, X: np.ndarray) -> np.ndarray:
        """(N, F) feature rows -> (N, 5) scores."""
        return self.net.forward(X)

    def scores(self, s: SessionData) -> np.ndarray:
        return self.predict_batch(s.X)

"""1D-CNN finger model: looks at the last frames of one hand, not just one.

Input: a causal window of the last `window` frames (about half a second),
each with the features of one dataset.py feature set, oldest first. Convolutions slide
along the time axis, so the network can see *how* the hand got where it is:
a finger that bends quickly is a press, a finger that creeps over minutes
or flickers while the palm turns is not. This is the temporal model of the
research question, compared with the rule and the one-frame MLP.

Causal: only past and present frames, so it adds no waiting; the live
program keeps the last frames of each hand in a small buffer.
Output: five finger probabilities for the newest frame. Trained in
scripts/train.py, run in numpy (numpy_net.py).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from gamepad.dataset import SessionData, padded_windows
from gamepad.models.numpy_net import NumpyNet


class CNN1DModel:
    name = "cnn1d"

    def __init__(self, path: Path) -> None:
        self.net = NumpyNet(path)
        self.info = self.net.info
        self.features = self.net.features
        self.window = int(self.info["window"])

    def predict_batch(self, windows: np.ndarray) -> np.ndarray:
        """(N, window, F) -> (N, 5) scores for the last frame of each window."""
        return self.net.forward(windows)

    def scores(self, s: SessionData) -> np.ndarray:
        return self.predict_batch(padded_windows(s, self.window))

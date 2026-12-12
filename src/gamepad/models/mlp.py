"""MLP finger model: looks at one frame of one hand.

Input: one feature set of dataset.py (68 or 69 numbers). Output: one probability per finger
(thumb..pinky) that it is bent; five independent sigmoids, not a softmax,
because several fingers can be bent at the same time (multi-label).
Trained in scripts/train.py, run in numpy (numpy_net.py).

Unlike the rule model it needs no finger calibration: it learned what a bent
finger looks like from the recorded people. The left hand is mirrored into a
right one (dataset.shape_features), so one network serves both hands.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from gamepad.dataset import FINGERS, SessionData, model_vector
from gamepad.features import Finger, HandFeatures
from gamepad.models.numpy_net import NumpyNet


class MLPModel:
    name = "mlp"

    def __init__(self, path: Path) -> None:
        self.net = NumpyNet(path)
        self.info = self.net.info
        self.features = self.net.features  # feature set it was trained on

    def predict_batch(self, X: np.ndarray) -> np.ndarray:
        """(N, F) feature rows -> (N, 5) scores."""
        return self.net.forward(X)

    def scores(self, s: SessionData) -> np.ndarray:
        return self.predict_batch(s.X)

    def predict(self, feat: HandFeatures, world: np.ndarray) -> dict[Finger, float]:
        """Live: one hand in one frame -> score per finger, like RuleModel.predict."""
        row = self.predict_batch(model_vector(feat, world, self.features)[None, :])[0]
        return {f: float(v) for f, v in zip(FINGERS, row)}

"""MLP finger model: forward pass in plain numpy.

Trained with Keras in scripts/train_mlp.py, which saves the weights to an
.npz file. Here the trained network is only *used*, and that needs no
TensorFlow: a dense layer is `x @ W + b` followed by an activation, the
whole network is a few such lines. So the final program stays small; Keras
is needed only for training (uv group "train").

Input: the 69 features of dataset.py (one hand, one frame). The network
sees them standardised with the mean and standard deviation of the training
data (each feature then has mean 0 and spread 1, which makes training
stable); those two vectors are saved with the weights, because the same
transformation must be applied when the model is used.

Output: one probability per finger (thumb..pinky) that it is bent, five
independent sigmoids, not a softmax, because several fingers can be bent
at the same time (multi-label).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from gamepad.dataset import FEATURE_NAMES, SessionData


def relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


ACTIVATIONS = {"relu": relu, "sigmoid": sigmoid, "linear": lambda x: x}


class MLPModel:
    """Loaded from the .npz of train_mlp.py; `scores(session)` makes it a
    model for evaluation.py, `predict_batch(X)` works on any feature rows."""

    name = "mlp"

    def __init__(self, path: Path) -> None:
        with np.load(path, allow_pickle=False) as z:
            self.info = json.loads(str(z["info"]))
            if self.info["features"] != FEATURE_NAMES:
                raise ValueError(f"{path} was trained on other features; train it again.")
            self.mean = z["mean"]
            self.std = z["std"]
            self.layers = [(z[f"W{i}"], z[f"b{i}"], ACTIVATIONS[act])
                           for i, act in enumerate(self.info["activations"])]

    def predict_batch(self, X: np.ndarray) -> np.ndarray:
        h = (X.astype(np.float64) - self.mean) / self.std
        for W, b, act in self.layers:
            h = act(h @ W + b)
        return h.astype(np.float32)

    def scores(self, s: SessionData) -> np.ndarray:
        return self.predict_batch(s.X)


def save_mlp(path: Path, weights: list[np.ndarray], activations: list[str],
             mean: np.ndarray, std: np.ndarray, info: dict) -> None:
    """weights = [W0, b0, W1, b1, ...] as Keras' model.get_weights() returns them."""
    info = dict(info, activations=activations, features=FEATURE_NAMES)
    arrays = {"mean": mean, "std": std, "info": np.array(json.dumps(info))}
    for i in range(len(activations)):
        arrays[f"W{i}"], arrays[f"b{i}"] = weights[2 * i], weights[2 * i + 1]
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)

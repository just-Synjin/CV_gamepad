"""Run a trained network in plain numpy (no TensorFlow needed).

Networks are trained with Keras (scripts/train.py, uv group "train") and
saved as an .npz file: the weights of every layer, a short description of
the layers, and the mean and standard deviation used to standardise the
input features. Here the saved network is only *used*. Each layer is a few
lines:

- dense:   y = x @ W + b, then the activation
- conv1d:  a small window of W slides along the time axis; at every
           position the frames under it are multiplied with it and summed
           (a "valid" convolution: the output is shorter than the input)
- flatten: (frames, channels) -> one long vector

Dropout layers are left out: they only act during training.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from gamepad.dataset import FEATURE_SETS, feature_set_of


def relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0)


def sigmoid(x: np.ndarray) -> np.ndarray:
    # Clipped: exp(-x) overflows for very negative x; sigmoid(+-60) is 0 or 1 anyway.
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


ACTIVATIONS = {"relu": relu, "sigmoid": sigmoid, "linear": lambda x: x}


def conv1d(x: np.ndarray, W: np.ndarray, b: np.ndarray, dilation: int = 1) -> np.ndarray:
    """x (N, T, C), W (k, C, O) as Keras stores it -> (N, T - dilation*(k-1), O)."""
    k = W.shape[0]
    t_out = x.shape[1] - dilation * (k - 1)
    out = np.zeros((x.shape[0], t_out, W.shape[2]))
    for j in range(k):  # one kernel position at a time, all windows at once
        out += x[:, j * dilation: j * dilation + t_out, :] @ W[j]
    return out + b


class NumpyNet:
    """A network saved by save_net(); forward(x) gives the five finger scores."""

    def __init__(self, path: Path) -> None:
        with np.load(path, allow_pickle=False) as z:
            self.info = json.loads(str(z["info"]))
            try:  # which feature set the network was trained on, from the column names
                self.features = feature_set_of(self.info["features"])
            except ValueError:
                raise ValueError(f"{path} was trained on other features; train it again.") from None
            self.mean, self.std = z["mean"], z["std"]
            self.layers = []
            for i, spec in enumerate(self.info["layers"]):
                weights = (z[f"W{i}"], z[f"b{i}"]) if spec["type"] in ("dense", "conv1d") else None
                self.layers.append((spec, weights))

    def forward(self, x: np.ndarray) -> np.ndarray:
        h = (x.astype(np.float64) - self.mean) / self.std  # standardise the last axis (features)
        for spec, weights in self.layers:
            if spec["type"] == "dense":
                h = ACTIVATIONS[spec["activation"]](h @ weights[0] + weights[1])
            elif spec["type"] == "conv1d":
                h = ACTIVATIONS[spec["activation"]](conv1d(h, *weights, spec.get("dilation", 1)))
            elif spec["type"] == "flatten":
                h = h.reshape(len(h), -1)
            else:
                raise ValueError(f"unknown layer {spec['type']}")
        return h.astype(np.float32)


def save_net(path: Path, layers: list[tuple[dict, list[np.ndarray]]], mean: np.ndarray,
             std: np.ndarray, info: dict, features: str = "palm") -> None:
    """layers: (spec, [W, b] or []) per layer, e.g. ({"type": "dense", "activation": "relu"}, [W, b]).
    features: the feature set of dataset.FEATURE_SETS the network was trained on."""
    arrays = {"mean": mean, "std": std}
    for i, (spec, weights) in enumerate(layers):
        if weights:
            arrays[f"W{i}"], arrays[f"b{i}"] = weights
    info = dict(info, layers=[spec for spec, _ in layers], features=FEATURE_SETS[features])
    arrays["info"] = np.array(json.dumps(info))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)

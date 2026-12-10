import numpy as np
import pytest

from gamepad.dataset import FEATURE_NAMES
from gamepad.models.mlp import MLPModel, save_mlp


def test_numpy_forward_pass_by_hand(tmp_path):
    n = len(FEATURE_NAMES)
    W0 = np.zeros((n, 2))
    W0[0, 0], W0[1, 1] = 1.0, -1.0           # hidden = relu(x0), relu(-x1)
    W1 = np.zeros((2, 5))
    W1[0, :] = 1.0                           # every output = sigmoid(hidden0)
    path = tmp_path / "m.npz"
    save_mlp(path, [W0, np.zeros(2), W1, np.zeros(5)], ["relu", "sigmoid"],
             mean=np.zeros(n), std=np.ones(n), info={"seed": 0})
    model = MLPModel(path)
    X = np.zeros((2, n), np.float32)
    X[0, 0] = 2.0
    X[1, 0] = -3.0                           # relu cuts it to 0 -> sigmoid(0) = 0.5
    out = model.predict_batch(X)
    assert out.shape == (2, 5)
    assert np.allclose(out[0], 1 / (1 + np.exp(-2.0))) and np.allclose(out[1], 0.5)
    assert model.info["seed"] == 0


def test_features_must_match(tmp_path):
    n = len(FEATURE_NAMES)
    path = tmp_path / "m.npz"
    save_mlp(path, [np.zeros((n, 5)), np.zeros(5)], ["sigmoid"], np.zeros(n), np.ones(n), {})
    data = dict(np.load(path))
    import json
    info = json.loads(str(data["info"]))
    info["features"] = info["features"][:-1]  # pretend: trained on older features
    data["info"] = np.array(json.dumps(info))
    np.savez(path, **data)
    with pytest.raises(ValueError):
        MLPModel(path)


def test_same_as_keras(tmp_path):
    keras = pytest.importorskip("keras")  # only with the training group installed
    n = len(FEATURE_NAMES)
    keras.utils.set_random_seed(1)
    model = keras.Sequential([keras.Input((n,)), keras.layers.Dense(8, activation="relu"),
                              keras.layers.Dropout(0.2), keras.layers.Dense(5, activation="sigmoid")])
    path = tmp_path / "m.npz"
    save_mlp(path, model.get_weights(), ["relu", "sigmoid"], np.zeros(n), np.ones(n), {})
    X = np.random.default_rng(0).normal(size=(20, n)).astype(np.float32)
    assert np.allclose(model.predict(X, verbose=0), MLPModel(path).predict_batch(X), atol=1e-5)

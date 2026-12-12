"""numpy forward pass of the trained networks (models/numpy_net.py)."""

import json

import numpy as np
import pytest

from gamepad.dataset import FEATURE_NAMES
from gamepad.models.cnn1d import CNN1DModel
from gamepad.models.mlp import MLPModel
from gamepad.models.numpy_net import NumpyNet, conv1d, save_net

N = len(FEATURE_NAMES)


def test_dense_forward_pass_by_hand(tmp_path):
    W0 = np.zeros((N, 2))
    W0[0, 0], W0[1, 1] = 1.0, -1.0           # hidden = relu(x0), relu(-x1)
    W1 = np.zeros((2, 5))
    W1[0, :] = 1.0                           # every output = sigmoid(hidden0)
    path = tmp_path / "m.npz"
    save_net(path, [({"type": "dense", "activation": "relu"}, [W0, np.zeros(2)]),
                    ({"type": "dense", "activation": "sigmoid"}, [W1, np.zeros(5)])],
             np.zeros(N), np.ones(N), {"seed": 0})
    X = np.zeros((2, N), np.float32)
    X[0, 0] = 2.0
    X[1, 0] = -3.0                           # relu cuts it to 0 -> sigmoid(0) = 0.5
    out = MLPModel(path).predict_batch(X)
    assert np.allclose(out[0], 1 / (1 + np.exp(-2.0))) and np.allclose(out[1], 0.5)


def test_conv1d_by_hand():
    x = np.arange(6, dtype=float).reshape(1, 6, 1)   # frames 0..5, one channel
    W = np.array([[[1.0]], [[-1.0]]])                # kernel 2: x[t] - x[t+1]
    assert np.allclose(conv1d(x, W, np.zeros(1))[0, :, 0], [-1] * 5)
    assert np.allclose(conv1d(x, W, np.zeros(1), dilation=2)[0, :, 0], [-2] * 4)


def test_features_must_match(tmp_path):
    path = tmp_path / "m.npz"
    save_net(path, [({"type": "dense", "activation": "sigmoid"}, [np.zeros((N, 5)), np.zeros(5)])],
             np.zeros(N), np.ones(N), {})
    data = dict(np.load(path))
    info = json.loads(str(data["info"]))
    info["features"] = info["features"][:-1]  # pretend: trained on older features
    data["info"] = np.array(json.dumps(info))
    np.savez(path, **data)
    with pytest.raises(ValueError):
        NumpyNet(path)


def test_same_as_keras(tmp_path):
    keras = pytest.importorskip("keras")  # only with the training group installed
    import importlib.util
    import sys
    from pathlib import Path
    spec = importlib.util.spec_from_file_location(
        "train", Path(__file__).parents[1] / "scripts" / "train.py")
    train = importlib.util.module_from_spec(spec)
    sys.modules["train"] = train
    spec.loader.exec_module(train)

    rng = np.random.default_rng(0)
    for name, build, cls, shape in (("mlp", train.build_mlp, MLPModel, (20, N)),
                                    ("cnn1d", train.build_cnn1d, CNN1DModel, (20, train.WINDOW, N))):
        keras.utils.set_random_seed(1)
        model = build(keras, N)
        path = tmp_path / f"{name}.npz"
        info = {"window": train.WINDOW} if name == "cnn1d" else {}
        save_net(path, train.export_layers(model), np.zeros(N), np.ones(N), info)
        X = rng.normal(size=shape).astype(np.float32)
        assert np.allclose(model.predict(X, verbose=0), cls(path).predict_batch(X), atol=1e-5), name


def test_live_predict_matches_training_rows(tmp_path):
    """The live call (HandFeatures + world landmarks) must give the network
    the same numbers as the training rows (dataset.hand_vector)."""
    from gamepad.dataset import FINGERS, hand_vector
    from gamepad.features import compute_features

    from gamepad.dataset import FEATURE_SETS

    rng = np.random.default_rng(3)
    for features, names in FEATURE_SETS.items():
        n = len(names)
        path = tmp_path / f"{features}.npz"
        save_net(path, [({"type": "dense", "activation": "relu"}, [rng.normal(size=(n, 8)), np.zeros(8)]),
                        ({"type": "dense", "activation": "sigmoid"}, [rng.normal(size=(8, 5)), np.zeros(5)])],
                 rng.normal(size=n), np.ones(n) * 2.0, {}, features=features)
        model = MLPModel(path)
        assert model.features == features  # the model knows its feature set
        for side in ("L", "R"):
            world = rng.normal(size=(21, 3)) * 0.02
            image = np.abs(rng.normal(size=(21, 2))) * 0.3 + 0.3
            live = model.predict(compute_features(image, world, side, True, (640, 480)), world)
            offline = model.predict_batch(
                hand_vector(image, world, side, True, (640, 480), features)[None])[0]
            assert np.allclose([live[f] for f in FINGERS], offline)


def test_model_of_the_first_feature_version_still_loads(tmp_path):
    """mlp.npz files trained before there were feature sets used p0_x.. + facing."""
    from gamepad.dataset import FEATURE_SETS
    old = [f"p{i}_{a}" for i in range(21) for a in "xyz"] + [
        "bend_thumb", "bend_index", "bend_middle", "bend_ring", "bend_pinky", "facing"]
    assert FEATURE_SETS["camera_facing"] == old
    path = tmp_path / "old.npz"
    n = len(old)
    save_net(path, [({"type": "dense", "activation": "sigmoid"}, [np.zeros((n, 5)), np.zeros(5)])],
             np.zeros(n), np.ones(n), {}, features="camera_facing")
    assert MLPModel(path).features == "camera_facing"

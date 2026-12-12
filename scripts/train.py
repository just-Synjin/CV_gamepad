"""Train finger models with Keras and compare them with the rule baseline.

Needs the training group:  uv sync --group train

Models (--model, one or several):
- mlp:   one frame of one hand -> five finger probabilities (models/mlp.py)
- cnn1d: the last WINDOW frames of one hand -> the same (models/cnn1d.py)

Split (what the models may learn from and what they are tested on):
- --test-participants P03 ...: every session of these people is the test
  set: how the system works on a person it never saw (the honest split);
- --test-sessions P01/S04_lowlight ...: these sessions are the test set;
- neither, while there are few sessions: every session is cut into 30 s
  chunks, even chunks train, odd chunks test (dataset.chunk_split).
  Optimistic, for development only, and reported as such.
- --final: the model for the live program, trained on every session of
  every person, with no test set. Its quality is what the honest splits
  above measured; more people in training can only help it.
A fifth of the training chunks is *validation*: training watches the error
there and stops when it no longer improves (early stopping), so the network
does not learn the training frames by heart (overfitting). The test data is
used once, at the end, for every model the same.

Training rows: trusted ("hold") frames, flipped hands included. Up to
protocol 4 a flipped hand always had straight fingers; from protocol 5 on
fingers are also bent while the hand is flipped (LT/RT + a button).

Feature set (--features, default recognition.features in config.yaml):
palm, camera or camera_facing, see dataset.py. The saved model remembers
its set, the live program uses it automatically.

Saves models/<model>.npz (run in numpy, see models/numpy_net.py) and the
comparison table to <results_dir>/train_<time>.json.
--no-save: compare only, keep the models already in models/ (for test
splits, so an experiment never replaces the model of the live program).

Run:  uv run python scripts/train.py [--model mlp cnn1d] [--features palm|camera|camera_facing]
      [--test-participants P03 ... | --test-sessions P01/S04_lowlight ... | --final]
      [--no-save] [--epochs 300] [--seed 0] [--config config.yaml]
"""

import argparse
import json
import os
from datetime import datetime
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # hide TensorFlow's start-up messages

import numpy as np  # noqa: E402

from gamepad.config import DEFAULT_CONFIG, load_config, resolve_path  # noqa: E402
from gamepad.dataset import FEATURE_SETS, FINGERS, chunk_split, load_all, padded_windows  # noqa: E402
from gamepad.evaluation import RulePredictor, evaluate  # noqa: E402
from gamepad.models.cnn1d import CNN1DModel  # noqa: E402
from gamepad.models.mlp import MLPModel  # noqa: E402
from gamepad.models.numpy_net import save_net  # noqa: E402

WINDOW = 15     # frames seen by the 1D-CNN: half a second at 30 FPS
DROPOUT = 0.2
VAL_EVERY = 5   # every 5th training chunk is validation
# A bent finger is rare (1-3 % of the frames): with a plain loss the cheapest
# answer is "never bent", and the models missed a third of the presses.
# Missing a bent finger costs POS_WEIGHT times more than a wrong "bent".
POS_WEIGHT = 5.0


def weighted_bce(pos_weight: float):
    """Binary cross-entropy where the "bent" examples weigh pos_weight times more."""
    import keras.ops as K

    def loss(y_true, y_pred):
        p = K.clip(y_pred, 1e-7, 1 - 1e-7)
        return -K.mean(pos_weight * y_true * K.log(p) + (1 - y_true) * K.log(1 - p))
    return loss


def build_mlp(keras, n_features: int):
    L = keras.layers
    return keras.Sequential([
        keras.Input((n_features,)),
        L.Dense(64, activation="relu"), L.Dropout(DROPOUT),
        L.Dense(32, activation="relu"), L.Dropout(DROPOUT),
        # Five sigmoids: one independent "is this finger bent" per finger.
        L.Dense(len(FINGERS), activation="sigmoid"),
    ])


def build_cnn1d(keras, n_features: int):
    L = keras.layers
    # Small on purpose: a first version with 23 000 weights learned the few
    # thousand training windows by heart (overfitting) and then answered
    # "never bent" everywhere. This one has about 4 300.
    return keras.Sequential([
        keras.Input((WINDOW, n_features)),
        # Kernel 1: the same small dense layer applied to every frame on its
        # own, 68 features -> 16 per frame.
        L.Conv1D(16, 1, activation="relu"),
        # Kernel 5: looks at 5 neighbouring frames at a time, sliding along
        # the window: 15 -> 11 -> 7 positions ("valid": no padding).
        L.Conv1D(16, 5, activation="relu"),
        L.Conv1D(16, 5, activation="relu"),
        L.Flatten(), L.Dropout(0.3),
        L.Dense(len(FINGERS), activation="sigmoid"),
    ])


MODELS = {
    # name: (build, input of one part -> (inputs of its hold rows), numpy class)
    "mlp": (build_mlp, lambda p: p.X[p.hold], MLPModel),
    "cnn1d": (build_cnn1d, lambda p: padded_windows(p, WINDOW)[p.hold], CNN1DModel),
}


def export_layers(model) -> list[tuple[dict, list]]:
    """Keras layers -> (spec, weights) for numpy_net.save_net. Dropout is
    skipped: it only acts during training."""
    out = []
    for layer in model.layers:
        kind = type(layer).__name__
        if kind == "Dense":
            out.append(({"type": "dense", "activation": layer.get_config()["activation"]},
                        layer.get_weights()))
        elif kind == "Conv1D":
            cfg = layer.get_config()
            if cfg["padding"] != "valid":
                raise ValueError("numpy_net supports only padding='valid'")
            out.append(({"type": "conv1d", "activation": cfg["activation"],
                         "dilation": int(cfg["dilation_rate"][0])}, layer.get_weights()))
        elif kind == "Flatten":
            out.append(({"type": "flatten"}, []))
        elif kind != "Dropout":
            raise ValueError(f"cannot export layer {kind}")
    return out


def split_data(sessions, args):
    if args.final:
        a, b = chunk_split(sessions)  # chunks only to take validation from, all of them train
        return a + b, [], {"kind": "final", "sessions": [s.group for s in sessions]}
    if args.test_participants:
        args.test_sessions = [s.group for s in sessions if s.participant in args.test_participants]
        if not args.test_sessions:
            raise SystemExit(f"No sessions of {', '.join(args.test_participants)}.")
    if args.test_sessions:
        test = [s for s in sessions if s.group in args.test_sessions]
        rest = [s for s in sessions if s.group not in args.test_sessions]
        if not test or not rest:
            raise SystemExit("Need at least one test and one training session.")
        a, b = chunk_split(rest)  # chunks only to take validation from, all of them train
        return a + b, test, {"kind": "sessions", "test": [s.group for s in test]}
    print("NOTE: development split inside the same sessions (30 s chunks). Numbers are "
          "optimistic; record more sessions and use --test-participants / --test-sessions.")
    train, test = chunk_split(sessions)
    return train, test, {"kind": "chunks_30s", "sessions": [s.group for s in sessions]}


def train_one(keras, name, fit, val, args, split):
    build, inputs, numpy_class = MODELS[name]
    X_fit = np.concatenate([inputs(p) for p in fit])
    y_fit = np.concatenate([p.y[p.hold] for p in fit]).astype(np.float32)
    X_val = np.concatenate([inputs(p) for p in val])
    y_val = np.concatenate([p.y[p.hold] for p in val]).astype(np.float32)
    # Standardise every feature with the training mean and spread (the same
    # numbers are saved and used later, also live).
    frames = X_fit.reshape(-1, X_fit.shape[-1])
    mean, std = frames.mean(axis=0), frames.std(axis=0) + 1e-6

    keras.utils.set_random_seed(args.seed)  # same seed -> same weights -> reproducible numbers
    model = build(keras, X_fit.shape[-1])
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss=weighted_bce(POS_WEIGHT))
    stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True)
    hist = model.fit((X_fit - mean) / std, y_fit, validation_data=((X_val - mean) / std, y_val),
                     epochs=args.epochs, batch_size=256, callbacks=[stop], verbose=0).history
    best = int(np.argmin(hist["val_loss"]))
    print(f"{name}: {len(X_fit)} training rows, stopped after {len(hist['loss'])} epochs, "
          f"best {best + 1}: train loss {hist['loss'][best]:.4f}, validation {hist['val_loss'][best]:.4f}")

    if args.no_save:  # experiment only: a temporary file, models/ stays as it is
        import tempfile
        out = Path(tempfile.mkdtemp()) / f"{name}.npz"
    else:
        out = resolve_path(args.models_dir) / f"{name}.npz"
    info = {"split": split, "seed": args.seed, "epochs": len(hist["loss"]), "pos_weight": POS_WEIGHT,
            "trained": f"{datetime.now():%Y-%m-%d %H:%M}", "params": model.count_params()}
    if name == "cnn1d":
        info["window"] = WINDOW
    save_net(out, export_layers(model), mean, std, info, features=args.features)
    loaded = numpy_class(out)
    # The numpy forward pass must give what Keras gives, or the live program
    # would run another model than the one measured here.
    diff = np.abs(model.predict((X_val[:500] - mean) / std, verbose=0)
                  - loaded.predict_batch(X_val[:500])).max()
    print(f"  saved {out} ({model.count_params()} weights), numpy vs Keras max difference {diff:.1e}")
    if diff > 1e-4:
        raise SystemExit("numpy forward pass differs from Keras")
    return loaded


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", nargs="+", choices=sorted(MODELS), default=["mlp", "cnn1d"])
    parser.add_argument("--test-sessions", nargs="*", default=None)
    parser.add_argument("--test-participants", nargs="*", default=None,
                        help="all sessions of these people are the test set, e.g. P03")
    parser.add_argument("--final", action="store_true",
                        help="train on every session, no test set: the model for the live program")
    parser.add_argument("--features", choices=sorted(FEATURE_SETS), default=None,
                        help="feature set (default: recognition.features in config.yaml)")
    parser.add_argument("--no-save", action="store_true",
                        help="do not replace the models in models/ (experiments)")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    cfg = load_config(args.config)
    args.models_dir = cfg["paths"]["models_dir"]
    args.features = args.features or cfg["recognition"].get("features", "palm")
    print(f"Feature set: {args.features}")
    if args.final and (args.test_participants or args.test_sessions):
        raise SystemExit("--final trains on everything: do not name test data.")

    import keras  # imported here: the rest of the project does not need it

    sessions = load_all(resolve_path(cfg["paths"]["recordings_dir"]), features=args.features)
    train_parts, test, split = split_data(sessions, args)
    val = train_parts[::VAL_EVERY]
    fit = [p for i, p in enumerate(train_parts) if i % VAL_EVERY]
    trained = [train_one(keras, name, fit, val, args, split) for name in args.model]
    if not test:  # --final: nothing to test on
        print(f"Final models trained on {len(sessions)} sessions: {', '.join(split['sessions'])}")
        return

    print("\nTest data: " + ("sessions " + ", ".join(split["test"]) if split["kind"] == "sessions"
                             else f"{len(test)} chunks of 30 s"))
    results = {}
    for model in [RulePredictor()] + trained:
        r = evaluate(model, test, cfg)
        results[model.name] = {"summary": r.summary(), "f1": {k: c.f1 for k, c in r.frame.items()},
                               "f1_flipped": {k: c.f1 for k, c in r.frame_flipped.items()},
                               "false_by_kind": r.events.false_by_kind}
    print(f"{'':<7}{'macro F1':>9}{'flip F1':>8}{'false/min':>10}{'rest/min':>9}{'missed':>8}{'delay ms':>9}   "
          + " ".join(f"{f.value[:5]:>6}" for f in FINGERS))
    for name, res in results.items():
        s = res["summary"]
        print(f"{name:<7}{s['macro_f1']:>9.2f}{s['macro_f1_flipped']:>8.2f}{s['false_per_min']:>10.2f}{s['false_per_min_rest']:>9.2f}"
              f"{s['miss_rate']:>8.0%}{s['delay_ms_median']:>9.0f}   "
              + " ".join(f"{res['f1'][f.value]:>6.2f}" for f in FINGERS))
    for name, res in results.items():
        print(f"{name}: false presses started during {res['false_by_kind']}")

    out_dir = resolve_path(cfg["paths"]["results_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"train_{datetime.now():%Y%m%d_%H%M%S}.json"
    path.write_text(json.dumps({"split": split, "features": args.features, "seed": args.seed,
                                "results": results}, indent=2, default=float),
                    encoding="utf-8")
    print(f"Saved {path}")


if __name__ == "__main__":
    main()

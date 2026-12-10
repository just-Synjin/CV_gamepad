"""Train the MLP finger model with Keras and compare it with the rule baseline.

Needs the training group:  uv sync --group train

Split (what the model may learn from and what it is tested on):
- default, while there are few sessions: every session is cut into 30 s
  chunks, even chunks train, odd chunks test (dataset.chunk_split);
- --test-sessions P01/S04_lowlight ...: those sessions are the test set and
  never seen in training (honest);
- --test-participants P03 ...: every session of these people is the test
  set (the most honest: how the model works on a person it never saw).
A fifth of the training chunks is kept aside as *validation* data: the
training watches the error there and stops when it no longer improves
("early stopping"), so the network does not learn the training frames by
heart (overfitting). The test data is used only once, at the end.

Training rows: trusted ("hold") frames, flipped hands included (their
fingers are labelled relaxed, so the model learns that a hand seen from
the back is not a bent finger: most false presses of the rule baseline
happen around palm flips).

Saves the weights to models/mlp.npz (forward pass in numpy, see
gamepad/models/mlp.py) and the comparison to <results_dir>/mlp_<time>.json.

Run:  uv run python scripts/train_mlp.py [--test-sessions ... | --test-participants P03 ...]
      [--epochs 100] [--seed 0]
      [--out models/mlp.npz] [--config config.yaml]
"""

import argparse
import json
import os
from datetime import datetime
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # hide TensorFlow's start-up messages

import numpy as np  # noqa: E402

from gamepad.config import DEFAULT_CONFIG, load_config, resolve_path  # noqa: E402
from gamepad.dataset import FINGERS, chunk_split, load_all  # noqa: E402
from gamepad.evaluation import RulePredictor, evaluate  # noqa: E402
from gamepad.models.mlp import MLPModel, save_mlp  # noqa: E402

HIDDEN = (64, 32)
DROPOUT = 0.2
VAL_EVERY = 5  # every 5th training chunk is validation


def rows(parts):
    """Feature rows and targets of the trusted frames of these parts."""
    X = np.concatenate([p.X[p.hold] for p in parts])
    y = np.concatenate([p.y[p.hold] for p in parts]).astype(np.float32)
    return X, y


def build_model(n_features: int):
    import keras
    from keras import layers
    model = keras.Sequential([keras.Input((n_features,))])
    for units in HIDDEN:
        model.add(layers.Dense(units, activation="relu"))
        # Dropout switches off a random 20 % of the neurons at every training
        # step, so the network cannot rely on a single one: less overfitting.
        # When the model is used it does nothing, so the numpy model skips it.
        model.add(layers.Dropout(DROPOUT))
    # Five sigmoids: one independent "is this finger bent" per finger.
    model.add(layers.Dense(len(FINGERS), activation="sigmoid"))
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="binary_crossentropy")
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--test-sessions", nargs="*", default=None)
    parser.add_argument("--test-participants", nargs="*", default=None,
                        help="all sessions of these people are the test set, e.g. P03")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("models/mlp.npz"))
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    cfg = load_config(args.config)

    import keras  # imported here: the rest of the project does not need it
    keras.utils.set_random_seed(args.seed)  # same seed -> same weights -> reproducible numbers

    sessions = load_all(resolve_path(cfg["paths"]["recordings_dir"]))
    if args.test_participants:
        args.test_sessions = [s.group for s in sessions if s.participant in args.test_participants]
        if not args.test_sessions:
            raise SystemExit(f"No sessions of {', '.join(args.test_participants)}.")
    if args.test_sessions:
        test = [s for s in sessions if s.group in args.test_sessions]
        train_sessions = [s for s in sessions if s.group not in args.test_sessions]
        if not test or not train_sessions:
            raise SystemExit("Need at least one test and one training session.")
        train_parts, val_extra = chunk_split(train_sessions)
        train_parts += val_extra  # all of the training sessions, validation is taken below
        split = {"kind": "sessions", "test": [s.group for s in test]}
    else:
        train_parts, test = chunk_split(sessions)
        split = {"kind": "chunks_30s", "sessions": [s.group for s in sessions]}
        print("NOTE: development split inside the same sessions (30 s chunks). "
              "Numbers are optimistic; record more sessions and use --test-sessions.")
    val = train_parts[::VAL_EVERY]
    fit = [p for i, p in enumerate(train_parts) if i % VAL_EVERY]

    X_fit, y_fit = rows(fit)
    X_val, y_val = rows(val)
    mean, std = X_fit.mean(axis=0), X_fit.std(axis=0) + 1e-6
    norm = lambda X: (X - mean) / std  # noqa: E731
    print(f"Training rows {len(X_fit)}, validation {len(X_val)}, "
          f"bent share per finger {np.round(y_fit.mean(axis=0), 3)}")

    model = build_model(X_fit.shape[1])
    stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)
    history = model.fit(norm(X_fit), y_fit, validation_data=(norm(X_val), y_val),
                        epochs=args.epochs, batch_size=256, callbacks=[stop], verbose=0)
    losses = history.history
    best = int(np.argmin(losses["val_loss"]))
    print(f"Stopped after {len(losses['loss'])} epochs; best epoch {best + 1}: "
          f"train loss {losses['loss'][best]:.4f}, validation loss {losses['val_loss'][best]:.4f}")

    out = resolve_path(args.out)
    activations = ["relu"] * len(HIDDEN) + ["sigmoid"]
    save_mlp(out, model.get_weights(), activations, mean, std,
             {"split": split, "seed": args.seed, "hidden": list(HIDDEN),
              "epochs": len(losses["loss"]), "trained": f"{datetime.now():%Y-%m-%d %H:%M}"})
    mlp = MLPModel(out)

    # The numpy forward pass must give what Keras gives, or the live program
    # would run a different model than the one we measured.
    check = norm(X_val[:500])
    diff = np.abs(model.predict(check, verbose=0) - mlp.predict_batch(X_val[:500])).max()
    print(f"Saved {out}  (numpy vs Keras max difference {diff:.1e})")
    if diff > 1e-4:
        raise SystemExit("numpy forward pass differs from Keras")

    print("\nTest data: " + ("sessions " + ", ".join(split["test"]) if split["kind"] == "sessions"
                             else f"{len(test)} chunks of 30 s"))
    results = {}
    for model_ in (RulePredictor(), mlp):
        r = evaluate(model_, test, cfg)
        results[model_.name] = {"summary": r.summary(),
                                "f1": {k: c.f1 for k, c in r.frame.items()},
                                "false_by_kind": r.events.false_by_kind}
    print(f"{'':<6}{'macro F1':>9}{'false/min':>10}{'rest/min':>9}{'missed':>8}{'delay ms':>9}   "
          + " ".join(f"{f.value[:5]:>6}" for f in FINGERS))
    for name, res in results.items():
        s = res["summary"]
        print(f"{name:<6}{s['macro_f1']:>9.2f}{s['false_per_min']:>10.2f}{s['false_per_min_rest']:>9.2f}"
              f"{s['miss_rate']:>8.0%}{s['delay_ms_median']:>9.0f}   "
              + " ".join(f"{res['f1'][f.value]:>6.2f}" for f in FINGERS))
    for name, res in results.items():
        print(f"{name}: false presses started during {res['false_by_kind']}")

    out_dir = resolve_path(cfg["paths"]["results_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"mlp_{datetime.now():%Y%m%d_%H%M%S}.json"
    path.write_text(json.dumps({"split": split, "weights": str(out), "results": results},
                               indent=2, default=float), encoding="utf-8")
    print(f"Saved {path}")


if __name__ == "__main__":
    main()

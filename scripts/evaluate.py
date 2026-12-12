"""Evaluate a finger model on recorded sessions (metrics: gamepad/evaluation.py).

Prints per-finger frame metrics, the gaming metrics (false presses per
minute, missed presses, press delay), where the false presses happened and
one line per session; saves everything to <results_dir>/<model>_<time>.json
so the comparison table can be built from the files later.

Run:  uv run python scripts/evaluate.py [--model rule|mlp|cnn1d] [--sessions P01/S03_normal ...]
      [--weights models/<model>.npz] [--min-protocol 3] [--config config.yaml]
"""

import argparse
import json
import math
from datetime import datetime
from pathlib import Path

from gamepad.config import DEFAULT_CONFIG, load_config, resolve_path
from gamepad.dataset import load_all
from gamepad.evaluation import RulePredictor, evaluate, macro_f1
from gamepad.models.cnn1d import CNN1DModel
from gamepad.models.mlp import MLPModel

MODELS = {"rule": lambda weights: RulePredictor(), "mlp": MLPModel, "cnn1d": CNN1DModel}


def fmt(x: float, pct: bool = False) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "-"
    return f"{x:.0%}" if pct else f"{x:.2f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", choices=sorted(MODELS), default="rule")
    parser.add_argument("--weights", type=Path, default=None,
                        help="trained weights (default models/<model>.npz)")
    parser.add_argument("--sessions", nargs="*", help="only these, e.g. P01/S03_normal")
    parser.add_argument("--min-protocol", type=int, default=3)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    cfg = load_config(args.config)

    weights = args.weights or Path(cfg["paths"]["models_dir"]) / f"{args.model}.npz"
    model = MODELS[args.model](resolve_path(weights))
    features = getattr(model, "features", "palm")  # the rule model uses only the bends
    sessions = load_all(resolve_path(cfg["paths"]["recordings_dir"]), args.min_protocol, features)
    if args.sessions:
        sessions = [s for s in sessions if s.group in args.sessions]
    if not sessions:
        raise SystemExit("No sessions to evaluate.")
    print(f"Model {args.model} ({features} features) on {len(sessions)} session(s): "
          + ", ".join(s.group for s in sessions))
    split = getattr(model, "info", {}).get("split", {})
    if split.get("kind") == "final":
        print("WARNING: this is the final model, trained on every session: these numbers are "
              "on its own training data, not a test. Use train.py --test-participants instead.")
    elif split.get("kind") == "chunks_30s":
        print("WARNING: this model was trained on 30 s chunks of these sessions; whole-session "
              "numbers include its training data. Use train.py's own comparison instead.")
    elif split.get("kind") == "sessions":
        seen = sorted(set(s.group for s in sessions) - set(split["test"]))
        if seen:
            print(f"WARNING: the model was trained on {', '.join(seen)}; those numbers are not a test.")
    result = evaluate(model, sessions, cfg)

    tables = [("hand not flipped", result.frame)]
    if any(c.tp + c.fn for c in result.frame_flipped.values()):  # bent fingers on flipped hands (protocol 5+)
        tables.append(("hand flipped, LT/RT held", result.frame_flipped))
    for title, counts in tables:
        print(f"\nPer finger (trusted frames, {title}; both hands together)")
        print(f"{'finger':<8}{'precision':>10}{'recall':>8}{'F1':>7}{'TP':>8}{'FP':>7}{'FN':>7}{'TN':>8}")
        for finger, c in counts.items():
            print(f"{finger:<8}{fmt(c.precision, True):>10}{fmt(c.recall, True):>8}{fmt(c.f1):>7}"
                  f"{c.tp:>8}{c.fp:>7}{c.fn:>7}{c.tn:>8}")

    summary = result.summary()
    ev = result.events
    print("\nAs in the game (hysteresis of the live controller)")
    print(f"  press events          {ev.presses}  (asked for: {ev.asked})")
    print(f"  false presses         {ev.false_presses}  = {fmt(ev.false_per_min)} per minute")
    print(f"  false presses at rest {ev.false_at_rest}  = {fmt(ev.false_per_min_rest)} per minute of rest")
    print(f"  missed presses        {ev.missed}  = {fmt(ev.miss_rate, True)} of asked")
    print(f"  press delay           median {fmt(summary['delay_ms_median'])} ms, "
          f"90 % within {fmt(summary['delay_ms_p90'])} ms")
    if ev.false_by_kind:
        print("  false presses started during: "
              + ", ".join(f"{k} {v}" for k, v in sorted(ev.false_by_kind.items(), key=lambda kv: -kv[1])))

    print("\nPer session")
    print(f"{'session':<20}{'macro F1':>9}{'false/min':>10}{'rest/min':>9}{'missed':>8}")
    for group, (counts, e) in result.per_session.items():
        print(f"{group:<20}{fmt(macro_f1(counts)):>9}{fmt(e.false_per_min):>10}{fmt(e.false_per_min_rest):>9}"
              f"{fmt(e.miss_rate, True):>8}")

    out_dir = resolve_path(cfg["paths"]["results_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{args.model}_{datetime.now():%Y%m%d_%H%M%S}.json"
    payload = {
        "model": args.model,
        "sessions": [s.group for s in sessions],
        "summary": summary,
        "per_finger": {k: vars(c) | {"precision": c.precision, "recall": c.recall, "f1": c.f1}
                       for k, c in result.frame.items()},
        "per_finger_flipped": {k: vars(c) | {"precision": c.precision, "recall": c.recall, "f1": c.f1}
                               for k, c in result.frame_flipped.items()},
        "events": {k: v for k, v in vars(ev).items() if k != "delays_ms"},
    }
    path.write_text(json.dumps(payload, indent=2, default=float), encoding="utf-8")
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()

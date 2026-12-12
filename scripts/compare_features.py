"""Compare the feature sets of dataset.py: leave-one-person-out, several seeds.

For every feature set, every participant and every seed this runs
scripts/train.py --test-participants <person> --no-save (the models in
models/ are never replaced) and collects the numbers from its result file.
Then it prints the mean over people and seeds per feature set and model,
and saves the tables (CSV and Markdown, for the report) to results_dir.

Why several seeds: with few people one training run can be lucky or
unlucky (the 1D-CNN moved by +-0.1 F1 between seeds). The mean of a few
runs is what the comparison should rest on.

Columns:
  F1        macro F1 on hands with the palm to the camera (higher = better)
  flip F1   macro F1 on flipped hands, LT/RT held (protocol 5 data only)
  false/min false presses per minute (lower = better; the gaming metric)
  missed    share of asked-for presses that never came

Run:  uv run --group train python scripts/compare_features.py
      [--features palm camera camera_facing] [--seeds 0 1 2] [--model mlp cnn1d]
      [--participants P01 P02 ...] [--config config.yaml]
Takes a while (about one minute per run).
"""

import argparse
import csv
import json
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

from gamepad.config import DEFAULT_CONFIG, load_config, resolve_path
from gamepad.dataset import FEATURE_SETS, load_all

TRAIN = Path(__file__).resolve().parent / "train.py"
METRICS = (("macro_f1", "F1"), ("macro_f1_flipped", "flip F1"),
           ("false_per_min", "false/min"), ("miss_rate", "missed"))


def run_one(features: str, person: str, seed: int, models: list[str], config: Path) -> dict:
    """One train.py run; returns {model name: summary dict}."""
    cmd = [sys.executable, str(TRAIN), "--features", features, "--test-participants", person,
           "--seed", str(seed), "--no-save", "--config", str(config), "--model", *models]
    out = subprocess.run(cmd, capture_output=True, text=True)
    saved = re.search(r"^Saved (.+\.json)$", out.stdout, re.MULTILINE)
    if out.returncode != 0 or not saved:
        print(out.stdout[-2000:], out.stderr[-2000:], sep="\n")
        raise SystemExit(f"train.py failed for {features} / {person} / seed {seed}")
    results = json.loads(Path(saved.group(1)).read_text(encoding="utf-8"))["results"]
    return {name: r["summary"] for name, r in results.items()}


def mean(values: list[float]) -> float:
    values = [v for v in values if v is not None and not np.isnan(v)]
    return float(np.mean(values)) if values else float("nan")


def fmt(value: float, key: str) -> str:
    if np.isnan(value):
        return "-"
    return f"{value:.0%}" if key == "miss_rate" else f"{value:.2f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--features", nargs="+", choices=sorted(FEATURE_SETS),
                        default=["palm", "camera", "camera_facing"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--model", nargs="+", choices=["mlp", "cnn1d"], default=["mlp", "cnn1d"])
    parser.add_argument("--participants", nargs="*", default=None, help="default: everyone")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    cfg = load_config(args.config)

    people = args.participants or sorted({s.participant for s in
                                          load_all(resolve_path(cfg["paths"]["recordings_dir"]))})
    total = len(args.features) * len(people) * len(args.seeds)
    print(f"{total} training runs: features {args.features}, people {people}, seeds {args.seeds}")

    rows = []  # one per (features, model, person, seed)
    done = 0
    for features in args.features:
        for person in people:
            for seed in args.seeds:
                done += 1
                print(f"[{done}/{total}] {features}, test {person}, seed {seed}", flush=True)
                for model, summary in run_one(features, person, seed, args.model, args.config).items():
                    if model == "rule" and (features != args.features[0] or seed != args.seeds[0]):
                        continue  # the rule does not depend on features or seeds: count it once
                    rows.append({"features": "-" if model == "rule" else features, "model": model,
                                 "person": person, "seed": seed, **summary})

    # Mean over people and seeds per (features, model).
    groups = {}
    for r in rows:
        groups.setdefault((r["features"], r["model"]), []).append(r)
    table = []
    for (features, model), rs in groups.items():
        table.append({"features": features, "model": model, "runs": len(rs),
                      **{k: mean([r[k] for r in rs]) for k, _ in METRICS}})

    header = f"{'features':<15}{'model':<7}{'runs':>5}" + "".join(f"{t:>11}" for _, t in METRICS)
    print("\nMean over people and seeds\n" + header)
    for t in table:
        print(f"{t['features']:<15}{t['model']:<7}{t['runs']:>5}"
              + "".join(f"{fmt(t[k], k):>11}" for k, _ in METRICS))

    print("\nPer person (mean over seeds): F1 / false per min")
    for features, model in [("-", "rule")] + [(f, "mlp") for f in args.features]:
        cells = []
        for person in people:
            rs = [r for r in rows if r["features"] == features and r["model"] == model
                  and r["person"] == person]
            if rs:
                cells.append(f"{person} {mean([r['macro_f1'] for r in rs]):.2f}/"
                             f"{mean([r['false_per_min'] for r in rs]):.1f}")
        label = "rule" if model == "rule" else f"mlp {features}"
        print(f"  {label:<19}" + "   ".join(cells))

    out_dir = resolve_path(cfg["paths"]["results_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / f"compare_features_{datetime.now():%Y%m%d_%H%M%S}"
    with stem.with_suffix(".csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    md = ["| features | model | runs | " + " | ".join(t for _, t in METRICS) + " |",
          "|---|---|---|" + "---|" * len(METRICS)]
    md += [f"| {t['features']} | {t['model']} | {t['runs']} | "
           + " | ".join(fmt(t[k], k) for k, _ in METRICS) + " |" for t in table]
    stem.with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nSaved {stem.with_suffix('.csv')} (every run) and {stem.with_suffix('.md')} (the table)")


if __name__ == "__main__":
    main()

"""Check recorded dataset sessions (see gamepad/recording/check.py).

Unpacks the zip files that participants sent (if their folder is not there
yet), then checks every session and prints one line per session plus the
warnings. Nothing is deleted or changed.

Run:  uv run python scripts/check_recordings.py [--root DIR] [--csv FILE] [--config config.yaml]
      --root: folder with P01/, P02/, ... and the zips (default paths.recordings_dir)
      --csv:  also save the table, e.g. for the report
"""

import argparse
import csv
from pathlib import Path

from gamepad.config import DEFAULT_CONFIG, load_config, resolve_path
from gamepad.recording.check import check_session, find_sessions, unpack_zips


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--csv", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    root = args.root or resolve_path(load_config(args.config)["paths"]["recordings_dir"])

    unpack_zips(root)
    sessions = find_sessions(root)
    if not sessions:
        print(f"No sessions under {root}")
        return

    columns = ["status", "frames", "minutes", "protocol", "fps", "max_gap_ms", "L_visible",
               "R_visible", "press_agree", "rest_false", "flip_agree", "flip_press_agree",
               "worst_finger"]
    reports = [check_session(folder) for folder in sessions]
    widths = [max(13, len(c) + 1) for c in columns]
    print(f"\n{'session':<18}" + "".join(f"{c:>{w}}" for c, w in zip(columns, widths)))
    for rep in reports:
        values = {"status": rep.status} | rep.stats
        name = f"{rep.folder.parent.name}/{rep.folder.name}"
        print(f"{name:<18}" + "".join(f"{str(values.get(c, '-')):>{w}}" for c, w in zip(columns, widths)))
    print()
    for rep in reports:
        for msg in rep.errors:
            print(f"ERROR {rep.folder.parent.name}/{rep.folder.name}: {msg}")
        for msg in rep.warnings:
            print(f"warn  {rep.folder.parent.name}/{rep.folder.name}: {msg}")

    if args.csv is not None:
        with args.csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["session"] + columns + ["warnings", "errors"])
            writer.writeheader()
            for rep in reports:
                writer.writerow({"session": f"{rep.folder.parent.name}/{rep.folder.name}",
                                 "status": rep.status, **rep.stats,
                                 "warnings": "; ".join(rep.warnings),
                                 "errors": "; ".join(rep.errors)})
        print(f"\nSaved {args.csv}")


if __name__ == "__main__":
    main()

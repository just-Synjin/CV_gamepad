"""Download the MediaPipe hand model to the path given in config.yaml.

Run:  uv run python scripts/download_model.py [--config config.yaml]
Does nothing if the model is already there.
"""

import argparse
import urllib.request
from pathlib import Path

from gamepad.config import DEFAULT_CONFIG, load_config, resolve_path
from gamepad.tracking import MODEL_URL


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    path = resolve_path(load_config(args.config)["paths"]["hand_model"])
    if path.exists():
        print(f"Model already present: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {MODEL_URL}")
    tmp = path.with_suffix(".part")  # a cut download never looks like a finished model
    urllib.request.urlretrieve(MODEL_URL, tmp)
    tmp.replace(path)
    print(f"Saved {path} ({path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()

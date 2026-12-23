"""Build the gesture gamepad as a program that runs without Python.

PyInstaller collects Python, the project and its libraries (OpenCV,
MediaPipe, numpy, vgamepad) into one folder with an executable. It builds
for the system it runs on: run this on Windows to get the .exe (it cannot
cross-build from Linux).

Result: dist/GestureGamepad/
    GestureGamepad.exe     scripts/run.py: MLP model, virtual pad on (--output auto)
    _internal/             Python and the libraries
    config.yaml            editable settings, read at every start
    models/                hand_landmarker.task and mlp.npz
    README.txt             what the user has to install first (ViGEmBus)
and dist/GestureGamepad-<system>.zip of that folder, for a GitHub release.

data/ (calibrations, logs) is created next to the exe when needed.

Needs:  models/hand_landmarker.task (scripts/download_model.py) and
        models/mlp.npz (scripts/train.py --model mlp --final).
Run:    uv run --group build python scripts/build_exe.py
"""

import platform
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAME = "GestureGamepad"
MODEL_FILES = ["hand_landmarker.task", "mlp.npz"]

README = """Gesture Gamepad: a virtual Xbox controller driven by your hands (webcam).

Before the first start (Linux):
  The program needs access to /dev/uinput: install the package steam-devices,
  then log out and back in. Start ./GestureGamepad from a terminal.

Before the first start (Windows):
  Install the ViGEmBus driver (virtual gamepad support):
  https://github.com/nefarius/ViGEmBus/releases  -> ViGEmBus_*.exe

Start:
  Double-click GestureGamepad.exe. A window shows the camera and your hands.
  1. Show both hands, palms to the camera, relaxed, and hold them still for
     3 seconds: this places the stick rings.
  2. Move a palm inside its ring = stick. Bend a finger = button:
       left hand:  index/middle/ring/little = D-pad up/down/left/right, thumb = LB
       right hand: index/middle/ring/little = A/B/X/Y, thumb = RB
       back of the hand to the camera = LT / RT
       fist = stick click (L3 / R3)
       V sign, held for a moment: left hand = Select, right hand = Start
  3. r = place the rings again, q or Esc = quit.
  The virtual controller exists only while the program runs.

Settings: config.yaml (camera, button layout, thresholds).
Options:  GestureGamepad.exe --help
"""


def main() -> None:
    import PyInstaller.__main__  # in the uv group "build"

    missing = [f for f in MODEL_FILES if not (ROOT / "models" / f).exists()]
    if missing:
        raise SystemExit(f"Missing models/{', models/'.join(missing)}: run scripts/download_model.py "
                         "and scripts/train.py --model mlp --final first.")

    dist, work = ROOT / "dist", ROOT / "build"
    PyInstaller.__main__.run([
        str(ROOT / "scripts" / "run.py"),
        "--name", NAME,
        "--noconfirm", "--clean",
        "--distpath", str(dist), "--workpath", str(work), "--specpath", str(work),
        "--paths", str(ROOT / "src"),
        # MediaPipe loads its native library and model files at run time,
        # which PyInstaller cannot see by following imports: take all of it.
        "--collect-all", "mediapipe",
        # vgamepad ships the ViGEm client DLL as a data file.
        *(["--collect-all", "vgamepad"] if sys.platform == "win32" else []),
        # Training only (MediaPipe imports TensorFlow if it happens to be
        # installed); would add over a gigabyte.
        "--exclude-module", "tensorflow", "--exclude-module", "keras",
        "--exclude-module", "pytest",
    ])

    app = dist / NAME
    shutil.copy2(ROOT / "config.yaml", app / "config.yaml")
    (app / "models").mkdir(exist_ok=True)
    for f in MODEL_FILES:
        shutil.copy2(ROOT / "models" / f, app / "models" / f)
    (app / "README.txt").write_text(README, encoding="utf-8")
    for f in ("LICENSE",):
        shutil.copy2(ROOT / f, app / f)

    archive = shutil.make_archive(str(dist / f"{NAME}-{platform.system()}"), "zip", dist, NAME)
    print(f"\nBuilt {app}\nRelease archive: {archive}")


if __name__ == "__main__":
    main()

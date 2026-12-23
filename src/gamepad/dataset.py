"""Recorded sessions -> arrays for training and evaluating finger models.

One *sample* is one hand in one camera frame. The left and the right hand
become separate samples of the same kind: the left hand is mirrored (x -> -x)
so it looks like a right hand, and one model serves both hands. That
doubles the data for every finger and keeps the models small. Which button
a finger presses is decided later by the controller, per side.

Features per sample: three *feature sets* (FEATURE_SETS), compared in the
report (an ablation: change one part of the input, measure the effect):
- "palm":   63 numbers, the 21 world landmarks in the hand's own coordinate
            system (palm_frame_points): position, distance, size and
            rotation of the hand do not matter, only its shape; + 5 bends.
- "camera": 63 numbers, the world landmarks relative to the wrist, divided
            by the hand size, in the camera's axes (camera_frame_points):
            how the hand is tilted still shows; + 5 bends.
- "camera_facing": "camera" + palm facing (front/back of the hand). The
            first models used this set.
The 5 bends are the numbers of features.py (the rule model's) divided by 100,
always in columns 63-67.

Why the sets: with "camera_facing", and with a flipped hand in the data
always having straight fingers (protocol <= 4), the MLP learned "back of
the hand to the camera = nothing bent" and the buttons died while LT/RT was
held. "palm" removes the difference between front and back by rotation,
"camera" only removes the facing input; protocol 5 adds bent fingers on
flipped hands. Which set is best is measured (scripts/compare_features.py).
The measured palm side is always kept in SessionData.facing, for the
controller and the metrics.

A saved model knows its feature set (numpy_net stores the names), so the
live program always computes the features the model was trained on.

The live pipeline computes the same features through the same functions:
if training and live used two different implementations, a model could be
good on paper and wrong in the game ("training-serving skew").

Rows of a session stay in frame order, so a sequence model can cut windows
of consecutive frames from them (see windows()).
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from gamepad.features import Finger, HandFeatures, compute_features
from gamepad.recording.protocol import SIDES

FINGERS = list(Finger)  # thumb, index, middle, ring, pinky: column order of y
_BENDS = [f"bend_{f.value}" for f in FINGERS]
# Column names of every feature set. "h" = hand coordinates, "p" = camera
# coordinates (so a model of one set never loads silently with another).
FEATURE_SETS = {
    "palm": [f"h{i}_{axis}" for i in range(21) for axis in "xyz"] + _BENDS,
    "camera": [f"p{i}_{axis}" for i in range(21) for axis in "xyz"] + _BENDS,
    "camera_facing": [f"p{i}_{axis}" for i in range(21) for axis in "xyz"] + _BENDS + ["facing"],
}
DEFAULT_FEATURES = "palm"
FEATURE_NAMES = FEATURE_SETS[DEFAULT_FEATURES]
BEND_COLS = list(range(63, 68))  # the five bends, the same columns in every set
INDEX_MCP, MIDDLE_MCP, PINKY_MCP = 5, 9, 17


def feature_set_of(names: list[str]) -> str:
    """Which feature set these column names are (ValueError if none)."""
    for name, columns in FEATURE_SETS.items():
        if list(names) == columns:
            return name
    raise ValueError("unknown feature columns; train the model again")


def camera_frame_points(world: np.ndarray, side: str) -> np.ndarray:
    """(21, 3) world landmarks -> 63 numbers: relative to the wrist, in hand
    sizes, in the camera's axes; left hand mirrored to look like a right one."""
    rel = world - world[0]
    rel = rel / (np.linalg.norm(rel[MIDDLE_MCP]) + 1e-9)
    if side == "L":
        rel = rel * np.array([-1.0, 1.0, 1.0])
    return rel.reshape(-1)


def palm_frame_points(world: np.ndarray, side: str) -> np.ndarray:
    """(21, 3) world landmarks -> 63 numbers in the hand's own coordinates.

    The left hand is first mirrored to look like a right one. Then three
    axes are built from the palm itself:
      y: wrist -> middle knuckle (along the hand),
      x: pinky knuckle -> index knuckle, made perpendicular to y (across the palm),
      z: perpendicular to both (out of the palm, the side fingers bend away from).
    Every point is written in these axes, relative to the wrist and divided
    by the hand size (wrist -> middle knuckle). This is a *rotation* to a
    canonical pose: however the hand is turned to the camera, palm or back,
    upright or tilted, the same hand shape gives the same numbers."""
    rel = world - world[0]
    if side == "L":
        rel = rel * np.array([-1.0, 1.0, 1.0])
    size = np.linalg.norm(rel[MIDDLE_MCP]) + 1e-9
    y = rel[MIDDLE_MCP] / size
    across = rel[INDEX_MCP] - rel[PINKY_MCP]
    x = across - (across @ y) * y           # remove the part along y (Gram-Schmidt)
    x = x / (np.linalg.norm(x) + 1e-9)
    z = np.cross(x, y)
    rotation = np.stack([x, y, z])          # rows = the new axes
    return (rel @ rotation.T / size).reshape(-1)


shape_features = palm_frame_points  # the name used before there were feature sets


def model_vector(feat: HandFeatures, world: np.ndarray,
                 features: str = DEFAULT_FEATURES) -> np.ndarray:
    """All model features of one hand in one frame (len(FEATURE_SETS[features])
    numbers), from its HandFeatures and world landmarks. Used for training
    and live (models/mlp.py), so both see exactly the same numbers."""
    bends = [feat.bend[f] / 100.0 for f in FINGERS]
    if features == "palm":
        return np.concatenate([palm_frame_points(world, feat.side), bends])
    points = camera_frame_points(world, feat.side)
    if features == "camera":
        return np.concatenate([points, bends])
    if features == "camera_facing":
        return np.concatenate([points, bends, [feat.palm_facing]])
    raise ValueError(f"unknown feature set {features!r}, use one of {sorted(FEATURE_SETS)}")


def hand_vector(image: np.ndarray, world: np.ndarray, side: str, mirrored: bool,
                size: tuple[int, int], features: str = DEFAULT_FEATURES) -> np.ndarray:
    """model_vector() straight from the landmarks of one hand."""
    return model_vector(compute_features(image, world, side, mirrored, size), world, features)




@dataclass
class SessionData:
    """One session, one row per (frame, hand) where the hand was seen."""

    folder: Path
    participant: str
    session: str
    condition: str
    protocol_version: int
    X: np.ndarray          # (M, F) features
    y: np.ndarray          # (M, 5) target: finger bent (thumb..pinky)
    flip: np.ndarray       # (M,) target: back of the hand to the camera
    facing: np.ndarray     # (M,) measured palm side (features.palm_facing), for the controller
    side: np.ndarray       # (M,) "L" / "R"
    frame: np.ndarray      # (M,) frame index in the session
    t: np.ndarray          # (M,) seconds since the session start
    phase: np.ndarray      # (M,) intro / hold / transition
    kind: np.ndarray       # (M,) block: neutral, single, combo, fist, ...
    move: np.ndarray       # (M,) hands moving around the guide rings
    n_frames: int = 0      # frames in the session, also those where no hand was seen
    features: str = DEFAULT_FEATURES  # feature set of X

    @property
    def hold(self) -> np.ndarray:
        """Rows whose label can be trusted (used for training and metrics)."""
        return self.phase == "hold"

    @property
    def group(self) -> str:
        return f"{self.participant}/{self.session}"


def load_session(folder: Path, features: str = DEFAULT_FEATURES) -> SessionData:
    meta = yaml.safe_load((folder / "meta.yaml").read_text(encoding="utf-8"))
    with (folder / "labels.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    with np.load(folder / "landmarks.npz") as npz:  # read each array once (npz is lazy)
        points = {k: npz[k].astype(np.float64) for k in npz.files}
    cam = meta.get("camera", {})
    size = (int(cam.get("width", 640)), int(cam.get("height", 480)))
    mirrored = bool(cam.get("mirror", True))

    cols: dict[str, list] = {k: [] for k in ("X", "y", "flip", "facing", "side", "frame", "t",
                                             "phase", "kind", "move")}
    for i, row in enumerate(rows):
        for side in SIDES:
            if row[f"{side}_visible"] != "1":
                continue
            world = points[f"{side}_world"][i]
            feat = compute_features(points[f"{side}_image"][i], world, side, mirrored, size)
            cols["X"].append(model_vector(feat, world, features))
            cols["facing"].append(feat.palm_facing)
            cols["y"].append([int(row[f"{side}_{f.value}"]) for f in FINGERS])
            cols["flip"].append(int(row[f"{side}_flip"]))
            cols["side"].append(side)
            cols["frame"].append(i)
            cols["t"].append(float(points["t"][i]))
            cols["phase"].append(row["phase"])
            cols["kind"].append(row["kind"])
            cols["move"].append(int(row["move"]))
    n_feat = len(FEATURE_SETS[features])
    return SessionData(
        folder=folder, participant=str(meta["participant"]), session=folder.name,
        condition=str(meta.get("condition", "")),
        protocol_version=int(meta.get("protocol_version", 0)),
        X=np.array(cols["X"], dtype=np.float32).reshape(-1, n_feat),
        y=np.array(cols["y"], dtype=np.int8).reshape(-1, len(FINGERS)),
        flip=np.array(cols["flip"], dtype=np.int8),
        facing=np.array(cols["facing"], dtype=np.float32),
        side=np.array(cols["side"]), frame=np.array(cols["frame"], dtype=np.int32),
        t=np.array(cols["t"]), phase=np.array(cols["phase"]), kind=np.array(cols["kind"]),
        move=np.array(cols["move"], dtype=np.int8),
        n_frames=len(rows), features=features,
    )


def load_all(root: Path, min_protocol: int = 3,
             features: str = DEFAULT_FEATURES) -> list[SessionData]:
    """Every session under root (P??/S??_*/), skipping protocols older than
    min_protocol (versions 1 and 2 were too fast to follow) and aborted ones."""
    sessions = []
    for meta_file in sorted(root.glob("P[0-9][0-9]/S[0-9][0-9]_*/meta.yaml")):
        meta = yaml.safe_load(meta_file.read_text(encoding="utf-8"))
        if meta.get("aborted") or int(meta.get("protocol_version", 0)) < min_protocol:
            continue
        sessions.append(load_session(meta_file.parent, features))
    return sessions


def windows(s: SessionData, side: str, length: int) -> tuple[np.ndarray, np.ndarray]:
    """Causal windows for a sequence model: for every row of this hand that
    has `length - 1` rows of the same hand right before it, the features of
    those `length` rows (oldest first). Returns (windows (K, length, F),
    index of the last row of each window in the session arrays).

    "Causal" = only the past and the present frame, never the future: live,
    the future frames do not exist yet. A window is not cut across a frame
    where the hand was lost, so it never glues two separate moments together.
    """
    rows = np.flatnonzero(s.side == side)
    if len(rows) < length:
        return np.empty((0, length, s.X.shape[1]), np.float32), np.empty(0, np.int64)
    frames = s.frame[rows]
    # Window ending at position k is valid when its frames are consecutive.
    ends = [k for k in range(length - 1, len(rows))
            if frames[k] - frames[k - length + 1] == length - 1]
    if not ends:
        return np.empty((0, length, s.X.shape[1]), np.float32), np.empty(0, np.int64)
    ends = np.array(ends)
    idx = rows[ends[:, None] - np.arange(length - 1, -1, -1)[None, :]]
    return s.X[idx], rows[ends]


def sub_session(s: SessionData, frame_lo: int, frame_hi: int, tag: str = "") -> SessionData:
    """Frames [frame_lo, frame_hi) of a session as a session of its own
    (frame numbers start again at 0), for splits inside one recording."""
    keep = (s.frame >= frame_lo) & (s.frame < frame_hi)
    return SessionData(
        folder=s.folder, participant=s.participant, session=s.session + tag,
        condition=s.condition, protocol_version=s.protocol_version,
        X=s.X[keep], y=s.y[keep], flip=s.flip[keep], facing=s.facing[keep], side=s.side[keep],
        frame=s.frame[keep] - frame_lo, t=s.t[keep], phase=s.phase[keep], kind=s.kind[keep],
        move=s.move[keep], n_frames=frame_hi - frame_lo, features=s.features)


def chunk_split(sessions: list[SessionData], chunk_s: float = 30.0
                ) -> tuple[list[SessionData], list[SessionData]]:
    """Development split while there are too few sessions for an honest one:
    every session is cut into chunks of `chunk_s` seconds, even chunks go to
    training and odd ones to testing.

    Whole chunks, not random frames: neighbouring frames are almost the same
    picture, so a random frame split would put near copies of the test
    frames into training and inflate the scores (data leakage). With chunks
    only the few frames at the chunk borders are neighbours. Each chunk is
    still a mix of poses, so train and test see the same kinds of poses.
    The real split is by session or, with several people, by person."""
    train, test = [], []
    for s in sessions:
        fps = (len(np.unique(s.frame)) - 1) / max(s.t.max() - s.t.min(), 1e-9)
        step = max(int(round(chunk_s * fps)), 1)
        n = s.n_frames or int(s.frame.max()) + 1
        for k, lo in enumerate(range(0, n, step)):
            part = sub_session(s, lo, min(lo + step, n), tag=f"#{k}")
            if len(part.X):
                (train if k % 2 == 0 else test).append(part)
    return train, test


def padded_windows(s: SessionData, length: int) -> np.ndarray:
    """A causal window for *every* row: (M, length, F), oldest frame first,
    the row's own frame last.

    Unlike windows(), rows with too little history are kept: the missing
    past is filled by repeating the oldest frame of the hand's current run
    (since it was last lost). A model must answer on every frame, also just
    after the hand appeared, and the live program fills its buffer the same
    way, so training and live see the same kind of windows."""
    idx = np.zeros((len(s.X), length), np.int64)
    for side in SIDES:
        rows = np.flatnonzero(s.side == side)
        if len(rows) == 0:
            continue
        frames = s.frame[rows]
        # Position where the current run of consecutive frames started.
        breaks = np.r_[True, np.diff(frames) != 1]
        run_start = np.maximum.accumulate(np.where(breaks, np.arange(len(rows)), 0))
        pos = np.arange(len(rows))
        back = np.arange(length - 1, -1, -1)  # oldest first
        src = np.maximum(pos[:, None] - back[None, :], run_start[:, None])
        idx[rows] = rows[src]
    return s.X[idx]

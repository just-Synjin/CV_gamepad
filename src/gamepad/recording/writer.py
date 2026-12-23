"""Saves one recording session to its own folder.

    <recordings_dir>/<participant>/<session>/
      landmarks.npz   t (N,), L_image, L_world, R_image, R_world (N, 21, 3);
                      NaN where that hand was not seen in the frame
      labels.csv      one row per frame: time, phase, segment, target flags
      meta.yaml       who, conditions, camera, seed, versions, frame count
      hand_L.mp4      128x128 crop around each hand, one video frame per
      hand_R.mp4      camera frame (black when the hand was not seen), so
                      row i of labels.csv = frame i of the videos
      calibration.yaml  copy of the participant's calibration, if there is one

Row i of every file is the same camera frame: this alignment is what lets
the per-frame models, the sequence models and the CNN train on the same data.

Only hand crops are kept, never the full frame: enough for a CNN, much less
personal data. A face right behind the hand can still get into a crop, so
the videos must not be published. --no-images in record_dataset.py turns
them off completely.
"""

from __future__ import annotations

import csv
import platform
import shutil
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import yaml

from gamepad.features import Finger
from gamepad.recording.protocol import SIDES, Protocol
from gamepad.tracking import TrackedFrame

CROP_SIZE = 128
CROP_PAD = 1.4         # square side = 1.4 x the larger side of the landmark box
MIN_CROP_PX = 40
VIDEO_FPS = 30.0       # nominal; true times are in landmarks.npz "t"
LABEL_FIELDS = (["frame", "t", "phase", "segment", "kind"]
                + [f"{s}_{f.value}" for s in SIDES for f in Finger]
                + [f"{s}_flip" for s in SIDES] + ["move"]
                + [f"{s}_visible" for s in SIDES])


def crop_hand(image: np.ndarray, image_points: np.ndarray, size: int = CROP_SIZE) -> np.ndarray:
    """Square crop around the landmarks, scaled to size x size.

    warpAffine maps the square straight to the output, and parts of the
    square outside the frame (hand at the edge) simply become black, so no
    special cases for borders are needed."""
    h, w = image.shape[:2]
    xs, ys = image_points[:, 0] * w, image_points[:, 1] * h
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    side = max(xs.max() - xs.min(), ys.max() - ys.min(), MIN_CROP_PX / CROP_PAD) * CROP_PAD
    scale = size / side
    # Output pixel = scale * (input pixel - top-left corner of the square).
    m = np.array([[scale, 0, -scale * (cx - side / 2)],
                  [0, scale, -scale * (cy - side / 2)]], dtype=np.float64)
    return cv2.warpAffine(image, m, (size, size), flags=cv2.INTER_AREA,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def next_session_dir(recordings_dir: Path, participant: str, condition: str) -> Path:
    """<participant>/S01_<condition>, S02_..., never overwriting an old session."""
    base = recordings_dir / participant
    taken = [int(p.name[1:3]) for p in base.glob("S[0-9][0-9]_*")] if base.exists() else []
    return base / f"S{max(taken, default=0) + 1:02d}_{condition}"


class SessionWriter:
    def __init__(self, folder: Path, protocol: Protocol, meta: dict, save_images: bool = True) -> None:
        self.folder = folder
        self.protocol = protocol
        self.meta = dict(meta)
        self.save_images = save_images
        folder.mkdir(parents=True, exist_ok=False)  # exist_ok=False: never write into an old session
        self._t: list[float] = []
        self._points = {f"{s}_{kind}": [] for s in SIDES for kind in ("image", "world")}
        self._labels: list[dict] = []
        self._videos: dict[str, cv2.VideoWriter] = {}
        if save_images:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            for side in SIDES:
                path = folder / f"hand_{side}.mp4"
                video = cv2.VideoWriter(str(path), fourcc, VIDEO_FPS, (CROP_SIZE, CROP_SIZE))
                if not video.isOpened():
                    raise RuntimeError(f"Cannot write video {path}; try --no-images")
                self._videos[side] = video
        self._black = np.zeros((CROP_SIZE, CROP_SIZE, 3), np.uint8)

    @property
    def frames(self) -> int:
        return len(self._t)

    def add(self, tf: TrackedFrame, t: float) -> None:
        """One camera frame; t = seconds since the session started.
        tf.image must be the clean frame, without anything drawn on it."""
        i = self.protocol.index_at(t)
        seg = self.protocol.segments[i] if i is not None else None
        nan = np.full((21, 3), np.nan)
        for side in SIDES:
            hand = tf.hands.get(side)
            self._points[f"{side}_image"].append(nan if hand is None else hand.image_points)
            self._points[f"{side}_world"].append(nan if hand is None else hand.world_points)
            if self.save_images:
                crop = self._black if hand is None else crop_hand(tf.image, hand.image_points)
                self._videos[side].write(crop)

        row = {"frame": self.frames, "t": round(t, 4), "phase": self.protocol.phase_at(t),
               "segment": "" if i is None else i, "kind": "" if seg is None else seg.kind}
        target = seg.target if seg is not None else None
        for side in SIDES:
            for finger in Finger:
                row[f"{side}_{finger.value}"] = int(target is not None and (side, finger) in target.bent)
            row[f"{side}_flip"] = int(target is not None and side in target.flipped)
            row[f"{side}_visible"] = int(side in tf.hands)
        row["move"] = int(target is not None and target.move)
        self._labels.append(row)
        self._t.append(t)

    def close(self, aborted: bool, calibration_file: Path | None = None) -> None:
        for video in self._videos.values():
            video.release()
        # float32: MediaPipe is not precise beyond ~1e-4 anyway, and the file is half the size.
        np.savez_compressed(self.folder / "landmarks.npz", t=np.array(self._t),
                            **{k: np.array(v, dtype=np.float32).reshape(-1, 21, 3)
                               for k, v in self._points.items()})
        with (self.folder / "labels.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=LABEL_FIELDS)
            writer.writeheader()
            writer.writerows(self._labels)
        if calibration_file is not None and calibration_file.exists():
            shutil.copyfile(calibration_file, self.folder / "calibration.yaml")
        duration = self._t[-1] if self._t else 0.0
        self.meta.update({
            "frames": self.frames,
            "duration_s": round(duration, 2),
            "fps": round(self.frames / duration, 2) if duration > 0 else 0.0,
            "aborted": aborted,
            "images": self.save_images,
            "crop_size": CROP_SIZE if self.save_images else None,
            "seed": self.protocol.seed,
            "protocol_version": self.protocol.version,
            "protocol_mode": self.protocol.mode,
            "platform": f"{platform.system()} {platform.release()}",
            "saved": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        })
        with (self.folder / "meta.yaml").open("w", encoding="utf-8") as f:
            yaml.safe_dump(self.meta, f, sort_keys=False, allow_unicode=True)

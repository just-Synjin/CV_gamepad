"""Camera and MediaPipe hand tracking helpers shared by all scripts."""

import platform
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from gamepad.config import resolve_path

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)


def open_camera(cam_cfg: dict) -> cv2.VideoCapture:
    # MSMF is the fast backend on Windows (29 FPS vs 15 FPS with DirectShow).
    backend = cv2.CAP_MSMF if platform.system() == "Windows" else cv2.CAP_ANY
    cap = cv2.VideoCapture(cam_cfg["index"], backend)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cam_cfg["width"])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cam_cfg["height"])
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera {cam_cfg['index']}")
    return cap


def create_landmarker(model_path: Path, ht_cfg: dict) -> vision.HandLandmarker:
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}\nDownload it from {MODEL_URL}")
    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        # VIDEO mode: synchronous call per frame, MediaPipe tracks the hand
        # between frames instead of searching the whole image every time.
        running_mode=vision.RunningMode.VIDEO,
        num_hands=ht_cfg["num_hands"],
        min_hand_detection_confidence=ht_cfg["min_detection_confidence"],
        min_hand_presence_confidence=ht_cfg["min_presence_confidence"],
        min_tracking_confidence=ht_cfg["min_tracking_confidence"],
    )
    return vision.HandLandmarker.create_from_options(options)


def image_size(frame: np.ndarray) -> tuple[int, int]:
    """(width, height) of an OpenCV frame (its shape is height, width, channels)."""
    return frame.shape[1], frame.shape[0]


def to_array(landmarks) -> np.ndarray:
    """MediaPipe landmark list -> numpy array of shape (21, 3)."""
    return np.array([(p.x, p.y, p.z) for p in landmarks], dtype=np.float64)


def side_labels(hands: list, mirrored: bool) -> list[str]:
    """Label hands by position in the image. MediaPipe's own handedness label
    comes from the hand's shape and can swap when a hand is flipped (the back
    of a left hand looks like the palm of a right one), so it is not used.

    In a mirrored image the player's left hand is on the left of the screen;
    in a plain camera image it is on the right. With two hands, the one
    further left on screen gets that side; a single hand is labelled by the
    half of the image it is in.
    """
    if not hands:
        return []
    left_on_screen, right_on_screen = ("L", "R") if mirrored else ("R", "L")
    if len(hands) == 1:
        return [left_on_screen if hands[0][0].x < 0.5 else right_on_screen]
    order = sorted(range(len(hands)), key=lambda i: hands[i][0].x)  # by wrist x
    labels = [""] * len(hands)
    labels[order[0]], labels[order[-1]] = left_on_screen, right_on_screen
    return labels


@dataclass(frozen=True)
class TrackedHand:
    side: str                 # "L" or "R"
    landmarks: list           # MediaPipe landmarks, kept for drawing
    image_points: np.ndarray  # (21, 3) normalised image coordinates
    world_points: np.ndarray  # (21, 3) metric 3D coordinates


@dataclass(frozen=True)
class TrackedFrame:
    image: np.ndarray             # BGR frame, already mirrored if configured
    timestamp: float              # time.perf_counter() when the frame was read
    hands: dict[str, TrackedHand]  # by side: {"L": ..., "R": ...}


class HandTracker:
    """Camera + MediaPipe in one object. Use as a context manager:

        with HandTracker(cfg) as tracker:
            while (tf := tracker.read()) is not None:
                ...
    """

    def __init__(self, cfg: dict) -> None:
        self.mirrored: bool = cfg["camera"]["mirror"]
        self._cap = open_camera(cfg["camera"])
        try:
            self._landmarker = create_landmarker(
                resolve_path(cfg["paths"]["hand_model"]), cfg["hand_tracking"])
        except Exception:
            self._cap.release()  # do not leave the camera open on failure
            raise
        self._start = time.perf_counter()

    def read(self) -> TrackedFrame | None:
        """Next frame with tracked hands, or None if the camera stopped."""
        ok, frame = self._cap.read()
        if not ok:
            return None
        timestamp = time.perf_counter()
        if self.mirrored:
            frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)  # OpenCV is BGR, MediaPipe wants RGB
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(image, int((timestamp - self._start) * 1000))

        hands = {}
        sides = side_labels(result.hand_landmarks, self.mirrored)
        for lms, world, side in zip(result.hand_landmarks, result.hand_world_landmarks, sides):
            if side:  # a third hand in the image gets no side: ignore it
                hands[side] = TrackedHand(side, lms, to_array(lms), to_array(world))
        return TrackedFrame(frame, timestamp, hands)

    def close(self) -> None:
        self._landmarker.close()
        self._cap.release()

    def __enter__(self) -> "HandTracker":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

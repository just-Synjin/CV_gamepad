"""Camera and MediaPipe hand tracking helpers shared by all scripts."""

import platform
from pathlib import Path

import cv2
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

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


def to_array(landmarks) -> np.ndarray:
    """MediaPipe landmark list -> numpy array of shape (21, 3)."""
    return np.array([(p.x, p.y, p.z) for p in landmarks], dtype=np.float64)


def side_labels(hands: list) -> list[str]:
    """Label hands by position in the (mirrored) image: the hand further left
    on screen is the player's left hand. MediaPipe's own handedness label can
    swap when a hand is flipped, so it is not used."""
    if not hands:
        return []
    if len(hands) == 1:
        return ["L" if hands[0][0].x < 0.5 else "R"]
    order = sorted(range(len(hands)), key=lambda i: hands[i][0].x)
    labels = [""] * len(hands)
    labels[order[0]], labels[order[-1]] = "L", "R"
    return labels

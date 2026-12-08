"""Drawing helpers for the debug windows."""

import cv2
from mediapipe.tasks.python import vision

from gamepad.tracking import TrackedHand

# OpenCV colours are BGR.
GREEN = (0, 220, 0)
YELLOW = (0, 255, 255)
WHITE = (230, 230, 230)
GRAY = (120, 120, 120)
RED = (60, 60, 255)
BLACK = (0, 0, 0)


def draw_hand(frame, hand: TrackedHand) -> None:
    vision.drawing_utils.draw_landmarks(
        frame, hand.landmarks, vision.HandLandmarksConnections.HAND_CONNECTIONS)


def put_text(frame, text: str, org: tuple[int, int], scale: float = 0.5,
             color=WHITE, thickness: int = 1) -> None:
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness)


def put_banner(frame, text: str, color=WHITE, y: int = 30) -> None:
    """Text on a dark strip across the frame, readable on any background."""
    cv2.rectangle(frame, (0, y - 24), (frame.shape[1], y + 10), BLACK, -1)
    put_text(frame, text, (10, y), 0.7, color, 2)

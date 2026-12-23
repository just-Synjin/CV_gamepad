"""Drawing helpers for the debug windows."""

import cv2
import numpy as np
from mediapipe.tasks.python import vision

from gamepad.control import HandView, RingView
from gamepad.features import Finger, HandFeatures
from gamepad.messages import Stick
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


# --- Panels of the live rule view (run.py) ---------------

SIDE_W = 250  # width of each side bar of the canvas, pixels
BAR_W = 100   # width of one finger bar


def draw_hand_panel(canvas, x0: int, side: str, feat: HandFeatures | None,
                    scores: dict[Finger, float], hand: HandView, ring: RingView,
                    stick: Stick, rules_cfg: dict) -> None:
    """One hand's side panel: a bar per finger (score 0..1) with the press
    (red) and release (yellow) thresholds, palm side, trigger and stick."""
    y = 30
    put_text(canvas, f"{side} hand", (x0, y), 0.7, YELLOW, 2)
    if feat is None:
        put_text(canvas, "not visible", (x0, y + 30), 0.5, GRAY, 1)
        return
    if not scores:
        put_text(canvas, "not calibrated", (x0, y + 30), 0.5, RED, 1)
        return
    press_x = x0 + 110 + int(rules_cfg["press_at"] * BAR_W)
    release_x = x0 + 110 + int(rules_cfg["release_at"] * BAR_W)
    y += 10
    for finger in Finger:
        y += 24
        on = hand.finger_on[finger]
        put_text(canvas, f"{finger.value:<6} {hand.finger_buttons[finger].value}", (x0, y), 0.42,
                 GREEN if on else WHITE, 1)
        bar = int(scores[finger] * BAR_W)
        cv2.rectangle(canvas, (x0 + 110, y - 10), (x0 + 110 + bar, y), GREEN if on else GRAY, -1)
        cv2.rectangle(canvas, (x0 + 110, y - 10), (x0 + 110 + BAR_W, y), WHITE, 1)
        cv2.line(canvas, (press_x, y - 13), (press_x, y + 3), RED, 2)
        cv2.line(canvas, (release_x, y - 13), (release_x, y + 3), YELLOW, 1)
    y += 32
    status = "EDGE (frozen)" if hand.edge_on else ("back" if feat.palm_facing < 0 else "palm")
    put_text(canvas, f"facing {feat.palm_facing:+.2f} {status}", (x0, y), 0.45,
             YELLOW if hand.edge_on else WHITE, 1)
    y += 24
    put_text(canvas, f"{hand.flip_button.value}: {'ON' if hand.flip_on else 'off'}", (x0, y), 0.5,
             GREEN if hand.flip_on else GRAY, 2 if hand.flip_on else 1)
    if hand.shape_button is not None:
        put_text(canvas, hand.shape_button.value, (x0 + 110, y), 0.6, GREEN, 2)
    y += 30
    if ring.center is None:
        put_text(canvas, f"stick: hold still {ring.place_progress:4.0%}", (x0, y), 0.5, YELLOW, 1)
    else:
        put_text(canvas, f"stick ({stick[0]:+.2f}, {stick[1]:+.2f})", (x0, y), 0.5, WHITE, 1)


def draw_ring(frame, ring: RingView, stick: Stick) -> None:
    """Stick ring on the camera image. Before it is placed: an arc around
    the palm that fills up while the hand is held still. After: outer circle
    = full deflection, inner circle = dead zone, green line = the stick."""
    if ring.center is None:
        if ring.filtered_palm is not None:
            px, py = (int(c) for c in ring.filtered_palm)
            cv2.circle(frame, (px, py), 30, GRAY, 1)
            cv2.ellipse(frame, (px, py), (30, 30), -90, 0, 360 * ring.place_progress, YELLOW, 4)
        return
    cx, cy = (int(c) for c in ring.center)
    r = int(ring.radius)
    cv2.circle(frame, (cx, cy), r, WHITE, 1)
    cv2.circle(frame, (cx, cy), int(r * ring.dead_zone), GRAY, 1)
    if ring.filtered_palm is not None:
        px, py = (int(c) for c in ring.filtered_palm)
        cv2.circle(frame, (px, py), 6, YELLOW, -1)
    end = (int(cx + stick[0] * r), int(cy - stick[1] * r))  # stick y is up, image y is down
    cv2.line(frame, (cx, cy), end, GREEN, 3)


def compose_canvas(frame: np.ndarray) -> np.ndarray:
    """[left panel | camera image | right panel], panels black."""
    h, w = frame.shape[:2]
    canvas = np.zeros((h, w + 2 * SIDE_W, 3), dtype=np.uint8)
    canvas[:, SIDE_W:SIDE_W + w] = frame
    return canvas

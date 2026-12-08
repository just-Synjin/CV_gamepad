"""Hand features computed from MediaPipe's 21 landmarks.

Landmark indices (MediaPipe hand model):
    0 wrist
    thumb   1 CMC   2 MCP   3 IP    4 tip
    index   5 MCP   6 PIP   7 DIP   8 tip
    middle  9 MCP  10 PIP  11 DIP  12 tip
    ring   13 MCP  14 PIP  15 DIP  16 tip
    pinky  17 MCP  18 PIP  19 DIP  20 tip
(MCP = knuckle where the finger meets the palm, PIP/DIP = middle and top
finger joints, IP = the thumb's only finger joint.)
"""

from dataclasses import dataclass
from enum import StrEnum

import numpy as np

# Bump when the meaning of a feature changes: calibrations made with an
# older version are then refused instead of silently giving wrong buttons.
FEATURE_VERSION = 3

WRIST = 0
THUMB_TIP = 4
INDEX_MCP = 5
PINKY_MCP = 17
# Base knuckles: they barely move when fingers bend, so they give a stable
# palm position for the stick.
PALM_POINTS = [0, 5, 9, 13, 17]


class Finger(StrEnum):
    THUMB = "thumb"
    INDEX = "index"
    MIDDLE = "middle"
    RING = "ring"
    PINKY = "pinky"


# Chain of points from the wrist to the fingertip. The thumb is not here:
# it folds by rotating at its base, which joint angles barely show.
FINGER_CHAINS = {
    Finger.INDEX: [0, 5, 6, 7, 8],
    Finger.MIDDLE: [0, 9, 10, 11, 12],
    Finger.RING: [0, 13, 14, 15, 16],
    Finger.PINKY: [0, 17, 18, 19, 20],
}


@dataclass(frozen=True)
class HandFeatures:
    side: str                         # "L" or "R", by position in the image
    # Grows as the finger bends. Index..pinky: sum of joint angles in degrees.
    # Thumb: fold across the palm (see thumb_fold), roughly comparable scale.
    bend: dict[Finger, float]
    palm_center: tuple[float, float]  # pixels, x right, y down
    palm_facing: float                # > 0 palm to the camera, < 0 back of the hand, ~0 edge-on
    scale: float                      # wrist -> middle knuckle distance, pixels


def _angle_deg(u: np.ndarray, v: np.ndarray) -> float:
    """Angle between two vectors in degrees (0 = same direction)."""
    cos = np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9)
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


def finger_bend(points: np.ndarray, chain: list[int]) -> float:
    """Sum of the bend angles at every joint of the chain.

    Each bone is a vector from one point to the next. At a joint, the bend
    is the angle between the bone before and the bone after it: 0 when the
    finger is straight. The wrist->knuckle bone is included so a bend at the
    knuckle counts too. Distances do not matter, only directions, so the
    value does not depend on hand size or distance to the camera.
    """
    bones = np.diff(points[chain], axis=0)  # vectors between consecutive points
    return sum(_angle_deg(bones[i], bones[i + 1]) for i in range(len(bones) - 1))


def thumb_fold(points: np.ndarray) -> float:
    """How far the thumb is folded across the palm.

    Distance from the thumb tip to the little finger's knuckle, divided by
    the palm width (index knuckle to little finger knuckle), so hand size
    and distance to the camera do not matter. Folded across the palm the tip
    is near the little finger's knuckle (small distance); relaxed or spread
    it is far away.

    Returned as 100 * (1 - distance / palm width): grows when the thumb
    folds, like the other fingers' bend, and 0 means "one palm width away".
    """
    palm_width = np.linalg.norm(points[INDEX_MCP] - points[PINKY_MCP])
    distance = np.linalg.norm(points[THUMB_TIP] - points[PINKY_MCP])
    return float(100.0 * (1.0 - distance / (palm_width + 1e-9)))


def palm_facing(image_points: np.ndarray, side: str, mirrored: bool) -> float:
    """Which side of the palm looks at the camera.

    Cross product of wrist->index knuckle and wrist->pinky knuckle in the
    image: its sign says whether the index knuckle is to the left or to the
    right of the pinky knuckle. Dividing by both lengths gives the sine of
    the angle between them, a value in [-1, 1] close to 0 when the hand is
    edge-on.

    The same palm gives opposite signs for the left and the right hand (they
    are mirror images), and mirroring the frame flips it once more, so the
    sign is corrected for both.
    """
    a = image_points[5, :2] - image_points[WRIST, :2]
    b = image_points[17, :2] - image_points[WRIST, :2]
    cross = a[0] * b[1] - a[1] * b[0]
    sine = cross / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)
    sign = (1 if side == "R" else -1) * (1 if mirrored else -1)
    return float(sine * sign)


def compute_features(image_points: np.ndarray, world_points: np.ndarray,
                     side: str, mirrored: bool, image_size: tuple[int, int]) -> HandFeatures:
    """image_points: (21, 3) normalised image coordinates (where the hand is).
    world_points: (21, 3) metric 3D coordinates (true hand shape), used for
    angles because a 2D projection shrinks angles when the hand is tilted.
    image_size: (width, height) of the frame in pixels.

    MediaPipe divides x by the frame width and y by the height. The frame is
    not square (640x480), so 0.1 in x and 0.1 in y are different distances;
    converting to pixels makes distances the same in every direction."""
    width, height = image_size
    px = image_points[:, :2] * (width, height)
    bend = {Finger.THUMB: thumb_fold(world_points)}
    bend |= {finger: finger_bend(world_points, chain) for finger, chain in FINGER_CHAINS.items()}
    cx, cy = px[PALM_POINTS].mean(axis=0)
    scale = float(np.linalg.norm(px[9] - px[WRIST]))
    return HandFeatures(
        side=side,
        bend=bend,
        palm_center=(float(cx), float(cy)),
        palm_facing=palm_facing(px, side, mirrored),
        scale=scale,
    )

"""Live view of hand features: finger bend angles and palm side.

Use it to see real values on your own hands before choosing thresholds for
the rule baseline. Each hand gets a panel (left hand top-left, right hand
top-right) with a bar per finger and the palm-facing value.

Run:  uv run python scripts/features_demo.py [--config config.yaml]
Keys: s saves the current frame to data/screenshots/, q or Esc quits.
"""

import argparse
import time
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks.python import vision

from gamepad.config import DEFAULT_CONFIG, REPO_ROOT, load_config, resolve_path
from gamepad.features import Finger, HandFeatures, compute_features
from gamepad.tracking import create_landmarker, image_size, open_camera, side_labels, to_array

SCREENSHOT_DIR = REPO_ROOT / "data" / "screenshots"  # data/ is ignored by git
BAR_MAX_DEG = 270  # bar length scale; a fully bent finger is roughly 180-250 deg
GREEN, YELLOW, WHITE, RED = (0, 220, 0), (0, 255, 255), (230, 230, 230), (60, 60, 255)


def draw_panel(frame, feat: HandFeatures) -> None:
    w = frame.shape[1]
    x0 = 10 if feat.side == "L" else w - 230
    y = 50
    cv2.rectangle(frame, (x0 - 5, y - 20), (x0 + 220, y + 150), (0, 0, 0), -1)
    cv2.putText(frame, f"{feat.side} hand", (x0, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, YELLOW, 2)
    for finger in Finger:
        y += 22
        deg = feat.bend[finger]
        cv2.putText(frame, f"{finger:<6} {deg:5.0f}", (x0, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, WHITE, 1)
        bar = int(min(deg, BAR_MAX_DEG) / BAR_MAX_DEG * 100)
        cv2.rectangle(frame, (x0 + 110, y - 10), (x0 + 110 + bar, y), GREEN, -1)
        cv2.rectangle(frame, (x0 + 110, y - 10), (x0 + 210, y), WHITE, 1)
    y += 26
    facing = feat.palm_facing
    text = "palm" if facing > 0 else "back"
    cv2.putText(frame, f"facing {facing:+.2f} {text}", (x0, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, GREEN if facing > 0 else RED, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    cfg = load_config(args.config)
    mirrored = cfg["camera"]["mirror"]

    cap = open_camera(cfg["camera"])
    landmarker = create_landmarker(resolve_path(cfg["paths"]["hand_model"]), cfg["hand_tracking"])
    start = time.perf_counter()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Camera returned no frame, stopping.")
                break
            if mirrored:
                frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = landmarker.detect_for_video(image, int((time.perf_counter() - start) * 1000))

            hands = result.hand_landmarks
            for lms, world, side in zip(hands, result.hand_world_landmarks, side_labels(hands, mirrored)):
                if not side:  # a third hand in the image: ignore
                    continue
                vision.drawing_utils.draw_landmarks(
                    frame, lms, vision.HandLandmarksConnections.HAND_CONNECTIONS)
                feat = compute_features(to_array(lms), to_array(world), side, mirrored,
                                        image_size(frame))
                cx, cy = feat.palm_center
                cv2.circle(frame, (int(cx), int(cy)), 8, YELLOW, -1)  # stick point
                draw_panel(frame, feat)

            cv2.imshow("Hand features (q to quit, s to save)", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("s"):
                SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)
                path = SCREENSHOT_DIR / f"features_{time.strftime('%Y%m%d_%H%M%S')}.png"
                cv2.imwrite(str(path), frame)
                print(f"Saved {path}")
    finally:
        landmarker.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

"""Smoke test: live webcam hand tracking with MediaPipe HandLandmarker.

Shows the camera image with 21 landmarks per hand, a left/right label
(decided by position in the image, not by MediaPipe's handedness),
camera FPS and MediaPipe inference time.

Run:  uv run python scripts/hand_tracking_demo.py [--config config.yaml]
Quit: press q or Esc in the window.
"""

import argparse
import time
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks.python import vision

from gamepad.config import DEFAULT_CONFIG, load_config, resolve_path
from gamepad.tracking import create_landmarker, open_camera, side_labels


def draw(frame, result, fps: float, infer_ms: float, mirrored: bool) -> None:
    h, w = frame.shape[:2]
    hands = result.hand_landmarks
    for landmarks, label in zip(hands, side_labels(hands, mirrored)):
        vision.drawing_utils.draw_landmarks(
            frame,
            landmarks,
            vision.HandLandmarksConnections.HAND_CONNECTIONS,
            vision.drawing_styles.get_default_hand_landmarks_style(),
            vision.drawing_styles.get_default_hand_connections_style(),
        )
        wrist = landmarks[0]
        cv2.putText(frame, label, (int(wrist.x * w), int(wrist.y * h) + 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
    cv2.putText(frame, f"FPS {fps:5.1f}  MediaPipe {infer_ms:5.1f} ms  hands {len(hands)}",
                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    cfg = load_config(args.config)

    cap = open_camera(cfg["camera"])
    landmarker = create_landmarker(resolve_path(cfg["paths"]["hand_model"]), cfg["hand_tracking"])
    start = time.perf_counter()
    prev = start
    fps = 0.0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Camera returned no frame, stopping.")
                break
            if cfg["camera"]["mirror"]:
                frame = cv2.flip(frame, 1)

            # OpenCV gives BGR, MediaPipe expects RGB.
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = int((time.perf_counter() - start) * 1000)  # must increase

            t0 = time.perf_counter()
            result = landmarker.detect_for_video(image, timestamp_ms)
            infer_ms = (time.perf_counter() - t0) * 1000

            now = time.perf_counter()
            # Exponential moving average so the FPS number does not jump around.
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - prev, 1e-6))
            prev = now

            draw(frame, result, fps, infer_ms, cfg["camera"]["mirror"])
            cv2.imshow("Hand tracking (q to quit)", frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    finally:
        landmarker.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

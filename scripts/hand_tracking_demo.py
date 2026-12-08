"""Smoke test: live webcam hand tracking with MediaPipe HandLandmarker.

Shows the camera image with 21 landmarks per hand, a left/right label
(decided by position in the image, not by MediaPipe's handedness),
camera FPS and MediaPipe inference time.

Run:  uv run python scripts/hand_tracking_demo.py [--config config.yaml]
Quit: press q or Esc in the window.
"""

import argparse
import platform
import time
from pathlib import Path

import cv2
import mediapipe as mp
import yaml
from mediapipe.tasks.python import BaseOptions, vision

REPO_ROOT = Path(__file__).resolve().parent.parent


def load_config(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_path(p: str) -> Path:
    """Relative paths in the config are relative to the repository root."""
    path = Path(p)
    return path if path.is_absolute() else REPO_ROOT / path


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
        raise FileNotFoundError(
            f"Model not found: {model_path}\n"
            "Download it from https://storage.googleapis.com/mediapipe-models/"
            "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
        )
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


def draw(frame, result, fps: float, infer_ms: float) -> None:
    h, w = frame.shape[:2]
    hands = result.hand_landmarks
    for landmarks, label in zip(hands, side_labels(hands)):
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
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "config.yaml")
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

            draw(frame, result, fps, infer_ms)
            cv2.imshow("Hand tracking (q to quit)", frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    finally:
        landmarker.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

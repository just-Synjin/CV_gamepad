import csv

import cv2
import numpy as np
import yaml

from gamepad.recording.protocol import build_protocol
from gamepad.recording.writer import CROP_SIZE, SessionWriter, crop_hand, next_session_dir
from gamepad.tracking import TrackedFrame, TrackedHand


def fake_hand(side, x0, y0):
    pts = np.zeros((21, 3))
    pts[:, 0] = np.linspace(x0, x0 + 0.2, 21)
    pts[:, 1] = np.linspace(y0, y0 + 0.3, 21)
    return TrackedHand(side, [], pts, pts * 0.1)


def test_crop_is_square_and_hand_at_edge_does_not_crash():
    image = np.full((480, 640, 3), 200, np.uint8)
    assert crop_hand(image, fake_hand("L", 0.3, 0.3).image_points).shape == (CROP_SIZE, CROP_SIZE, 3)
    edge = crop_hand(image, fake_hand("L", 0.9, 0.85).image_points)  # partly outside the frame
    assert edge.shape == (CROP_SIZE, CROP_SIZE, 3)
    assert edge.min() == 0 and edge.max() == 200  # black outside, image inside


def test_session_numbers_never_repeat(tmp_path):
    first = next_session_dir(tmp_path, "P01", "normal")
    assert first.name == "S01_normal"
    first.mkdir(parents=True)
    assert next_session_dir(tmp_path, "P01", "lowlight").name == "S02_lowlight"


def test_all_files_have_one_row_per_frame(tmp_path):
    protocol = build_protocol(1)
    folder = tmp_path / "P01" / "S01_normal"
    writer = SessionWriter(folder, protocol, {"participant": "P01"})
    image = np.zeros((480, 640, 3), np.uint8)
    n = 12
    for i in range(n):
        hands = {"L": fake_hand("L", 0.2, 0.3)} if i % 2 else {}  # left hand seen every 2nd frame
        writer.add(TrackedFrame(image, float(i), hands), t=i * 1.0)
    writer.close(aborted=True)

    data = np.load(folder / "landmarks.npz")
    assert data["t"].shape == (n,) and data["L_image"].shape == (n, 21, 3)
    assert np.isnan(data["L_image"][0]).all() and not np.isnan(data["L_image"][1]).any()
    assert np.isnan(data["R_world"]).all()

    rows = list(csv.DictReader((folder / "labels.csv").open()))
    assert len(rows) == n
    assert rows[0]["phase"] == "intro" and rows[6]["phase"] in ("hold", "transition")
    assert [r["L_visible"] for r in rows[:3]] == ["0", "1", "0"]

    for side in "LR":
        video = cv2.VideoCapture(str(folder / f"hand_{side}.mp4"))
        assert int(video.get(cv2.CAP_PROP_FRAME_COUNT)) == n
        video.release()

    meta = yaml.safe_load((folder / "meta.yaml").read_text())
    assert meta["frames"] == n and meta["aborted"] is True and meta["seed"] == 1

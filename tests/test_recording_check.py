import csv
import zipfile

import numpy as np

from gamepad.recording.check import check_session, find_sessions, unpack_zips
from gamepad.recording.protocol import build_protocol
from gamepad.recording.writer import SessionWriter
from gamepad.tracking import TrackedFrame, TrackedHand


def make_session(root, n=40, images=False):
    folder = root / "P01" / "S01_normal"
    meta = {"participant": "P01", "camera": {"width": 640, "height": 480, "mirror": True}}
    writer = SessionWriter(folder, build_protocol(3), meta, save_images=images)
    pts = np.zeros((21, 3))
    pts[:, 0] = np.linspace(0.2, 0.4, 21)
    pts[:, 1] = np.linspace(0.3, 0.6, 21)
    image = np.zeros((480, 640, 3), np.uint8)
    for i in range(n):
        hands = {s: TrackedHand(s, [], pts, pts * 0.1) for s in "LR"}
        writer.add(TrackedFrame(image, i / 30, hands), t=i / 30)
    writer.close(aborted=False)
    return folder


def test_good_session_has_no_errors(tmp_path):
    folder = make_session(tmp_path, images=True)
    assert find_sessions(tmp_path) == [folder]
    rep = check_session(folder)
    assert rep.errors == []
    assert rep.stats["frames"] == 40 and rep.stats["L_visible"] == 1.0


def test_frame_count_mismatch_is_an_error(tmp_path):
    folder = make_session(tmp_path)
    rows = list(csv.DictReader((folder / "labels.csv").open()))
    with (folder / "labels.csv").open("w", newline="") as f:  # drop the last row
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows[:-1])
    rep = check_session(folder)
    assert rep.status == "BAD" and "frame count" in rep.errors[0]


def test_changed_labels_are_found_by_the_seed(tmp_path):
    folder = make_session(tmp_path)
    rows = list(csv.DictReader((folder / "labels.csv").open()))
    rows[5]["phase"] = "transition"  # intro frame relabelled by hand
    with (folder / "labels.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    assert any("seed" in e for e in check_session(folder).errors)


def test_unpack_only_expected_layout(tmp_path):
    with zipfile.ZipFile(tmp_path / "P02_S01_normal.zip", "w") as z:
        z.writestr("P02/S01_normal/meta.yaml", "x: 1\n")
    with zipfile.ZipFile(tmp_path / "P03_S01_normal.zip", "w") as z:
        z.writestr("../evil.txt", "no")
    messages = []
    unpack_zips(tmp_path, log=messages.append)
    assert (tmp_path / "P02" / "S01_normal" / "meta.yaml").exists()
    assert not (tmp_path.parent / "evil.txt").exists()
    assert any("SKIPPED P03" in m for m in messages)


def test_duplicate_zip_never_overwrites_a_session(tmp_path):
    (tmp_path / "P05" / "S01_normal").mkdir(parents=True)
    (tmp_path / "P05" / "S01_normal" / "meta.yaml").write_text("first: 1\n")
    # Two people used P05: the messenger saved the second zip with " (1)".
    with zipfile.ZipFile(tmp_path / "P05_S01_normal (1).zip", "w") as z:
        z.writestr("P05/S01_normal/meta.yaml", "second: 1\n")
    messages = []
    unpack_zips(tmp_path, log=messages.append)
    assert (tmp_path / "P05" / "S01_normal" / "meta.yaml").read_text() == "first: 1\n"
    assert any("SKIPPED" in m for m in messages)


def test_old_protocol_version_is_still_checked_against_its_seed(tmp_path):
    import yaml
    folder = tmp_path / "P01" / "S01_normal"
    meta = {"participant": "P01", "camera": {"width": 640, "height": 480, "mirror": True}}
    writer = SessionWriter(folder, build_protocol(3, version=4), meta, save_images=False)
    image = np.zeros((480, 640, 3), np.uint8)
    for i in range(10):
        writer.add(TrackedFrame(image, i / 30, {}), t=i / 30)
    writer.close(aborted=False)
    assert yaml.safe_load((folder / "meta.yaml").read_text())["protocol_version"] == 4
    assert check_session(folder).errors == []


def test_flip_session_is_checked_against_its_own_timeline(tmp_path):
    import yaml
    from gamepad.recording.protocol import build_flip_protocol
    folder = tmp_path / "P01" / "S01_flip"
    protocol = build_flip_protocol(3)
    writer = SessionWriter(folder, protocol, {"participant": "P01"}, save_images=False)
    frame = TrackedFrame(np.zeros((480, 640, 3), np.uint8), 0.0, {})
    for i in range(int(protocol.duration_s * 10)):
        writer.add(frame, i / 10)
    writer.close(aborted=False)
    assert yaml.safe_load((folder / "meta.yaml").read_text())["protocol_mode"] == "flip"
    assert check_session(folder).errors == []

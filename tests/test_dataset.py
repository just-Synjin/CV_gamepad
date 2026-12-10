import numpy as np

from gamepad.dataset import FEATURE_NAMES, load_session, shape_features, windows
from gamepad.recording.protocol import build_protocol
from gamepad.recording.writer import SessionWriter
from gamepad.tracking import TrackedFrame, TrackedHand


def hand_points(rng):
    pts = rng.normal(size=(21, 3)) * 0.02
    pts[0] = 0.0
    return pts


def make_session(root, n=30, lost_r=(10, 11)):
    rng = np.random.default_rng(0)
    folder = root / "P01" / "S01_normal"
    meta = {"participant": "P01", "condition": "normal", "protocol_version": 4,
            "camera": {"width": 640, "height": 480, "mirror": True}}
    writer = SessionWriter(folder, build_protocol(3), meta, save_images=False)
    image = np.zeros((480, 640, 3), np.uint8)
    for i in range(n):
        hands = {"L": TrackedHand("L", [], np.abs(hand_points(rng)) + 0.3, hand_points(rng))}
        if i not in lost_r:
            hands["R"] = TrackedHand("R", [], np.abs(hand_points(rng)) + 0.5, hand_points(rng))
        writer.add(TrackedFrame(image, i / 30, hands), t=i / 30)
    writer.close(aborted=False)
    return folder


def test_one_row_per_visible_hand(tmp_path):
    s = load_session(make_session(tmp_path))
    assert s.X.shape == (30 + 28, len(FEATURE_NAMES))
    assert s.y.shape == (58, 5)
    assert (s.side == "L").sum() == 30 and (s.side == "R").sum() == 28
    assert s.group == "P01/S01_normal" and s.protocol_version == 4


def test_left_hand_is_mirrored_and_scale_free():
    rng = np.random.default_rng(1)
    world = hand_points(rng)
    right = shape_features(world, "R").reshape(21, 3)
    left = shape_features(world, "L").reshape(21, 3)
    assert np.allclose(left[:, 0], -right[:, 0]) and np.allclose(left[:, 1:], right[:, 1:])
    assert np.allclose(shape_features(world * 3, "R"), shape_features(world, "R"))  # size does not matter


def test_windows_are_causal_and_never_cross_a_lost_hand(tmp_path):
    s = load_session(make_session(tmp_path))
    w, last = windows(s, "R", length=5)
    # Right hand lost in frames 10 and 11: windows end at 4..9 and 16..29.
    assert list(s.frame[last]) == list(range(4, 10)) + list(range(16, 30))
    assert w.shape == (20, 5, len(FEATURE_NAMES))
    assert np.array_equal(w[0, -1], s.X[last[0]])  # newest frame is the last one


def test_chunk_split_alternates_and_restarts_frames(tmp_path):
    from gamepad.dataset import chunk_split
    s = load_session(make_session(tmp_path, n=30, lost_r=()))
    train, test = chunk_split([s], chunk_s=10 / 30)  # chunks of 10 frames
    assert [p.session for p in train] == ["S01_normal#0", "S01_normal#2"]
    assert [p.session for p in test] == ["S01_normal#1"]
    assert test[0].frame.min() == 0 and test[0].n_frames == 10
    assert len(test[0].X) == 20  # 10 frames x 2 hands


def test_padded_windows_cover_every_row_and_repeat_the_oldest(tmp_path):
    from gamepad.dataset import padded_windows
    s = load_session(make_session(tmp_path))  # right hand lost in frames 10 and 11
    w = padded_windows(s, length=5)
    assert w.shape == (len(s.X), 5, len(FEATURE_NAMES))
    assert np.array_equal(w[:, -1], s.X)  # the row itself is the newest frame
    right = np.flatnonzero(s.side == "R")
    first_after_gap = right[s.frame[right] == 12][0]
    # history before frame 12 is gone (hand lost): padded with frame 12 itself
    assert all(np.array_equal(w[first_after_gap, k], s.X[first_after_gap]) for k in range(5))
    row_14 = right[s.frame[right] == 14][0]
    frame_12 = right[s.frame[right] == 12][0]
    assert np.array_equal(w[row_14, 0], s.X[frame_12])  # 14 sees 12,12,12,13,14
    # matches the strict windows where those exist
    full, last = windows(s, "R", length=5)
    assert np.array_equal(w[last], full)

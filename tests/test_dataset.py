import numpy as np

from gamepad.dataset import FEATURE_NAMES, load_session, shape_features, windows
from gamepad.recording.protocol import PROTOCOL_VERSION, build_protocol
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
    assert s.group == "P01/S01_normal" and s.protocol_version == PROTOCOL_VERSION


def random_rotation(rng):
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q = q * np.sign(np.diag(r))
    return q if np.linalg.det(q) > 0 else -q  # a turn, not a mirror


def same(a, b):
    return np.allclose(a, b, atol=1e-5)  # float rounding of the normalisation


def test_shape_features_ignore_position_size_and_rotation():
    rng = np.random.default_rng(1)
    world = hand_points(rng)
    base = shape_features(world, "R")
    assert same(shape_features(world * 3 + 0.5, "R"), base)  # size and position
    for _ in range(5):
        assert same(shape_features(world @ random_rotation(rng).T, "R"), base)
    # Back of the hand to the camera = the hand turned half round its own axis.
    half_turn = np.diag([-1.0, 1.0, -1.0])
    assert same(shape_features(world @ half_turn.T, "R"), base)
    pts = base.reshape(21, 3)
    assert same(pts[0], 0) and same(pts[9], [0, 1, 0])  # wrist at 0, middle knuckle up


def test_left_hand_is_mirrored_into_a_right_one():
    rng = np.random.default_rng(2)
    world = hand_points(rng)
    mirror = np.diag([-1.0, 1.0, 1.0])
    # A left hand is the mirror image of a right one: it must give the same numbers.
    assert same(shape_features(world @ mirror, "L"), shape_features(world, "R"))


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


def test_feature_sets_have_their_length_and_share_the_bend_columns(tmp_path):
    from gamepad.dataset import BEND_COLS, FEATURE_SETS
    folder = make_session(tmp_path)
    loaded = {name: load_session(folder, name) for name in FEATURE_SETS}
    for name, s in loaded.items():
        assert s.X.shape[1] == len(FEATURE_SETS[name]) and s.features == name
        assert [FEATURE_SETS[name][c] for c in BEND_COLS] == [
            "bend_thumb", "bend_index", "bend_middle", "bend_ring", "bend_pinky"]
    assert np.allclose(loaded["palm"].X[:, BEND_COLS], loaded["camera"].X[:, BEND_COLS])
    assert np.allclose(loaded["camera_facing"].X[:, -1], loaded["camera"].facing)

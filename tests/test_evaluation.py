import numpy as np

from gamepad.dataset import FEATURE_NAMES, SessionData
from gamepad.evaluation import frame_counts, session_events

RULES = {"press_at": 0.6, "release_at": 0.4}
PALM = {"back_press": -0.25, "back_release": -0.10, "edge_zone": 0.20}


def session(target_index):
    """Right hand only, 30 FPS, index finger asked for where target_index is 1."""
    n = len(target_index)
    X = np.zeros((n, len(FEATURE_NAMES)), np.float32)
    y = np.zeros((n, 5), np.int8)
    y[:, 1] = target_index
    return SessionData(
        folder=None, participant="P01", session="S01_normal", condition="normal",
        protocol_version=4, X=X, y=y, flip=np.zeros(n, np.int8),
        facing=np.full(n, 0.9, np.float32),  # palm to the camera
        side=np.array(["R"] * n),
        frame=np.arange(n), t=np.arange(n) / 30, phase=np.array(["hold"] * n),
        kind=np.array(["single"] * n), move=np.zeros(n, np.int8), n_frames=n)


def scores_with_index(values):
    s = np.zeros((len(values), 5), np.float32)
    s[:, 1] = values
    return s


def test_true_press_with_delay_and_one_false_press_at_rest():
    target = np.array([0] * 30 + [1] * 30 + [0] * 60)
    score = np.zeros(120)
    score[36:60] = 1.0   # pressed 6 frames (200 ms) after the bar
    score[90:95] = 1.0   # pressed at rest: false
    ev = session_events(session(target), scores_with_index(score), RULES, PALM)
    assert ev.asked == 1 and ev.missed == 0 and ev.presses == 2
    assert ev.false_presses == 1 and ev.false_at_rest == 1
    assert np.isclose(ev.delays_ms[0], 200.0)
    assert np.isclose(ev.minutes, 120 / 30 / 60)


def test_missed_press_and_hysteresis_ignores_small_scores():
    target = np.array([0] * 30 + [1] * 30 + [0] * 30)
    score = np.full(90, 0.55)  # never reaches press_at = 0.6
    ev = session_events(session(target), scores_with_index(score), RULES, PALM)
    assert ev.presses == 0 and ev.missed == 1 and ev.false_presses == 0


def test_frame_counts():
    target = np.array([0, 0, 1, 1])
    counts = frame_counts(session(target), scores_with_index(np.array([0.9, 0.1, 0.9, 0.1])))
    c = counts["index"]
    assert (c.tp, c.fp, c.fn, c.tn) == (1, 1, 1, 1)
    assert c.precision == 0.5 and c.recall == 0.5

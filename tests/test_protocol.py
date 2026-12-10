from gamepad.features import Finger
from gamepad.recording.protocol import (NEUTRAL, TRANSITION_S, Target, all_keys,
                                        build_protocol)


def test_same_seed_same_timeline_other_seed_differs():
    assert build_protocol(7).segments == build_protocol(7).segments
    assert build_protocol(7).segments != build_protocol(8).segments


def test_segments_follow_each_other_without_gaps():
    segs = build_protocol(1).segments
    assert segs[0].start_s == 0.0
    for a, b in zip(segs, segs[1:]):
        assert a.end_s == b.start_s and a.end_s > a.start_s


def test_session_length_and_coverage():
    p = build_protocol(3)
    assert 180 < p.duration_s < 330  # about 4 minutes
    bent = {key for seg in p.segments if seg.kind == "single" for key in seg.target.bent}
    assert bent == set(all_keys())  # every finger of both hands is asked for
    assert sum(seg.kind == "neutral" for seg in p.segments) == 3


def test_phases_around_a_change_of_target():
    p = build_protocol(5)
    i = next(i for i, s in enumerate(p.segments) if s.kind == "single" and s.target.bent)
    seg = p.segments[i]
    assert p.phase_at(0.0) == "intro"
    assert p.phase_at(seg.start_s + 0.01) == "transition"
    if seg.end_s - seg.start_s > 2 * TRANSITION_S:
        assert p.phase_at((seg.start_s + seg.end_s) / 2) == "hold"
    assert p.phase_at(p.duration_s + 1) == "done"


def test_no_transition_between_two_equal_targets():
    p = build_protocol(5)
    # intro and the first neutral block are both "relaxed": no change for the hand,
    # so the start of the neutral block is a trusted "hold" frame.
    assert p.segments[0].target == p.segments[1].target == NEUTRAL
    assert p.phase_at(p.segments[1].start_s + 0.01) == "hold"


def test_target_text():
    assert Target().text() == "RELAX both hands"
    t = Target(bent=frozenset({("R", Finger.INDEX), ("L", Finger.THUMB)}), move=True)
    assert t.text() == "LEFT THUMB + RIGHT INDEX (keep MOVING)"


def test_run_joins_equal_neighbours():
    p = build_protocol(5)
    # intro (0-5 s) and the first rest (5-30 s) are the same pose: one run.
    start, end, following = p.run_at(2.0)
    assert start == 0.0 and end >= 30.0
    assert following is not None and following.target != NEUTRAL
    assert p.run_at(p.duration_s + 1) == (p.duration_s, p.duration_s, None)

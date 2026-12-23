from gamepad.features import Finger
from gamepad.recording.protocol import (NEUTRAL, TRANSITION_S, Target, all_keys,
                                        build_flip_protocol, build_protocol)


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
    assert 180 < p.duration_s < 420  # 3 to 7 minutes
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
    assert t.text() == "LEFT THUMB + RIGHT INDEX"
    both = Target(bent=frozenset({("L", f) for f in Finger}) | {("R", Finger.THUMB), ("R", Finger.PINKY)})
    assert both.text() == "LEFT FIST + RIGHT THUMB+PINKY"


def test_run_joins_equal_neighbours():
    p = build_protocol(5)
    # intro, the first rest block and the gap before the first press are
    # all "relaxed": one run that ends where the first press starts.
    start, end, following = p.run_at(2.0)
    first_press = next(seg for seg in p.segments if seg.target != NEUTRAL)
    assert start == 0.0 and end == first_press.start_s
    assert following is not None and following.target != NEUTRAL
    assert p.run_at(p.duration_s + 1) == (p.duration_s, p.duration_s, None)


def test_every_hold_has_trusted_frames():
    p = build_protocol(11)
    for seg in p.segments:
        if seg.target.bent or seg.target.flipped:
            assert seg.end_s - seg.start_s > 2 * TRANSITION_S


def test_every_finger_is_also_bent_on_a_flipped_hand():
    p = build_protocol(4)
    flipped = [seg.target for seg in p.segments if seg.kind == "flip_single" and seg.target.bent]
    assert {key for t in flipped for key in t.bent} == set(all_keys())
    # the bent finger always belongs to the flipped hand
    assert all({side for side, _ in t.bent} == set(t.flipped) for t in flipped)


def test_old_version_is_rebuilt_without_the_new_block():
    old = build_protocol(4, version=4)
    assert old.version == 4
    assert not any(seg.kind == "flip_single" for seg in old.segments)
    assert sum(seg.kind == "flip" and bool(seg.target.flipped) for seg in old.segments) == 6
    assert build_protocol(4).duration_s > old.duration_s


def test_fists_are_in_every_session():
    from gamepad.recording.protocol import hand
    p = build_protocol(9)
    fists = [seg.target.bent for seg in p.segments if seg.kind == "fist" and seg.target.bent]
    assert sorted(map(len, fists)) == [5, 5, 10]
    assert hand("L") in fists and hand("R") in fists
    shapes = [seg.target.bent for seg in p.segments if seg.kind == "shape" and seg.target.bent]
    assert len(shapes) == 3 and all(3 <= len(b) <= 4 for b in shapes)


def test_flip_session_is_short_and_bends_every_finger_twice_on_a_flipped_hand():
    p = build_flip_protocol(6)
    assert p.mode == "flip" and p.segments == build_flip_protocol(6).segments
    assert 150 < p.duration_s < 210
    presses = [seg.target for seg in p.segments if seg.target.bent]
    keys = [key for t in presses for key in t.bent]
    assert sorted(keys) == sorted(all_keys() * 2)
    assert all({side for side, _ in t.bent} == set(t.flipped) for t in presses)

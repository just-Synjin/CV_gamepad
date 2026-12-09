"""Hand side comes from the position on screen, and depends on mirroring."""

from types import SimpleNamespace

from gamepad.tracking import side_labels


def hand_at(x: float) -> list:
    """A fake MediaPipe hand: only the wrist (point 0) and its x matter here."""
    return [SimpleNamespace(x=x)]


def test_mirrored_left_on_screen_is_left_hand():
    assert side_labels([hand_at(0.8), hand_at(0.2)], mirrored=True) == ["R", "L"]


def test_not_mirrored_left_on_screen_is_right_hand():
    assert side_labels([hand_at(0.8), hand_at(0.2)], mirrored=False) == ["L", "R"]


def test_single_hand_uses_image_half():
    assert side_labels([hand_at(0.3)], mirrored=True) == ["L"]
    assert side_labels([hand_at(0.3)], mirrored=False) == ["R"]


def test_no_hands():
    assert side_labels([], mirrored=True) == []

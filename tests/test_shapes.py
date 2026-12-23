"""Whole-hand shapes: fist = stick click, V sign = Start/Select."""

from types import SimpleNamespace

from gamepad.config import DEFAULT_CONFIG, load_config
from gamepad.control import HandController
from gamepad.features import Finger
from gamepad.messages import Button

DT = 1 / 30
F = list(Finger)
BUTTONS = dict(zip(F, (Button.RB, Button.A, Button.B, Button.X, Button.Y)))


def play(frames, facing=0.7):
    """frames: finger scores (thumb..pinky) per frame -> pressed buttons per frame."""
    cfg = load_config(DEFAULT_CONFIG)
    hand = HandController(BUTTONS, Button.RT, cfg["rules"], cfg["palm"],
                          {"fist": Button.R3, "v_sign": Button.START}, cfg["shapes"])
    return [hand.update(SimpleNamespace(palm_facing=facing), dict(zip(F, s)), i * DT)
            for i, s in enumerate(frames)]


REST, FIST, V = (0,) * 5, (1,) * 5, (1, 0, 0, 1, 1)


def test_single_finger_is_pressed_without_delay():
    out = play([REST, (0, 1, 0, 0, 0), (0, 1, 0, 0, 0), REST])
    assert out == [set(), {Button.A}, {Button.A}, set()]


def test_uneven_fist_presses_only_the_stick_click():
    closing = [(0, .7, .3, .3, .1), (.3, .9, .7, .5, .3)]
    opening = [(.1, .9, .9, .9, .9), (0, .1, .9, .9, .9), (0, 0, 0, .9, .3)]
    out = play([REST] + closing + [FIST] * 10 + opening + [REST])
    assert set().union(*out) == {Button.R3}
    assert out[-1] == set()


def test_one_flickering_finger_does_not_click_twice():
    out = play([REST] + [FIST] * 8 + [(1, 1, 1, 1, 0)] * 3 + [FIST] * 8)
    first = out.index({Button.R3})
    assert all(b == {Button.R3} for b in out[first:])


def test_v_sign_must_be_held():
    assert set().union(*play([REST] + [V] * 6 + [REST] * 3)) == set()
    assert set().union(*play([REST] + [V] * 15)) == {Button.START}


def test_three_fingers_that_are_no_shape_are_pressed_after_the_wait():
    out = play([REST] + [(0, 1, 1, 1, 0)] * 10)
    assert out[1] == set() and out[-1] == {Button.A, Button.B, Button.X}


def test_flipped_hand_has_no_shapes():
    assert play([FIST] * 10, facing=-0.7)[-1] == set(BUTTONS.values()) | {Button.RT}


def test_every_button_has_a_code_or_an_axis():
    import sys
    if sys.platform != "linux":
        return
    from gamepad.output.evdev_out import BUTTON_CODES
    axes = {Button.LT, Button.RT} | {b for b in Button if b.name.startswith("DPAD")}
    assert set(BUTTON_CODES) | axes == set(Button)

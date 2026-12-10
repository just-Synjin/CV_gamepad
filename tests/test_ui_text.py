import numpy as np
import pytest

from gamepad.features import Finger
from gamepad.recording.protocol import Target, hand
from gamepad.ui_text import TEXTS, UIText, find_font


def test_both_languages_have_the_same_texts():
    assert TEXTS["ru"].keys() == TEXTS["en"].keys()


def test_russian_prompts():
    if find_font() is None:
        pytest.skip("no Cyrillic font on this machine")
    ui = UIText("ru")
    assert Target().text(ui) == "РАССЛАБЬ обе руки"
    combo = Target(bent=frozenset({("L", Finger.THUMB), ("L", Finger.INDEX), ("R", Finger.PINKY)}))
    assert combo.text(ui) == "ЛЕВАЯ: большой+указательный + ПРАВАЯ: мизинец"
    assert Target(bent=hand("R")).text(ui) == "ПРАВАЯ: кулак"
    assert Target(flipped=frozenset({"L"})).text(ui) == "ПЕРЕВЕРНИ ЛЕВУЮ ладонь"
    assert Target(flipped=frozenset({"L", "R"})).text(ui) == "ПЕРЕВЕРНИ обе ладони"
    assert Target(bent=hand("L", (Finger.THUMB,)), shape="thumb_up").text(ui) == "ЛЕВАЯ: ЛАЙК"


def test_drawing_changes_pixels_and_text_fits():
    ui = UIText("ru" if find_font() else "en")
    frame = np.zeros((100, 300, 3), np.uint8)
    ui.draw(frame, [(ui.tr("show_both"), (5, 5), 24, (255, 255, 255))])
    assert frame.max() > 0
    long = ui.tr("now", text="x" * 80)
    assert ui.width(long, ui.fit_size(long, 30, 290)) <= 290 or ui.fit_size(long, 30, 290) == 12


def test_unknown_language():
    with pytest.raises(ValueError):
        UIText("de")

import csv

from gamepad.features import Finger, HandFeatures
from gamepad.framelog import FrameLog
from gamepad.messages import Button, GamepadState


def test_one_row_per_frame_with_hidden_hand_left_empty(tmp_path):
    left = HandFeatures(side="L", bend={f: 60.0 for f in Finger}, palm_center=(100.0, 200.0),
                        palm_facing=0.8, scale=90.0)
    scores = {"L": {f: 0.0 for f in Finger} | {Finger.INDEX: 0.7}}
    state = GamepadState(left_stick=(0.5, -0.25), pressed=frozenset({Button.DPAD_UP}),
                         times={"capture": 12.5})
    log = FrameLog()
    log.add({"L": left}, scores, state)
    path = tmp_path / "frames.csv"
    assert log.save_csv(path) == 1

    row = next(csv.DictReader(path.open()))
    assert row["capture"] == "12.5"
    assert row["L_visible"] == "1" and row["R_visible"] == "0"
    assert row["L_index_score"] == "0.7" and row["L_index_bend"] == "60.0"
    assert row["R_index_score"] == "" and row["R_facing"] == ""
    assert row["DPAD_UP"] == "1" and row["A"] == "0"
    assert row["left_stick_x"] == "0.5"


def test_empty_log_writes_nothing(tmp_path):
    assert FrameLog().save_csv(tmp_path / "x.csv") == 0
    assert not (tmp_path / "x.csv").exists()

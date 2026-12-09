"""Stage delays from the timestamps a message collects on its way."""

import pytest

from gamepad.latency import LatencyStats, stage_delays_ms


def test_stage_delays_ms():
    times = {"capture": 1.000, "tracked": 1.020, "recognized": 1.021,
             "controlled": 1.022, "sent": 1.030}
    d = stage_delays_ms(times)
    assert d["perception"] == pytest.approx(20.0)
    assert d["recognition"] == pytest.approx(1.0)
    assert d["control"] == pytest.approx(1.0)
    assert d["output"] == pytest.approx(8.0)
    assert d["total"] == pytest.approx(30.0)


def test_missing_stamps_are_skipped():
    assert stage_delays_ms({"capture": 1.0, "tracked": 1.01}).keys() == {"perception"}


def test_summary_median(tmp_path):
    stats = LatencyStats(window_s=10.0, keep_all=True)
    for ms in (10, 20, 30):
        stats.add({"capture": 0.0, "tracked": ms / 1000})
    med, p95 = stats.summary()["perception"]
    assert med == pytest.approx(20.0)
    assert p95 >= med
    assert stats.save_csv(tmp_path / "lat.csv") == 3

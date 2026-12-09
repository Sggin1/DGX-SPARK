# File: test_thermal.py
# Location: flightrec/tests/test_thermal.py
# Purpose: Tests for the pure parts of the thermal recorder (levels, events, rise, journal) — no GPU needed
# Dependencies: pytest, flightrec.thermal

"""Hardware-free tests: sysfs and NVML are not touched, only the logic around them."""

import json
import os

from flightrec import thermal


def _gpu(c=40, bits=4, thermal_ms=0.0, board_ms=0.0, sm=208):
    return {
        "c": c,
        "margin": 56,
        "sm": sm,
        "w": 5.0,
        "util": 0,
        "bits": bits,
        "viol": {"power": 100.0, "thermal": thermal_ms, "board": board_ms},
    }


def _tracker(limit=86.0):
    return thermal.Tracker({"gpu": limit, "nvme": 82.8, "wifi": None}, caution=12.0, hot=4.0)


def test_zone_name_strips_acpi_path():
    assert thermal.zone_name("\\_TZ_.TGPU\n") == "TGPU"
    assert thermal.zone_name("thermal_zone3") == "thermal_zone3"


def test_level_uses_headroom():
    assert thermal.level(60, 86) == "ok"
    assert thermal.level(74, 86) == "caution"
    assert thermal.level(82, 86) == "hot"
    assert thermal.level(93, 86) == "hot"
    assert thermal.level(50, None) == "ok"
    assert thermal.level(None, 86) == "ok"


def test_reason_names_ignores_idle_and_names_thermal():
    assert thermal.reason_names(1) == []
    assert thermal.reason_names(4) == ["sw_power_cap"]
    assert thermal.reason_names(1 | 8 | 64) == ["hw_slowdown", "hw_thermal"]
    assert thermal.reason_names(None) == []


def test_worst_picks_most_severe():
    assert thermal.worst(["ok", "hot", "caution"]) == "hot"
    assert thermal.worst([]) == "ok"


def test_rise_needs_ten_seconds_then_slopes():
    rise = thermal.Rise()
    rise.add(0, 40)
    rise.add(5, 41)
    assert rise.per_minute() is None
    rise.add(30, 46)
    assert rise.per_minute() == 12.0


def test_rise_window_drops_old_points():
    rise = thermal.Rise()
    for t in range(0, 200, 10):
        rise.add(t, 40)
    assert rise.points[0][0] >= 190 - thermal.RISE_WINDOW


def test_level_event_on_crossing_and_none_while_steady():
    tr = _tracker()
    assert tr.update({"gpu": 50.0}, _gpu(50), 1000.0) == []
    events = tr.update({"gpu": 75.0}, _gpu(75), 1001.0)
    assert [(e["ev"], e["to"]) for e in events] == [("level", "caution")]
    assert tr.update({"gpu": 76.0}, _gpu(76), 1002.0) == []
    events = tr.update({"gpu": 83.0}, _gpu(83), 1003.0)
    assert events[0]["from"] == "caution" and events[0]["to"] == "hot"


def test_reasons_event_ignores_idle_and_power_cap_flaps_but_reports_thermal():
    tr = _tracker()
    tr.update({"gpu": 50.0}, _gpu(50, bits=4), 1.0)
    assert tr.update({"gpu": 50.0}, _gpu(50, bits=4 | 1), 2.0) == []
    assert tr.update({"gpu": 50.0}, _gpu(50, bits=0), 2.5) == []
    assert tr.update({"gpu": 50.0}, _gpu(50, bits=4), 2.7) == []
    events = tr.update({"gpu": 80.0}, _gpu(80, bits=4 | 64, sm=900), 3.0)
    reasons = [e for e in events if e["ev"] == "reasons"]
    assert (
        reasons and reasons[0]["to"] == ["sw_power_cap", "hw_thermal"] and reasons[0]["sm"] == 900
    )


def test_violation_event_only_on_thermal_or_board_growth():
    tr = _tracker()
    tr.update({"gpu": 50.0}, _gpu(50), 1.0)
    assert tr.update({"gpu": 50.0}, _gpu(50), 2.0) == []
    events = tr.update({"gpu": 50.0}, _gpu(50, thermal_ms=25.0), 3.0)
    assert [(e["ev"], e["policy"], e["add_ms"]) for e in events] == [("violation", "thermal", 25.0)]


def test_session_and_hour_extremes():
    tr = _tracker()
    for t, c in ((10.0, 50.0), (11.0, 70.0), (12.0, 55.0)):
        tr.update({"gpu": c}, _gpu(int(c)), t)
    row = tr.snapshot({"gpu": 55.0}, _gpu(55), 12.0, 10.0)["sensors"][0]
    assert (row["hi"], row["lo"], row["hi_t"], row["room"]) == (70.0, 50.0, 11.0, 31.0)


def test_snapshot_flags_thermal_gating_and_hottest():
    tr = _tracker()
    temps = {"gpu": 84.0, "nvme": 50.0, "wifi": 40.0}
    tr.update(temps, _gpu(84, bits=8), 5.0)
    doc = tr.snapshot(temps, _gpu(84, bits=8), 5.0, 1.0)
    assert doc["level"] == "hot" and doc["hottest"]["name"] == "gpu"
    assert doc["gpu"]["thermal_gating"] is True and doc["gpu"]["reasons"] == ["hw_slowdown"]
    quiet = tr.snapshot(temps, _gpu(84, bits=4), 6.0, 1.0)
    assert quiet["gpu"]["thermal_gating"] is False


def test_snapshot_without_gpu():
    tr = thermal.Tracker({"nvme": 82.8}, 12.0, 4.0)
    doc = tr.snapshot({"nvme": 45.0}, None, 1.0, 1.0)
    assert doc["gpu"] is None and doc["level"] == "ok"


def test_journal_writes_samples_events_now_file(tmp_path):
    jr = thermal.Journal(str(tmp_path), keep_days=14)
    jr.sample({"t": 1.0, "s": {"gpu": 40.0}}, 1_800_000_000.0)
    jr.event({"t": 1.0, "ev": "start"})
    jr.now_file({"v": 1, "level": "ok"})
    jr.close()
    files = sorted(os.listdir(tmp_path))
    assert "events.jsonl" in files and "thermal_now.json" in files
    assert any(f.startswith("thermal-") for f in files)
    assert json.loads((tmp_path / "thermal_now.json").read_text())["level"] == "ok"
    assert "running.marker" not in files


def test_journal_detects_unclean_end(tmp_path):
    jr = thermal.Journal(str(tmp_path), keep_days=14)
    jr.sample({"t": 5.0}, 1_800_000_000.0)
    assert (tmp_path / "running.marker").exists()
    again = thermal.Journal(str(tmp_path), keep_days=14)
    assert again.previous_unclean()["t"] == 1_800_000_000.0


def test_journal_prunes_old_days(tmp_path):
    for day in range(20250101, 20250120):
        (tmp_path / f"thermal-{day}.jsonl").write_text("x\n")
    jr = thermal.Journal(str(tmp_path), keep_days=3)
    jr.sample({"t": 1.0}, 1_800_000_000.0)
    jr.close()
    kept = [f for f in os.listdir(tmp_path) if f.startswith("thermal-")]
    assert len(kept) <= 3 + 1

from __future__ import annotations

from pathlib import Path
import sys

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import api_v1


class _FakeVRULayer:
    """A VRU layer whose cell + weekly profile are driven by each point's latitude,
    so tests can control coverage, the relative level, and cell de-duplication without
    a real model bundle."""

    target = "pedestrian_or_cyclist_crash"
    model_version = "vru-test"

    def __init__(self, profiles_by_lat, *, ready=True):
        self.profiles_by_lat = profiles_by_lat
        self.ready = ready
        self.weekly_calls = 0

    def cell_key(self, lat, lon):
        return None if not self.ready else lat  # latitude stands in for the H3 cell

    def weekly_profile(self, lat, lon, *, month=1):
        self.weekly_calls += 1
        return list(self.profiles_by_lat.get(lat, [0.0] * 168))


def _step(lat, lon):
    return {"lat": lat, "lon": lon}


def test_corridor_vru_picks_worst_relative_point_and_dedupes_cells():
    ramp = [i / 168 for i in range(168)]  # frame 160 is a high percentile
    flat_low = [0.1] * 168  # degenerate -> absolute fallback -> Low
    layer = _FakeVRULayer({1.0: ramp, 2.0: flat_low})
    sampled = [_step(1.0, -118.0), _step(1.0, -118.1), _step(2.0, -118.2)]

    result = api_v1._corridor_vru_summary(layer, sampled, month=1, frame_idx=160)

    assert result["samples_evaluated"] == 3
    assert result["cells_evaluated"] == 2
    assert layer.weekly_calls == 2  # the two lat=1.0 points shared one profile
    assert result["in_coverage"] is True
    worst = result["worst"]
    assert worst["step_index"] in (0, 1)  # one of the ramped (lat=1.0) points
    assert worst["advisory"]["level_index"] >= 4  # High/Extreme, relative
    assert worst["advisory"]["basis"] == "relative_to_local_weekly_normal"
    assert "message" in worst["advisory"]


def test_corridor_vru_degrades_without_a_model():
    layer = _FakeVRULayer({}, ready=False)
    sampled = [_step(1.0, -118.0), _step(2.0, -118.1)]

    result = api_v1._corridor_vru_summary(layer, sampled, month=1, frame_idx=0)

    assert result["in_coverage"] is False
    assert result["cells_evaluated"] == 0
    assert result["samples_evaluated"] == 2
    # Still structurally complete and crash-free (all-zero profiles -> "Low").
    assert result["worst"]["advisory"]["level"] == "Low"


def test_corridor_vru_handles_empty_corridor():
    layer = _FakeVRULayer({1.0: [0.5] * 168})
    result = api_v1._corridor_vru_summary(layer, [], month=1, frame_idx=0)

    assert result["samples_evaluated"] == 0
    assert result["worst"] is None
    assert result["in_coverage"] is False

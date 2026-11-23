from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

REPO_DIR = Path(__file__).resolve().parents[1]
MODEL_AVAILABLE = (REPO_DIR / "models" / "traffic_safety.joblib").exists()
pytestmark = pytest.mark.skipif(not MODEL_AVAILABLE, reason="main model bundle not present")


def load_module():
    module_path = REPO_DIR / "src" / "main.py"
    spec = importlib.util.spec_from_file_location("traffic_safety_main", module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MODULE = load_module()


def test_context_applies_work_zone_and_speed_hazards():
    client = TestClient(MODULE.api)
    # LA I-10 DTLA at a peak hour: active work zone (some-lanes-closed, 1.3) and a
    # congested peak speed (1.25) -> combined 1.625.
    resp = client.get(
        "/v1/risk/point?lat=34.0335&lon=-118.2487&day_of_week=3&hour=8&month=9&context=true"
    )
    assert resp.status_code == 200
    body = resp.json()
    ctx = body["context"]
    assert ctx["applied"] is True
    assert ctx["combined_multiplier"] == pytest.approx(1.625)
    sources = {factor["source"] for factor in ctx["factors"]}
    assert sources == {"work_zone", "traffic_speed"}
    # The adjustment never lowers risk and never exceeds 1.0; the base is untouched.
    assert ctx["base_risk_score"] == pytest.approx(body["risk_score"])
    assert ctx["adjusted_risk_score"] >= ctx["base_risk_score"]
    assert ctx["adjusted_risk_score"] <= 1.0


def test_context_absent_when_not_requested():
    client = TestClient(MODULE.api)
    body = client.get(
        "/v1/risk/point?lat=34.0335&lon=-118.2487&day_of_week=3&hour=8&month=9"
    ).json()
    assert body.get("context") is None  # opt-in only


def test_context_neutral_where_no_hazards():
    client = TestClient(MODULE.api)
    # A rural point far from any mapped work zone or speed segment.
    body = client.get(
        "/v1/risk/point?lat=41.5&lon=-101.0&day_of_week=3&hour=8&month=9&context=true"
    ).json()
    ctx = body["context"]
    assert ctx["applied"] is False
    assert ctx["factors"] == []
    assert ctx["combined_multiplier"] == 1.0
    assert ctx["adjusted_risk_score"] == pytest.approx(ctx["base_risk_score"])


# A short hop through the I-10 DTLA sample so at least one sampled point lands on
# the mapped work zone + congested speed segment used by the point tests.
_CONTEXT_ROUTE = {
    "waypoints": [[-118.2487, 34.0335], [-118.2410, 34.0335]],
    "mode": "climatology",
    "day_of_week": 3,
    "hour": 8,
    "month": 9,
    "sample_spacing_km": 2.0,
}


def test_route_context_overlay_applies_per_step_and_summarizes():
    client = TestClient(MODULE.api)
    resp = client.post("/v1/risk/route?context=true", json=_CONTEXT_ROUTE)
    assert resp.status_code == 200
    payload = resp.json()

    ctx = payload["context"]
    assert ctx["applied"] is True
    assert ctx["samples_evaluated"] == payload["sample_count"]
    assert ctx["samples_with_hazards"] >= 1

    # Every sampled point carries its own overlay; one hits the DTLA hazards.
    per_step = [step["context"] for step in payload["steps"]]
    assert all(c is not None for c in per_step)
    hottest = max(per_step, key=lambda c: c["combined_multiplier"])
    assert hottest["combined_multiplier"] == pytest.approx(1.625)
    assert {f["source"] for f in hottest["factors"]} == {"work_zone", "traffic_speed"}

    # Base aggregates are untouched; the overlay never lowers them.
    assert ctx["adjusted_route_risk_score_max"] >= payload["route_risk_score_max"]
    assert ctx["adjusted_route_risk_score_mean"] >= payload["route_risk_score_mean"]
    assert 0.0 <= ctx["adjusted_high_risk_fraction"] <= 1.0


def test_route_context_absent_when_not_requested():
    client = TestClient(MODULE.api)
    payload = client.post("/v1/risk/route", json=_CONTEXT_ROUTE).json()
    assert payload.get("context") is None  # opt-in only
    assert all(step.get("context") is None for step in payload["steps"])


def test_route_context_surfaces_in_geojson():
    client = TestClient(MODULE.api)
    payload = client.post(
        "/v1/risk/route?context=true&format=geojson", json=_CONTEXT_ROUTE
    ).json()
    props = payload["features"][0]["properties"]
    assert props["context"]["applied"] is True
    assert len(props["adjusted_risk_scores"]) == len(props["risk_scores"])
    assert len(props["adjusted_risk_levels"]) == len(props["risk_levels"])


# One candidate crosses the I-10 DTLA hazard sample; the other is an out-of-
# coverage ocean route that scores (and adjusts to) zero everywhere.
_COMPARE_CONTEXT_BODY = {
    "routes": [
        {"label": "via_hazard", "waypoints": [[-118.2487, 34.0335], [-118.2410, 34.0335]]},
        {"label": "ocean", "waypoints": [[-140.0, 30.0], [-140.1, 30.1]]},
    ],
    "mode": "climatology",
    "day_of_week": 3,
    "hour": 8,
    "month": 9,
    "sample_spacing_km": 5.0,
    "objective": "mean",
}


def test_route_compare_ranks_by_adjusted_risk_with_context():
    client = TestClient(MODULE.api)
    payload = client.post(
        "/v1/risk/route/compare?context=true", json=_COMPARE_CONTEXT_BODY
    ).json()
    assert payload["ranking_basis"] == "adjusted_context"

    by_label = {c["label"]: c for c in payload["candidates"]}
    assert all("context" in c for c in payload["candidates"])
    # The hazard route fires the overlay (work zone 1.3 x peak congestion 1.25).
    hottest = max(s["context"]["combined_multiplier"] for s in by_label["via_hazard"]["steps"])
    assert hottest == pytest.approx(1.625)
    assert by_label["via_hazard"]["context"]["samples_with_hazards"] >= 1

    # The recommendation is the candidate with the lowest ADJUSTED mean.
    def adjusted_mean(candidate):
        return candidate["context"]["adjusted_route_risk_score_mean"]

    recommended = payload["candidates"][payload["recommended_index"]]
    assert adjusted_mean(recommended) == min(adjusted_mean(c) for c in payload["candidates"])
    assert recommended["label"] == "ocean"


def test_route_compare_base_ranking_without_context():
    client = TestClient(MODULE.api)
    payload = client.post("/v1/risk/route/compare", json=_COMPARE_CONTEXT_BODY).json()
    assert payload["ranking_basis"] == "base"
    assert all(c.get("context") is None for c in payload["candidates"])


def test_route_compare_context_geojson():
    client = TestClient(MODULE.api)
    payload = client.post(
        "/v1/risk/route/compare?context=true&format=geojson", json=_COMPARE_CONTEXT_BODY
    ).json()
    assert payload["ranking_basis"] == "adjusted_context"
    assert all("context" in feature["properties"] for feature in payload["features"])


def test_advisory_point_context_adds_hazard_adjusted_advisory():
    client = TestClient(MODULE.api)
    # Same I-10 DTLA point + peak hour the point overlay uses (combined 1.625).
    payload = client.get(
        "/v1/advisory/point?lat=34.0335&lon=-118.2487&day_of_week=3&hour=8&month=9&context=true"
    ).json()

    # The base advisory is still present and untouched.
    base_advisory = payload["advisory"]
    assert base_advisory["risk_score"] == pytest.approx(payload["risk_score"])

    ctx = payload["context"]
    assert ctx["applied"] is True
    assert ctx["combined_multiplier"] == pytest.approx(1.625)
    assert {f["source"] for f in ctx["factors"]} == {"work_zone", "traffic_speed"}
    # The overlay carries a hazard-adjusted advisory recomputed from the adjusted
    # score; it never reads lower than the base advisory's level.
    adjusted_advisory = ctx["advisory"]
    assert adjusted_advisory["risk_score"] == pytest.approx(ctx["adjusted_risk_score"], abs=1e-4)
    assert adjusted_advisory["level_index"] >= base_advisory["level_index"]
    assert adjusted_advisory["message"]


def test_advisory_point_context_absent_when_not_requested():
    client = TestClient(MODULE.api)
    payload = client.get(
        "/v1/advisory/point?lat=34.0335&lon=-118.2487&day_of_week=3&hour=8&month=9"
    ).json()
    assert payload.get("context") is None  # opt-in only

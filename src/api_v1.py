"""Public, versioned ``/v1`` road-risk API.

The router is built from an injected :class:`V1Dependencies` bundle rather than
importing ``main`` directly, so this module has no dependency cycle with the web
app and stays straightforward to test. ``main`` constructs the dependencies from
its already-loaded model/overlay/provider objects and includes the router.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hmac
import io
import json
import math
from typing import Callable, Sequence

from fastapi import APIRouter, Header, HTTPException, Query, Response
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field
import requests

import advisory
import advisory_messages
import api_keys
import crash_costs
import datasets as datasets_catalog
import evacuation
import empirical_bayes
import exposure
import facilities
import grant_html
import hazard_overlay
import impact
import model_card
import notify
import program_builder
import source_catalog
import traffic_speed
import trends
import work_zones
import validation
from live_weather import LiveWeatherProviderError
import region_index
import regions
from segment_support import coords_from_json
import risk_eval
import segment_runtime
import sun_glare
from watch_store import public_view

API_VERSION = "1.0"
RISK_LEVELS = ["low", "moderate", "high", "extreme"]
DEFAULT_RISK_THRESHOLDS = {"moderate": 0.10, "high": 0.25, "extreme": 0.45}
UNITS = {
    "temperature": "celsius",
    "wind_speed": "meters_per_second",
    "distance": "kilometers",
    "risk_score": "probability_0_1",
}

MAX_ROUTE_WAYPOINTS = 1000
MAX_COMPARE_ROUTES = 5


class WeatherBlock(BaseModel):
    temp_c: float
    dewpoint_c: float
    relative_humidity_pct: float
    wind_speed_mps: float
    wet_hour: float
    summary: str


class ExplanationFactor(BaseModel):
    factor: str
    contribution: float
    direction: str


class Explanation(BaseModel):
    baseline_risk: float
    risk_score: float
    factors: list[ExplanationFactor]


class PointRisk(BaseModel):
    model_version: str
    cell_id: str
    lat: float
    lon: float
    local_day_of_week: int
    local_hour: int
    month: int
    historical_cell_events: int
    historical_same_hour_events: int
    in_coverage: bool
    confidence: float
    risk_score: float
    risk_level: str
    weather_source: str
    weather: WeatherBlock
    hazards: dict | None = None
    live_provider: str | None = None
    live_provider_label: str | None = None
    target_timestamp_local: str | None = None
    forecast_hours: int | None = None
    explanation: Explanation | None = None
    context: dict | None = None


class HealthResponse(BaseModel):
    service: str
    status: str
    api_version: str
    model_version: str
    model_ready: bool


class HourMark(BaseModel):
    hour_of_week: int
    label: str
    risk_score: float


class WeeklyPoint(BaseModel):
    model_version: str
    cell_id: str
    lat: float
    lon: float
    month: int
    frame_labels: list[str]
    risk_by_hour_of_week: list[float]
    safest: HourMark
    riskiest: HourMark


class RouteRequest(BaseModel):
    waypoints: list[list[float]] | None = None
    geojson: dict | None = None
    mode: str = "climatology"
    day_of_week: int = Field(1, ge=1, le=7)
    hour: int = Field(0, ge=0, le=23)
    month: int = Field(1, ge=1, le=12)
    forecast_hours: int = Field(0, ge=0, le=48)
    provider: str = "auto"
    sample_spacing_km: float = 2.0
    glare_datetime: str | None = None


class RouteStep(BaseModel):
    lat: float
    lon: float
    distance_km: float
    risk_score: float
    risk_level: str
    cell_id: str
    hazards: dict | None = None
    sun_glare: dict | None = None
    local_hour: int | None = None
    context: dict | None = None


class RouteRisk(BaseModel):
    mode: str
    model_version: str
    distance_km: float
    sample_count: int
    sample_spacing_km: float
    route_risk_score_mean: float
    route_risk_score_max: float
    route_risk_level: str
    high_risk_fraction: float
    riskiest_point: RouteStep
    steps: list[RouteStep]
    live_provider: str | None = None
    glare_segments: int | None = None
    context: dict | None = None


class RouteCandidate(BaseModel):
    waypoints: list[list[float]] | None = None
    geojson: dict | None = None
    label: str | None = None


class RouteCompareRequest(BaseModel):
    routes: list[RouteCandidate] = Field(min_length=2, max_length=MAX_COMPARE_ROUTES)
    mode: str = "climatology"
    day_of_week: int = Field(1, ge=1, le=7)
    hour: int = Field(0, ge=0, le=23)
    month: int = Field(1, ge=1, le=12)
    forecast_hours: int = Field(0, ge=0, le=48)
    provider: str = "auto"
    sample_spacing_km: float = 2.0
    objective: str = "mean"


class WatchCreateRequest(BaseModel):
    kind: str
    params: dict = Field(default_factory=dict)
    threshold_level: str = "high"
    channel: str = "poll"
    webhook_url: str | None = None
    email: str | None = None
    cooldown_minutes: int = Field(60, ge=0, le=1440)


class WatchUpdateRequest(BaseModel):
    active: bool


class ApiKeyCreateRequest(BaseModel):
    tier: str = api_keys.DEFAULT_TIER
    label: str | None = Field(None, max_length=200)


class ValidationRequest(BaseModel):
    dataset: str
    records: list[dict] = Field(default_factory=list)


class EBSite(BaseModel):
    site_id: str | None = None
    observed_before: float = Field(..., ge=0, description="recorded crashes in the before period")
    observed_after: float = Field(..., ge=0, description="recorded crashes in the after period")
    predicted_before: float = Field(..., gt=0, description="SPF-predicted crashes, before period")
    predicted_after: float = Field(..., ge=0, description="SPF-predicted crashes, after period")
    overdispersion: float | None = Field(None, gt=0, description="SPF overdispersion k (per-site)")


class BeforeAfterRequest(BaseModel):
    sites: list[EBSite] = Field(..., min_length=1, max_length=5000)
    overdispersion: float | None = Field(
        None, gt=0, description="default SPF overdispersion k for sites without their own"
    )


class CandidateProject(BaseModel):
    project_id: str | None = None
    name: str | None = None
    segment_id: str | None = Field(None, description="HIN segment id, if the project is a segment")
    lat: float | None = Field(None, ge=-90.0, le=90.0)
    lon: float | None = Field(None, ge=-180.0, le=180.0)
    countermeasure_id: str | None = None
    countermeasure: str | None = Field(None, description="treatment name, for the export")
    treatment_cost: float = Field(..., gt=0, description="install/construction cost (USD)")
    annual_crashes_reduced: float | None = Field(
        None, ge=0, description="average annual crashes the treatment avoids"
    )
    expected_annual_crashes: float | None = Field(
        None, ge=0, description="baseline annual crashes (used with cmf if reduction not given)"
    )
    cmf: float | None = Field(None, gt=0, description="crash modification factor of the treatment")
    crash_cost: float | None = Field(None, gt=0, description="per-crash cost override (USD)")
    svi_percentile: float | None = Field(None, ge=0, le=1, description="CDC/ATSDR SVI percentile 0-1")
    disadvantaged: bool = Field(False, description="Justice40 disadvantaged community")


class ProgramBuildRequest(BaseModel):
    candidates: list[CandidateProject] = Field(..., min_length=1, max_length=5000)
    budget: float | None = Field(None, gt=0, description="total funds available (USD); omit for no cap")
    svi_weight: float = Field(1.0, ge=0, le=10, description="how strongly SVI boosts priority")
    disadvantaged_boost: float = Field(0.5, ge=0, le=10, description="extra priority for a Justice40 tract")
    min_benefit_cost_ratio: float = Field(1.0, ge=0, description="cost-effectiveness screen (BCR floor)")
    service_life_years: int | None = Field(None, ge=1, le=100)
    discount_rate: float | None = Field(None, ge=0, le=1)
    crash_cost: float | None = Field(None, gt=0, description="default per-crash cost (USD)")
    max_projects: int | None = Field(None, ge=1, le=5000, description="optional cap on funded projects")


class TrendSeriesRequest(BaseModel):
    series: list[float] = Field(..., min_length=3, max_length=100, description="yearly crash counts, oldest first")
    years: list[int] | None = Field(None, description="optional year labels aligned to series")
    recent_years: int = Field(3, ge=1, le=50, description="size of the recent window")
    hot_threshold: float | None = Field(None, ge=0, description="absolute level at/above which a year is 'hot'")
    alpha: float = Field(0.05, gt=0, lt=1, description="significance level for the trend test")


class TrendLocation(BaseModel):
    location_id: str | None = None
    name: str | None = None
    lat: float | None = Field(None, ge=-90.0, le=90.0)
    lon: float | None = Field(None, ge=-180.0, le=180.0)
    series: list[float] = Field(..., min_length=1, max_length=100, description="yearly crash counts, oldest first")


class TrendHotspotsRequest(BaseModel):
    locations: list[TrendLocation] = Field(..., min_length=1, max_length=20000)
    recent_years: int = Field(3, ge=1, le=50)
    hot_quantile: float = Field(0.9, gt=0, lt=1, description="cross-sectional 'hot' cutoff per year")
    hot_threshold: float | None = Field(None, ge=0, description="absolute 'hot' level (overrides hot_quantile)")
    alpha: float = Field(0.05, gt=0, lt=1)
    top_n: int = Field(50, ge=1, le=5000)
    rising_only: bool = Field(False, description="keep only new/intensifying/emerging locations")


MAX_VALIDATION_RECORDS = 50000


@dataclass
class V1Dependencies:
    service_name: str
    model_version: str
    model_ready: bool
    coverage: dict
    frame_labels: list[str]
    risk_quantiles: object
    provider_statuses: Callable[[], Sequence]
    provider_choices: list[str]
    rate_limit_per_min: int | None
    predict_point: Callable[..., dict]
    predict_point_live: Callable[..., dict]
    explain_point: Callable[[dict], dict]
    h3_resolution: int
    model_metrics: dict
    model_report_loader: Callable[[], dict]
    risk_cube: object
    watch_store_provider: Callable[[], object]
    grant_provider: Callable[[], object]
    equity_provider: Callable[..., dict]
    equity_overlay_provider: Callable[[], object]
    equity_vintage: dict
    countermeasure_provider: Callable[[], object]
    countermeasure_meta: dict
    cell_weekly_profile_provider: Callable[..., object]
    region_weekly_profile_provider: Callable[..., object]
    facility_provider: Callable[[], object]
    aadt_provider: Callable[[], object]
    vru_provider: Callable[[], object]
    work_zone_provider: Callable[[], object]
    traffic_speed_provider: Callable[[], object]
    # API keys / tiering (Horizon 4). Opt-in: disabled unless main wires a store.
    api_keys_enabled: bool = False
    api_key_require: bool = False
    api_key_store_provider: Callable[[], object] | None = None
    api_key_usage_provider: Callable[[], object] | None = None
    api_key_tiers: dict = field(default_factory=lambda: dict(api_keys.TIERS))
    api_key_admin_token: str | None = None
    # Model-card metadata derived from the model bundle (for /v1/model/card).
    model_card_metadata: dict = field(default_factory=dict)


def _effective_thresholds(risk_quantiles: object) -> dict[str, float]:
    if (
        isinstance(risk_quantiles, (list, tuple))
        and len(risk_quantiles) >= 3
        and all(isinstance(value, (int, float)) for value in risk_quantiles[:3])
    ):
        low_cut, mid_cut, high_cut = (float(value) for value in risk_quantiles[:3])
        return {"moderate": low_cut, "high": mid_cut, "extreme": high_cut}
    return dict(DEFAULT_RISK_THRESHOLDS)


def _extract_route_points(body: RouteRequest) -> list[tuple[float, float]]:
    """Return the route as ``[(lon, lat), ...]`` from waypoints or a GeoJSON LineString."""
    raw: object = None
    if body.geojson is not None:
        geometry = body.geojson
        if geometry.get("type") == "Feature":
            geometry = geometry.get("geometry") or {}
        if geometry.get("type") != "LineString":
            raise HTTPException(
                status_code=422,
                detail="geojson must be a LineString (optionally wrapped in a Feature)",
            )
        raw = geometry.get("coordinates")
    elif body.waypoints is not None:
        raw = body.waypoints

    if not isinstance(raw, list) or len(raw) < 2:
        raise HTTPException(
            status_code=422,
            detail="provide at least 2 waypoints as [lon, lat] pairs (or a GeoJSON LineString)",
        )
    if len(raw) > MAX_ROUTE_WAYPOINTS:
        raise HTTPException(status_code=422, detail=f"too many waypoints (> {MAX_ROUTE_WAYPOINTS})")

    points: list[tuple[float, float]] = []
    for pair in raw:
        if not isinstance(pair, (list, tuple)) or len(pair) < 2:
            raise HTTPException(status_code=422, detail="each waypoint must be a [lon, lat] pair")
        lon, lat = float(pair[0]), float(pair[1])
        if not (-180.0 <= lon <= 180.0 and -90.0 <= lat <= 90.0):
            raise HTTPException(status_code=422, detail=f"waypoint out of range: [{lon}, {lat}]")
        points.append((lon, lat))
    return points


def _area_geojson(result: dict) -> dict:
    features = []
    for segment in result.get("segments", []):
        coords = coords_from_json(segment.get("coords_json", "[]"))
        features.append(
            {
                "type": "Feature",
                "geometry": {
                    "type": "LineString",
                    "coordinates": [[float(lon), float(lat)] for lon, lat in coords],
                },
                "properties": {
                    "segment_id": segment.get("segment_id"),
                    "name": segment.get("fullname"),
                    "segment_idx": segment.get("segment_idx"),
                    "risk_score": segment.get("risk_score"),
                    "weather_provider": segment.get("weather_provider"),
                    "target_timestamp_local": segment.get("target_timestamp_local"),
                },
            }
        )
    return {
        "type": "FeatureCollection",
        "count": result.get("count", len(features)),
        "features": features,
    }


def _validate_watch_params(kind: str, params: dict) -> dict:
    """Normalize/validate watch geometry params; raises 422 on bad shapes."""
    params = dict(params or {})
    try:
        if kind in ("point", "vru"):
            # 'vru' watches the pedestrian/cyclist layer at the same geometry as a
            # 'point' watch (a single lat/lon), just against a different model.
            lat, lon = float(params["lat"]), float(params["lon"])
            if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
                raise ValueError("lat/lon out of range")
            normalized = {"lat": lat, "lon": lon}
            normalized["forecast_hours"] = int(params.get("forecast_hours", 0))
            if not (0 <= normalized["forecast_hours"] <= 48):
                raise ValueError("forecast_hours must be 0-48")
        elif kind == "route":
            candidate = RouteCandidate(
                waypoints=params.get("waypoints"), geojson=params.get("geojson")
            )
            points = _extract_route_points(candidate)
            spacing = float(params.get("sample_spacing_km", 2.0))
            if not (risk_eval.MIN_SPACING_KM <= spacing <= risk_eval.MAX_SPACING_KM):
                raise ValueError("sample_spacing_km out of range")
            normalized = {
                "waypoints": [[lon, lat] for lon, lat in points],
                "sample_spacing_km": spacing,
                "forecast_hours": int(params.get("forecast_hours", 0)),
            }
        elif kind == "area":
            normalized = {
                key: float(params[key]) for key in ("min_lat", "max_lat", "min_lon", "max_lon")
            }
            if not (
                -90.0 <= normalized["min_lat"] <= normalized["max_lat"] <= 90.0
                and -180.0 <= normalized["min_lon"] <= normalized["max_lon"] <= 180.0
            ):
                raise ValueError("bounding box out of range")
            normalized["limit"] = max(1, min(1000, int(params.get("limit", 100))))
            normalized["forecast_hours"] = int(params.get("forecast_hours", 0))
        elif kind == "region":
            region_id = str(params.get("region_id", "")).strip().lower()
            if regions.get_region(region_id) is None:
                raise ValueError(f"unknown region_id: {region_id or '(missing)'}")
            normalized = {
                "region_id": region_id,
                "forecast_hours": int(params.get("forecast_hours", 0)),
            }
        else:
            raise ValueError("kind must be 'point', 'vru', 'route', 'area', or 'region'")
        # Forecast-horizon watches scan the next N hours and alert ahead of time;
        # 0 (the default) keeps the single-shot "evaluate now" behavior.
        normalized["horizon_hours"] = int(params.get("horizon_hours", 0))
        if not (0 <= normalized["horizon_hours"] <= 48):
            raise ValueError("horizon_hours must be 0-48")
        # Optional dynamic-hazard screening overlay as the breach basis: the watch
        # fires on the work-zone/traffic-speed-adjusted risk, not the raw model
        # score. Point-specific, so only point watches accept it.
        if params.get("context"):
            if kind != "point":
                raise ValueError("context overlay is only supported for point watches")
            normalized["context"] = True
    except HTTPException:
        raise
    except (KeyError, TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=f"invalid {kind} watch params: {exc}") from exc

    normalized["provider"] = str(params.get("provider", "auto")).strip().lower()
    return normalized


def _annotate_route_glare(steps: list[dict], glare_datetime: str | None) -> int | None:
    """Attach per-step sun-glare when a UTC datetime is supplied; return the count."""
    if not glare_datetime:
        return None
    try:
        when = sun_glare.parse_utc(glare_datetime)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=f"invalid glare_datetime: {exc}") from exc

    glare_count = 0
    last_bearing = 0.0
    for index, step in enumerate(steps):
        if index + 1 < len(steps):
            nxt = steps[index + 1]
            last_bearing = sun_glare.bearing_deg(step["lat"], step["lon"], nxt["lat"], nxt["lon"])
        assessment = sun_glare.glare_assessment(step["lat"], step["lon"], when, last_bearing)
        step["sun_glare"] = assessment
        if assessment["glare"]:
            glare_count += 1
    return glare_count


_HAZARD_DRIVER_PHRASES = {
    "ice": "icy roads",
    "fog": "reduced visibility (fog)",
    "wet": "wet roads",
}


def _model_unavailable_result(lat, lon, day_of_week, hour, month) -> dict:
    """A degraded prediction stub for when the model bundle is absent.

    Lets /v1/advisory/point degrade to an out-of-coverage "Low" reading (as
    /v1/advisory/region and /national already do via the all-zero profile) instead
    of surfacing the model's RuntimeError as an HTTP 500.
    """
    return {
        "risk_score": 0.0,
        "in_coverage": False,
        "cell_id": None,
        "month": int(month),
        "local_day_of_week": int(day_of_week),
        "local_hour": int(hour),
        "weather": None,
        "weather_source": "unavailable",
        "hazards": None,
    }


MAX_CORRIDOR_EQUITY_SAMPLES = 20


def _corridor_vru_summary(vru_layer, sampled: list, month: int, frame_idx: int) -> dict:
    """Worst relative pedestrian/cyclist (VRU) level along a corridor.

    Each sampled point is read relative to that point's own VRU weekly normal — not
    its absolute score, which saturates across a metro (negative sampling) and is not
    comparable to the all-crash score. The VRU layer is climatological per H3 cell, so
    points sharing a cell share a weekly profile; each distinct cell's profile is
    computed once. Returns the single most-elevated point (max relative level) and
    where it sits. Degrades to out-of-coverage (all-zero profiles) with no VRU bundle.
    """
    profiles_by_cell: dict = {}
    worst = None
    in_coverage = False
    for step_index, step in enumerate(sampled or []):
        lat = float(step["lat"])
        lon = float(step["lon"])
        key = vru_layer.cell_key(lat, lon)
        if key not in profiles_by_cell:
            profiles_by_cell[key] = vru_layer.weekly_profile(lat, lon, month=month)
        profile = profiles_by_cell[key]
        if any(sample > 0.0 for sample in profile):
            in_coverage = True
        value = profile[frame_idx] if 0 <= frame_idx < len(profile) else 0.0
        block = advisory.relative_advisory(float(value), profile)
        rank = (block.get("level_index", 0), block.get("percentile") or 0.0, float(value))
        if worst is None or rank > worst[0]:
            worst = (
                rank,
                {
                    "risk_score": round(float(value), 6),
                    "advisory": block,
                    "lat": lat,
                    "lon": lon,
                    "step_index": step_index,
                },
            )
    result = {
        "in_coverage": in_coverage,
        "samples_evaluated": len(sampled or []),
        "cells_evaluated": len([key for key in profiles_by_cell if key is not None]),
        "target": vru_layer.target,
        "model_version": vru_layer.model_version,
        "worst": None,
    }
    if worst is not None:
        block = worst[1]["advisory"]
        block["message"] = advisory_messages.compose(block, frame_idx=frame_idx)
        result["worst"] = worst[1]
    return result


def _corridor_equity_summary(records) -> dict:
    """Aggregate equity records sampled along a route into a corridor rollup."""
    sampled = 0
    disadvantaged = 0
    max_svi = None
    for record in records or []:
        if not isinstance(record, dict):
            continue
        sampled += 1
        if record.get("disadvantaged"):
            disadvantaged += 1
        svi = _safe_float(record.get("svi_percentile"))
        if svi is not None and (max_svi is None or svi > max_svi):
            max_svi = svi
    return {
        "sampled_points": sampled,
        "disadvantaged_points": disadvantaged,
        "disadvantaged_fraction": round(disadvantaged / sampled, 4) if sampled else 0.0,
        "max_svi_percentile": round(max_svi, 4) if max_svi is not None else None,
    }


def _advisory_drivers(result) -> list[str]:
    """Human-readable advisory drivers from a prediction's hazard labels."""
    if not isinstance(result, dict):
        return []
    hazards = result.get("hazards")
    labels = hazards.get("labels") if isinstance(hazards, dict) else None
    if not isinstance(labels, list):
        return []
    drivers: list[str] = []
    for label in labels:
        text = str(label).strip()
        if text:
            drivers.append(_HAZARD_DRIVER_PHRASES.get(text, text))
    return drivers


# Leading characters a spreadsheet may interpret as a formula (CSV injection).
_CSV_INJECTION_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def _csv_safe(value):
    """Neutralize CSV formula injection by quoting a formula-leading string cell."""
    if isinstance(value, str) and value[:1] in _CSV_INJECTION_PREFIXES:
        return "'" + value
    return value


def _records_to_csv(records: list[dict]) -> str:
    """Flatten a list of record dicts to CSV; nested values are JSON-encoded."""
    if not records:
        return ""
    fields: list[str] = []
    seen: set = set()
    for record in records:
        if not isinstance(record, dict):
            continue
        for key in record:
            if key not in seen:
                seen.add(key)
                fields.append(key)
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    for record in records:
        if not isinstance(record, dict):
            continue
        row = {
            key: (json.dumps(value) if isinstance(value, (dict, list)) else _csv_safe(value))
            for key, value in record.items()
        }
        writer.writerow(row)
    return buffer.getvalue()


def _records_to_geojson(records: list[dict]) -> dict:
    """Point FeatureCollection from records carrying ``lat``/``lon`` (others skipped)."""
    features = []
    for record in records:
        if not isinstance(record, dict):
            continue
        lat = _safe_float(record.get("lat"))
        lon = _safe_float(record.get("lon"))
        if lat is None or lon is None:
            continue
        properties = {key: value for key, value in record.items() if key not in ("lat", "lon")}
        features.append(
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [lon, lat]},
                "properties": properties,
            }
        )
    return {"type": "FeatureCollection", "count": len(features), "features": features}


def _advisory_national_geojson(regions_indexed: list[dict], geometry_kind: str) -> dict:
    """FeatureCollection of per-region advisories (centroid points or bbox polygons)."""
    features = []
    for entry in regions_indexed:
        bbox = entry.get("bbox")
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            continue
        try:
            min_lat, max_lat, min_lon, max_lon = (float(x) for x in bbox)
        except (TypeError, ValueError):
            continue
        advisory_block = entry.get("advisory") or {}
        properties = {
            "region_id": entry.get("region_id"),
            "region_name": entry.get("region_name"),
            "risk_score": entry.get("risk_score"),
            "percentile": advisory_block.get("percentile"),
            "level": advisory_block.get("level"),
            "level_index": advisory_block.get("level_index"),
            "color": advisory_block.get("color"),
            "advice": advisory_block.get("advice"),
        }
        if geometry_kind == "bbox":
            geometry = {
                "type": "Polygon",
                "coordinates": [
                    [
                        [min_lon, min_lat],
                        [max_lon, min_lat],
                        [max_lon, max_lat],
                        [min_lon, max_lat],
                        [min_lon, min_lat],
                    ]
                ],
            }
        else:
            geometry = {
                "type": "Point",
                "coordinates": [
                    round((min_lon + max_lon) / 2.0, 6),
                    round((min_lat + max_lat) / 2.0, 6),
                ],
            }
        features.append({"type": "Feature", "geometry": geometry, "properties": properties})
    return {"type": "FeatureCollection", "features": features}


def _sample_risk_grid(cube, coverage: dict, frame_idx: int, bbox, max_cells: int, min_risk: float) -> list[dict]:
    """Sample the climatological risk grid for a frame within a bbox (bounded)."""
    frames = len(cube)
    if frames == 0:
        return []
    frame_idx = max(0, min(frames - 1, int(frame_idx)))
    frame = cube[frame_idx]
    height = len(frame)
    width = len(frame[0]) if height else 0
    if height == 0 or width == 0:
        return []

    lat_min = float(coverage.get("lat_min", -90.0))
    lat_max = float(coverage.get("lat_max", 90.0))
    lon_min = float(coverage.get("lon_min", -180.0))
    lon_max = float(coverage.get("lon_max", 180.0))
    lat_span = (lat_max - lat_min) or 1.0
    lon_span = (lon_max - lon_min) or 1.0
    row_denom = (height - 1) or 1
    col_denom = (width - 1) or 1
    qmin_lat, qmax_lat, qmin_lon, qmax_lon = bbox

    def _clip(value, hi):
        return max(0, min(hi, int(value)))

    # ceil on the min-lat/min-lon (north/left) edge and floor on the other so
    # every sampled cell centre stays within the requested bbox.
    row_top = _clip(math.ceil((lat_max - qmax_lat) / lat_span * row_denom), height - 1)
    row_bottom = _clip(math.floor((lat_max - qmin_lat) / lat_span * row_denom), height - 1)
    col_left = _clip(math.ceil((qmin_lon - lon_min) / lon_span * col_denom), width - 1)
    col_right = _clip(math.floor((qmax_lon - lon_min) / lon_span * col_denom), width - 1)
    if row_top > row_bottom or col_left > col_right:
        return []

    total = (row_bottom - row_top + 1) * (col_right - col_left + 1)
    stride = max(1, int(math.ceil(math.sqrt(total / max_cells)))) if total > max_cells else 1

    cells: list[dict] = []
    for row in range(row_top, row_bottom + 1, stride):
        lat = lat_max - (row / row_denom) * lat_span
        frame_row = frame[row]
        for col in range(col_left, col_right + 1, stride):
            risk = float(frame_row[col])
            if risk < min_risk:
                continue
            lon = lon_min + (col / col_denom) * lon_span
            cells.append({"lat": round(lat, 5), "lon": round(lon, 5), "risk": round(risk, 4)})
    return cells


def _heatmap_geojson(result: dict) -> dict:
    return {
        "type": "FeatureCollection",
        "frame_idx": result["frame_idx"],
        "frame_label": result["frame_label"],
        "features": [
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [cell["lon"], cell["lat"]]},
                "properties": {"risk": cell["risk"]},
            }
            for cell in result["cells"]
        ],
    }


def _compare_geojson(result: dict) -> dict:
    features = []
    for candidate in result["candidates"]:
        features.append(
            {
                "type": "Feature",
                "geometry": {
                    "type": "LineString",
                    "coordinates": [[step["lon"], step["lat"]] for step in candidate["steps"]],
                },
                "properties": {
                    "index": candidate["index"],
                    "label": candidate["label"],
                    "rank": candidate["rank"],
                    "recommended": candidate["recommended"],
                    "distance_km": candidate["distance_km"],
                    "route_risk_score_mean": candidate["route_risk_score_mean"],
                    "route_risk_score_max": candidate["route_risk_score_max"],
                    "route_risk_level": candidate["route_risk_level"],
                    "high_risk_fraction": candidate["high_risk_fraction"],
                    **({"context": candidate["context"]} if candidate.get("context") else {}),
                },
            }
        )
    return {
        "type": "FeatureCollection",
        "objective": result["objective"],
        "ranking_basis": result.get("ranking_basis", "base"),
        "recommended_index": result["recommended_index"],
        "features": features,
    }


def _evacuation_geojson(result: dict) -> dict:
    """LineString per evacuation route (origin -> egress), safest flagged."""
    features = []
    for route in result.get("routes", []):
        steps = route.get("steps") or []
        coordinates = [[step["lon"], step["lat"]] for step in steps]
        destination = route.get("destination") or {}
        features.append(
            {
                "type": "Feature",
                "geometry": {"type": "LineString", "coordinates": coordinates},
                "properties": {
                    "rank": route.get("rank"),
                    "recommended": route.get("recommended"),
                    "compass": destination.get("compass"),
                    "destination_name": destination.get("name"),
                    "destination_kind": destination.get("kind"),
                    "distance_km": route.get("distance_km"),
                    "route_risk_score_mean": route.get("route_risk_score_mean"),
                    "route_risk_score_max": route.get("route_risk_score_max"),
                    "route_risk_level": route.get("route_risk_level"),
                    "high_risk_fraction": route.get("high_risk_fraction"),
                },
            }
        )
    return {
        "type": "FeatureCollection",
        "mode": result.get("mode"),
        "target": result.get("target"),
        "recommended_index": result.get("recommended_index"),
        "features": features,
    }


def _hotspots_geojson(result: dict) -> dict:
    features = []
    for segment in result.get("segments", []):
        coords = coords_from_json(segment.get("coords_json", "[]"))
        features.append(
            {
                "type": "Feature",
                "geometry": {
                    "type": "LineString",
                    "coordinates": [[float(lon), float(lat)] for lon, lat in coords],
                },
                "properties": {
                    "segment_id": segment.get("segment_id"),
                    "name": segment.get("fullname"),
                    "risk_score": segment.get("risk_score"),
                    "baseline_score": segment.get("baseline_score"),
                    "delta": segment.get("delta"),
                    "weather_provider": segment.get("weather_provider"),
                },
            }
        )
    return {
        "type": "FeatureCollection",
        "count": result.get("count", len(features)),
        "rank_by": result.get("rank_by"),
        "features": features,
    }


def _route_geojson(result: dict) -> dict:
    steps = result["steps"]
    properties = {
        "mode": result["mode"],
        "model_version": result["model_version"],
        "distance_km": result["distance_km"],
        "route_risk_score_mean": result["route_risk_score_mean"],
        "route_risk_score_max": result["route_risk_score_max"],
        "route_risk_level": result["route_risk_level"],
        "high_risk_fraction": result["high_risk_fraction"],
        "risk_scores": [step["risk_score"] for step in steps],
        "risk_levels": [step["risk_level"] for step in steps],
        "distances_km": [step["distance_km"] for step in steps],
    }
    if result.get("context"):
        properties["context"] = result["context"]
        properties["adjusted_risk_scores"] = [
            (step.get("context") or {}).get("adjusted_risk_score") for step in steps
        ]
        properties["adjusted_risk_levels"] = [
            (step.get("context") or {}).get("adjusted_risk_level") for step in steps
        ]
    return {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": {
                    "type": "LineString",
                    "coordinates": [[step["lon"], step["lat"]] for step in steps],
                },
                "properties": properties,
            }
        ],
    }


def _safe_float(value) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _grants_hin_geojson(corridors: list[dict]) -> dict:
    """Point features at HIN corridor centroids (the grant report stores no line
    geometry); all non-coordinate fields become feature properties. Corridors
    that are malformed (non-dict, or missing/non-numeric centroid) are skipped so
    a bad dropped-in file degrades rather than 500s."""
    features = []
    for corridor in corridors:
        if not isinstance(corridor, dict):
            continue
        lat = _safe_float(corridor.get("center_lat"))
        lon = _safe_float(corridor.get("center_lon"))
        if lat is None or lon is None:
            continue
        features.append(
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [lon, lat]},
                "properties": {
                    key: value
                    for key, value in corridor.items()
                    if key not in ("center_lat", "center_lon")
                },
            }
        )
    return {"type": "FeatureCollection", "count": len(features), "features": features}


def _equity_hotspots_geojson(records: list[dict]) -> dict:
    """Point features at equity-hotspot segment centroids. A record with a
    missing/non-numeric centroid is skipped so a bad overlay degrades, not 500s."""
    features = []
    for record in records:
        lat = _safe_float(record.get("center_lat"))
        lon = _safe_float(record.get("center_lon"))
        if lat is None or lon is None:
            continue
        features.append(
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [lon, lat]},
                "properties": {
                    key: value
                    for key, value in record.items()
                    if key not in ("center_lat", "center_lon")
                },
            }
        )
    return {"type": "FeatureCollection", "count": len(features), "features": features}


_SVI_FILL = {
    "low": "#2c7bb6",
    "moderate": "#abd9e9",
    "high": "#fdae61",
    "very_high": "#d7191c",
    "unknown": "#cccccc",
}


def _equity_choropleth_geojson(records: list[dict], geometry_of=None) -> dict:
    """Tract equity choropleth. Uses each tract's polygon when ``geometry_of``
    (geoid -> GeoJSON geometry) is supplied, else a centroid Point. Adds a
    simplestyle ``fill`` colour keyed to the SVI band."""
    features = []
    for record in records:
        geometry = geometry_of(record["tract_geoid"]) if geometry_of else None
        if geometry is None:
            lat = _safe_float(record.get("center_lat"))
            lon = _safe_float(record.get("center_lon"))
            if lat is None or lon is None:
                continue
            geometry = {"type": "Point", "coordinates": [lon, lat]}
        properties = {
            key: value for key, value in record.items() if key not in ("center_lat", "center_lon")
        }
        properties["fill"] = _SVI_FILL.get(record.get("svi_category"), _SVI_FILL["unknown"])
        features.append({"type": "Feature", "geometry": geometry, "properties": properties})
    return {"type": "FeatureCollection", "count": len(features), "features": features}


def _countermeasure_hotspots_geojson(hotspots: list[dict]) -> dict:
    """Point features at hotspot centroids, carrying the recommended treatment."""
    features = []
    for hotspot in hotspots:
        lat = _safe_float(hotspot.get("center_lat"))
        lon = _safe_float(hotspot.get("center_lon"))
        if lat is None or lon is None:
            continue
        features.append(
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [lon, lat]},
                "properties": {
                    key: value
                    for key, value in hotspot.items()
                    if key not in ("center_lat", "center_lon")
                },
            }
        )
    return {"type": "FeatureCollection", "count": len(features), "features": features}


def build_v1_router(deps: V1Dependencies) -> APIRouter:
    router = APIRouter(prefix="/v1", tags=["v1"])

    def _validate_provider(provider: str) -> None:
        if provider.strip().lower() not in deps.provider_choices:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"unknown live weather provider '{provider}'; "
                    f"choose from {deps.provider_choices}"
                ),
            )

    @router.get("/health", response_model=HealthResponse, summary="API liveness check")
    def health(response: Response) -> dict:
        response.headers["Cache-Control"] = "no-store"
        return {
            "service": deps.service_name,
            "status": "ok",
            "api_version": API_VERSION,
            "model_version": deps.model_version,
            "model_ready": deps.model_ready,
        }

    @router.get("/meta", summary="Discovery: coverage, model, providers, limits")
    def meta(response: Response) -> dict:
        response.headers["Cache-Control"] = "public, max-age=300"
        providers = [
            {
                "name": status.name,
                "label": status.label,
                "paid": status.paid,
                "enabled": status.enabled,
                "configured": status.configured,
                "available": status.available,
            }
            for status in deps.provider_statuses()
        ]
        return {
            "service": deps.service_name,
            "api_version": API_VERSION,
            "model_version": deps.model_version,
            "model_ready": deps.model_ready,
            "model_metrics": deps.model_metrics,
            "coverage": deps.coverage,
            "timeline": {
                "type": "weekly_cycle",
                "frame_count": len(deps.frame_labels),
                "frame_labels": deps.frame_labels,
            },
            "risk_levels": RISK_LEVELS,
            "risk_thresholds": _effective_thresholds(deps.risk_quantiles),
            "live_providers": providers,
            "providers_accepted": deps.provider_choices,
            "units": UNITS,
            "rate_limit": {
                "scope": "per_api_key_or_client_ip" if deps.api_keys_enabled else "per_client_ip",
                "per_minute": deps.rate_limit_per_min,
                "enabled": deps.rate_limit_per_min is not None or deps.api_keys_enabled,
            },
            "api_keys": {
                "enabled": deps.api_keys_enabled,
                "require_key": deps.api_key_require,
                "auth_header": api_keys.API_KEY_HEADER,
                "tiers": [
                    {
                        "name": name,
                        "label": spec.get("label"),
                        "rate_per_min": spec.get("rate_per_min"),
                        "daily_quota": spec.get("daily_quota"),
                        "issuable": bool(spec.get("issuable")),
                    }
                    for name, spec in (deps.api_key_tiers or {}).items()
                ],
                "self_endpoint": "/v1/keys/me",
                "admin_endpoints": [
                    "/v1/keys",
                    "/v1/keys/{id}",
                    "/v1/keys/{id}/revoke",
                ],
                "note": (
                    "Optional API keys with per-tier rate limits and daily quotas. "
                    "Disabled by default (anonymous access, IP rate limiting). When "
                    "enabled, present a key as the X-API-Key header (or Authorization: "
                    "Bearer) to get your tier's limits; GET /v1/keys/me reports your tier "
                    "and usage. Keys are minted by an operator (admin-token-gated) and "
                    "shown only once. Usage is metered per server instance."
                ),
            },
            "risk": {
                "enabled": deps.model_ready,
                "endpoints": [
                    "/v1/risk/point",
                    "/v1/risk/point/weekly",
                    "/v1/risk/route",
                    "/v1/risk/route/compare",
                    "/v1/risk/area",
                    "/v1/hotspots",
                    "/v1/heatmap",
                    "/v1/hazards/sun-glare",
                ],
                "formats": ["json", "geojson"],
                "context_overlay": {
                    "supported_endpoints": [
                        "/v1/risk/point",
                        "/v1/risk/route",
                        "/v1/risk/route/compare",
                    ],
                    "factors": ["work_zone", "traffic_speed"],
                },
                "note": (
                    "Core crash-risk scoring from the model: a single point, its "
                    "168-hour weekly climatology, a driving route and route "
                    "comparison, a map-area scan, ranked hotspots, a heatmap grid, "
                    "and a sun-glare hazard check. Climatological by default; name a "
                    "live weather provider for current conditions. Pass "
                    "context=true on the point/route endpoints to layer the "
                    "work-zone x traffic-speed hazard screening overlay. Scoring "
                    "requires the model to be loaded (see model_ready)."
                ),
            },
            "watches": {
                "enabled": True,
                "kinds": ["point", "vru", "route", "area", "region"],
                "channels": ["poll", "webhook", "email"],
                "threshold_levels": ["low", "moderate", "high", "extreme"],
                "email_configured": notify.email_configured(),
                "breach_basis": "relative_to_local_weekly_normal",
                "forecast_horizon_hours_max": 48,
                "hazard_context": {
                    "supported_kinds": ["point"],
                    "factors": ["work_zone", "traffic_speed"],
                },
                "endpoints": [
                    "/v1/watches",
                    "/v1/watches/{id}",
                ],
                "ui": "/alerts",
                "note": (
                    "Subscribe to proactive alerts: create a watch (POST /v1/watches), "
                    "poll or manage it with the per-watch token returned once at "
                    "creation. A separate scheduled evaluator scores each watch and "
                    "breaches on how unusual risk is for that place/time (relative to "
                    "its own weekly normal), not raw absolute risk. Set horizon_hours "
                    "(0-48) to be alerted ahead of time. A 'vru' watch tracks the "
                    "pedestrian/cyclist layer at a point (relative to that point's own "
                    "VRU weekly normal). Point watches may set "
                    "params.context=true to breach on the work-zone/traffic-speed "
                    "hazard-adjusted risk (the same screening overlay as "
                    "/v1/risk/point?context=true). Channels: poll (status only), "
                    "webhook (HMAC-signed), and email (requires a server SMTP relay; "
                    "email_configured reports whether one is set). The /alerts page is "
                    "a citizen-facing UI over these endpoints."
                ),
            },
            "grants": {
                "enabled": True,
                "jurisdictions": deps.grant_provider().count(),
                "endpoints": [
                    "/v1/grants/summary",
                    "/v1/grants/hin",
                    "/v1/grants/report",
                ],
                "formats": ["json", "geojson", "html"],
                "note": (
                    "SS4A / HSIP safety-analysis datasets per jurisdiction (High "
                    "Injury Network, systemic risk, crash summary, benefit-cost). "
                    "Query by GEOID (state / county / tract) or bounding box."
                ),
            },
            "equity": {
                "enabled": True,
                "segments": len(deps.equity_overlay_provider()),
                "endpoints": [
                    "/v1/equity/point",
                    "/v1/equity/hotspots",
                    "/v1/equity/summary",
                    "/v1/equity/choropleth",
                ],
                "formats": ["json", "geojson"],
                "data_vintage": deps.equity_vintage,
                "note": (
                    "Tract-level social vulnerability (CDC/ATSDR SVI) and Justice40 "
                    "disadvantaged status (CEJST) joined to road segments; SVI and "
                    "CEJST share 2010 census-tract boundaries."
                ),
            },
            "countermeasures": {
                "enabled": True,
                "segments": len(deps.countermeasure_provider()),
                "catalog_version": deps.countermeasure_meta.get("version"),
                "catalog_size": deps.countermeasure_meta.get("count"),
                "cmf_source": deps.countermeasure_meta.get("source"),
                "endpoints": [
                    "/v1/countermeasures/segment",
                    "/v1/countermeasures/hotspots",
                ],
                "formats": ["json", "geojson"],
                "note": (
                    "FHWA Proven Safety Countermeasures matched to High Injury Network "
                    "segments with Crash Modification Factor benefit-cost (representative "
                    "CMFs, not project-specific)."
                ),
            },
            "advisory": {
                "enabled": True,
                "basis": "relative_to_local_weekly_normal",
                "scale": advisory.relative_advisory_scale(),
                "region_count": len(regions.REGIONS),
                "regions": [
                    {"id": region["id"], "name": region["name"]}
                    for region in regions.list_regions()
                ],
                "endpoints": [
                    "/v1/advisory/point",
                    "/v1/advisory/region",
                    "/v1/advisory/national",
                ],
                "formats": ["json", "geojson"],
                "caveats": advisory_messages.caveats(),
                "note": (
                    "Road Risk Advisory ('AQI for driving'): a 5-level scale from a "
                    "location's risk percentile within its own 168-hour weekly "
                    "climatology, so levels reflect how unusual the current hour is "
                    "rather than absolute urban risk. Out-of-coverage or flat-climatology "
                    "locations fall back to an absolute scale."
                ),
            },
            "emergency": {
                "enabled": True,
                "facility_kinds": list(facilities.FACILITY_KINDS),
                "facility_count": len(deps.facility_provider()),
                "readiness_ratings": {
                    "good": "full facility coverage and at most moderate typical conditions",
                    "moderate": "partial coverage or elevated typical conditions",
                    "limited": "no hospital mapped, or extreme typical conditions",
                },
                "endpoints": [
                    "/v1/emergency/nearest-facility",
                    "/v1/emergency/evacuate",
                    "/v1/emergency/readiness",
                ],
                "formats": ["json", "geojson"],
                "note": (
                    "Evacuation support: nearest critical facilities (hospitals, fire "
                    "stations, shelters), safest egress routing (compass fan or toward "
                    "facilities, live storm scenarios via forecast_hours), and per-region "
                    "readiness. Facilities are a curated illustrative sample; distances "
                    "are straight-line."
                ),
            },
            "evaluation": {
                "enabled": True,
                "method": "empirical_bayes_before_after",
                "endpoints": ["/v1/evaluation/before-after"],
                "note": (
                    "Empirical-Bayes before/after countermeasure evaluation: supply "
                    "treated sites with observed and SPF-predicted crashes per period "
                    "to get a regression-to-the-mean-corrected CMF with a 95% CI."
                ),
            },
            "program": {
                "enabled": True,
                "method": "equity_weighted_benefit_cost_program",
                "selection_metric": program_builder.SELECTION_METRIC,
                "endpoints": ["/v1/program/build"],
                "cost_basis": crash_costs.COST_SOURCE,
                "note": (
                    "Equity-weighted benefit-cost program builder: bundle candidate "
                    "projects into a budget-constrained SS4A/HSIP program, ranked by "
                    "benefit per dollar weighted up for SVI / Justice40 communities. "
                    "Returns the funded set, deferred set, program rollups, and an "
                    "SS4A/HSIP-shaped export."
                ),
            },
            "trends": {
                "enabled": True,
                "method": "mann_kendall_emerging_hotspot",
                "endpoints": ["/v1/trends/series", "/v1/trends/hotspots"],
                "categories": list(trends.CATEGORIES),
                "note": (
                    "Crash-trend and emerging-hotspot analytics: post a per-location "
                    "yearly crash series to get a Mann-Kendall trend + Theil-Sen slope, "
                    "and classify/rank locations (new, intensifying, persistent, "
                    "diminishing, emerging) to find where crashes are rising."
                ),
            },
            "impact": {
                "enabled": True,
                "method": impact.METHOD,
                "endpoints": ["/v1/impact/summary"],
                "cost_basis": crash_costs.COST_SOURCE,
                "note": (
                    "Impact dashboard: a screening rollup of crashes averted, "
                    "investment targeted, and the estimated equity split if the "
                    "recommended countermeasures were applied across the High Injury "
                    "Network. Synthesizes the countermeasure, grant, and equity layers."
                ),
            },
            "traffic_speed": {
                "enabled": True,
                "speed_segments": len(deps.traffic_speed_provider()),
                "endpoints": ["/v1/speed/point"],
                "periods": ["peak", "offpeak"],
                "source": "npmrds",
                "note": (
                    "Congestion + speed-risk (U-shaped: heavy congestion and speeding "
                    "both elevate) from NPMRDS-style speeds. The shipped index is a "
                    "curated sample; build the real one with scripts/build_npmrds_index.py."
                ),
            },
            "work_zones": {
                "enabled": True,
                "active_now": len(deps.work_zone_provider().all(when=work_zones.utc_now())),
                "loaded_total": len(deps.work_zone_provider()),
                "endpoints": ["/v1/work-zones/near"],
                "source": "wzdx",
                "note": (
                    "Active work zones from a WZDx feed as a dynamic hazard, with a "
                    "screening risk multiplier by vehicle_impact. Coverage is uneven; "
                    "the shipped feed is a curated sample (build the real one with "
                    "scripts/download_wzdx.py + TRAFFIC_SAFETY_WZDX_PATH)."
                ),
            },
            "vru": {
                "enabled": deps.vru_provider().ready,
                "model_version": deps.vru_provider().model_version,
                "target": deps.vru_provider().target,
                "probability_calibration": deps.vru_provider().calibration,
                "endpoints": ["/v1/vru/point", "/v1/vru/point/weekly", "/v1/vru/card"],
                "note": (
                    "Pedestrian/cyclist crash-risk layer from FARS VRU-only history, "
                    "served alongside the all-crash model. Climatological; when the VRU "
                    "model is not installed the endpoints answer out-of-coverage (risk 0). "
                    "/v1/vru/card is this layer's own model card."
                ),
            },
            "exposure": {
                "enabled": True,
                "aadt_segments": len(deps.aadt_provider()),
                "endpoints": ["/v1/exposure/point"],
                "functional_classes": list(exposure.FUNCTIONAL_CLASS_AADT),
                "source": "fhwa_hpms",
                "note": (
                    "Traffic exposure (AADT) for crashes-per-VMT normalization: a nearby "
                    "mapped HPMS segment, else a functional-class default. The shipped "
                    "index is a curated illustrative sample; build the real one from an "
                    "HPMS extract with scripts/build_aadt_index.py."
                ),
            },
            "datasets": {
                "enabled": True,
                "count": len(datasets_catalog.DATASETS),
                "formats": sorted(
                    {fmt for dataset in datasets_catalog.DATASETS for fmt in dataset["formats"]}
                ),
                "endpoints": [
                    "/v1/datasets",
                    "/v1/datasets/{id}",
                    "/v1/datasets/{id}/download",
                ],
                "note": (
                    "Open catalog of the model/analysis outputs with upstream provenance; "
                    "materialized datasets support bulk download (json/geojson/csv)."
                ),
            },
            "validation": {
                "enabled": True,
                "data_endpoint": "/v1/validation/data",
                "model_report": "/v1/model/report",
                "schemas": sorted(validation.SCHEMAS),
                "note": (
                    "POST records to /v1/validation/data to check them against a dataset "
                    "schema; model calibration and backtest are at /v1/model/report."
                ),
            },
            "model_card": {
                "enabled": True,
                "framework": model_card.CARD_FRAMEWORK,
                "endpoint": "/v1/model/card",
                "note": (
                    "A structured model card (Mitchell et al. 2019): model details, "
                    "intended use and out-of-scope use, factors, metrics and decision "
                    "thresholds, training/evaluation data, ethical considerations, and "
                    "caveats. Read it before building on the risk scores."
                ),
            },
            "profile": {
                "enabled": True,
                "endpoints": ["/v1/profile/point", "/v1/profile/route"],
                "joins": ["advisory", "vru", "equity", "countermeasure", "nearest_facility"],
                "note": (
                    "One call joining the relative risk advisory, the pedestrian/cyclist "
                    "(VRU) reading (relative to the point's own VRU weekly normal), tract "
                    "equity, the nearest High Injury Network corridor + its treatment, and "
                    "the nearest facility for a location; /v1/profile/route extends this along "
                    "a drive (route risk summary, corridor equity rollup, the worst relative "
                    "VRU point along the corridor, and facilities at the trip ends). Fields "
                    "are null when a dataset is not loaded."
                ),
            },
            "docs_url": "/v1/docs",
        }

    @router.get("/model/report", summary="Model evaluation / calibration backtest report")
    def model_report(response: Response) -> dict:
        response.headers["Cache-Control"] = "public, max-age=300"
        return deps.model_report_loader()

    @router.get("/model/card", summary="Model card (transparency: details, use, metrics, caveats)")
    def model_card_endpoint(response: Response) -> dict:
        response.headers["Cache-Control"] = "public, max-age=300"
        return model_card.build_model_card(
            service_name=deps.service_name,
            target="all reported motor-vehicle crashes",
            model_version=deps.model_version,
            model_ready=deps.model_ready,
            metadata=deps.model_card_metadata,
            metrics=deps.model_metrics,
            report=deps.model_report_loader(),
            risk_thresholds=_effective_thresholds(deps.risk_quantiles),
            coverage=deps.coverage,
            frame_count=len(deps.frame_labels),
            caveats=advisory_messages.caveats(),
            data_sources={
                "training": source_catalog.resolve_sources(
                    ["us_accidents", "fars", "noaa_ncei"]
                ),
                "live": source_catalog.resolve_sources(["nws_api", "noaa_ncei"]),
            },
        )

    @router.post(
        "/evaluation/before-after",
        summary="Empirical-Bayes before/after safety evaluation (CMF with RTM correction)",
    )
    def evaluation_before_after(response: Response, body: BeforeAfterRequest) -> dict:
        response.headers["Cache-Control"] = "no-store"
        sites = []
        for site in body.sites:
            overdispersion = site.overdispersion if site.overdispersion is not None else body.overdispersion
            if overdispersion is None:
                raise HTTPException(
                    status_code=422,
                    detail="overdispersion (SPF k) is required per-site or as a request default",
                )
            sites.append(
                {
                    "site_id": site.site_id,
                    "observed_before": site.observed_before,
                    "observed_after": site.observed_after,
                    "predicted_before": site.predicted_before,
                    "predicted_after": site.predicted_after,
                    "overdispersion": overdispersion,
                }
            )

        result = empirical_bayes.before_after(sites)
        if result["status"] != "ok":
            raise HTTPException(
                status_code=422,
                detail="no valid sites to evaluate (check observed/predicted values)",
            )
        result["method"] = "empirical_bayes_before_after"
        result["caveats"] = [
            "Empirical-Bayes corrects for regression to the mean; results are only "
            "as good as the SPF predictions supplied.",
            "predicted_before/after must come from a Safety Performance Function "
            "calibrated to the jurisdiction; they carry traffic-volume and "
            "period-length changes between the before and after periods.",
            "A CMF < 1 means fewer crashes (a reduction); significant_95 is whether "
            "the 95% CI excludes 1.0.",
        ]
        return result

    @router.post(
        "/program/build",
        response_model=None,
        summary="Equity-weighted benefit-cost program builder (SS4A/HSIP bundle)",
    )
    def program_build(response: Response, body: ProgramBuildRequest) -> dict:
        response.headers["Cache-Control"] = "no-store"
        candidates = [
            {
                "project_id": c.project_id,
                "name": c.name,
                "segment_id": c.segment_id,
                "lat": c.lat,
                "lon": c.lon,
                "countermeasure_id": c.countermeasure_id,
                "countermeasure": c.countermeasure,
                "treatment_cost": c.treatment_cost,
                "annual_crashes_reduced": c.annual_crashes_reduced,
                "expected_annual_crashes": c.expected_annual_crashes,
                "cmf": c.cmf,
                "crash_cost": c.crash_cost,
                "svi_percentile": c.svi_percentile,
                "disadvantaged": c.disadvantaged,
            }
            for c in body.candidates
        ]
        result = program_builder.build_program(
            candidates,
            budget=body.budget,
            svi_weight=body.svi_weight,
            disadvantaged_boost=body.disadvantaged_boost,
            min_benefit_cost_ratio=body.min_benefit_cost_ratio,
            service_life_years=body.service_life_years,
            discount_rate=body.discount_rate,
            crash_cost=body.crash_cost,
            max_projects=body.max_projects,
        )
        if result["scored_count"] == 0:
            raise HTTPException(
                status_code=422,
                detail=(
                    "no candidate could be scored: each needs a positive treatment_cost "
                    "and a benefit (annual_crashes_reduced, or expected_annual_crashes + cmf)"
                ),
            )
        result["export"] = program_builder.hsip_export(result)
        result["caveats"] = [
            "A screening prioritization, not an engineering study: benefits use "
            "representative FHWA crash costs and the benefit inputs you supply "
            "(crashes reduced, or expected crashes x CMF).",
            "Selection is a greedy knapsack by equity-weighted benefit per dollar; "
            "it is a transparent heuristic, not a guaranteed-optimal portfolio.",
            "The equity weighting (svi_weight, disadvantaged_boost) is a policy "
            "choice; set both to 0 to rank purely by benefit-cost.",
            "Confirm each project with a project-specific CMF, cost estimate, and "
            "benefit-cost analysis before programming funds.",
        ]
        return result

    _TREND_CAVEATS = [
        "Mann-Kendall tests for a monotonic trend; Theil-Sen gives a robust "
        "crashes-per-year slope. Both need a few years of data and treat the "
        "series as evenly spaced in order.",
        "'Hot' in the hotspots endpoint is relative to the other locations you "
        "submit that year (or an absolute hot_threshold); it is not an absolute "
        "safety judgment.",
        "Short, low-count series are noisy; an emerging flag is a screening signal "
        "to look closer, not a confirmed trend.",
    ]

    @router.post(
        "/trends/series",
        response_model=None,
        summary="Crash-trend summary for one location (Mann-Kendall + Theil-Sen)",
    )
    def trends_series(response: Response, body: TrendSeriesRequest) -> dict:
        response.headers["Cache-Control"] = "no-store"
        if body.years is not None and len(body.years) != len(body.series):
            raise HTTPException(
                status_code=422, detail="years must align one-to-one with series"
            )
        result = trends.series_trend(
            body.series,
            years=body.years,
            recent_years=body.recent_years,
            alpha=body.alpha,
            hot_threshold=body.hot_threshold,
        )
        if result.get("status") != "ok":
            raise HTTPException(
                status_code=422,
                detail=f"need at least {trends.MIN_SERIES_LEN} finite data points to assess a trend",
            )
        result["method"] = "mann_kendall_theil_sen"
        result["caveats"] = _TREND_CAVEATS
        return result

    @router.post(
        "/trends/hotspots",
        response_model=None,
        summary="Rank locations by crash trend, surfacing emerging/rising hotspots",
    )
    def trends_hotspots(response: Response, body: TrendHotspotsRequest) -> dict:
        response.headers["Cache-Control"] = "no-store"
        locations = [
            {
                "location_id": loc.location_id,
                "name": loc.name,
                "lat": loc.lat,
                "lon": loc.lon,
                "series": loc.series,
            }
            for loc in body.locations
        ]
        result = trends.emerging_hotspots(
            locations,
            recent_years=body.recent_years,
            hot_quantile=body.hot_quantile,
            hot_threshold=body.hot_threshold,
            alpha=body.alpha,
            top_n=body.top_n,
            rising_only=body.rising_only,
        )
        result["caveats"] = _TREND_CAVEATS
        return result

    @router.get(
        "/impact/summary",
        response_model=None,
        summary="Impact dashboard: crashes averted, investment targeted, equity gaps",
    )
    def impact_dashboard(
        response: Response,
        top_n: int = Query(500, ge=1, le=5000, description="HIN segments to roll up"),
        min_fatal_crashes: float = Query(0.0, ge=0.0),
        service_life_years: int | None = Query(None, ge=1, le=100),
        discount_rate: float | None = Query(None, ge=0.0, le=1.0),
    ) -> dict:
        response.headers["Cache-Control"] = "public, max-age=3600"
        store = deps.countermeasure_provider()
        hotspots = store.hotspots(top_n=top_n, min_fatal_crashes=min_fatal_crashes)
        treatments = [h["recommended"] for h in hotspots if h.get("recommended")]

        overlay = deps.equity_overlay_provider()
        equity_disparity = overlay.summary() if len(overlay) else None

        coverage = {
            "hin_segments": len(store),
            "segments_rolled_up": len(hotspots),
            "equity_segments": len(overlay),
            "grant_jurisdictions": deps.grant_provider().count(),
        }

        result = impact.impact_summary(
            treatments,
            equity_disparity=equity_disparity,
            coverage=coverage,
            service_life_years=service_life_years,
            discount_rate=discount_rate,
        )
        result["caveats"] = [
            "A screening rollup, not an accomplishment ledger: it estimates what "
            "the recommended FHWA countermeasures would avert if applied, using "
            "representative CMFs and FHWA comprehensive crash costs.",
            "Crashes averted assume every treated segment's top recommendation is "
            "built; real programs are budget-constrained (see /v1/program/build).",
            "The equity split estimates the disadvantaged share of avertable crashes "
            "from the network-wide disadvantaged crash share, not a per-project join.",
        ]
        return result

    def _level_for_score(score: float) -> str:
        """Map an adjusted score to a level using the model's own risk quantiles."""
        quantiles = deps.risk_quantiles
        if (
            isinstance(quantiles, (list, tuple))
            and len(quantiles) >= 3
            and all(isinstance(value, (int, float)) for value in quantiles[:3])
        ):
            low, mid, high = (float(value) for value in quantiles[:3])
        else:
            low, mid, high = 0.10, 0.25, 0.45
        if score < low:
            return "low"
        if score < mid:
            return "moderate"
        if score < high:
            return "high"
        return "extreme"

    def _hazard_context_for(
        lat: float, lon: float, hour: int, base_score: float, when=None
    ) -> dict:
        """Screening adjustment of one point's base risk by current dynamic hazards.

        Multiplies the base model score by the current work-zone and typical
        traffic-speed hazard factors (each shown as a transparent factor), clamped
        to [0, 1]. The base model score is never mutated; this is an overlay.
        ``when`` may be shared across a batch of points (e.g. a route) so every
        sample is evaluated against the same instant. The overlay math lives in
        :mod:`hazard_overlay` so the watch evaluator shares one implementation.
        """
        return hazard_overlay.compute_overlay(
            base_score,
            lat,
            lon,
            hour,
            work_zone_store=deps.work_zone_provider(),
            traffic_speed_store=deps.traffic_speed_provider(),
            when=when,
            level_fn=_level_for_score,
        )

    def _hazard_context(result: dict) -> dict:
        """Hazard overlay for a single ``/risk/point`` result."""
        return _hazard_context_for(
            float(result["lat"]),
            float(result["lon"]),
            int(result.get("local_hour") or 0),
            float(result.get("risk_score", 0.0)),
        )

    def _apply_route_context(result: dict) -> dict:
        """Attach the hazard overlay to every route sample and summarize it.

        Each sampled point gets its own ``context`` (same shape as the point
        overlay); the route gains a ``context`` block with the adjusted-score
        aggregates so a caller can compare adjusted vs. base at a glance. The
        base scores and aggregates are left untouched. All samples are evaluated
        against one shared instant so the overlay is internally consistent.
        """
        when = work_zones.utc_now()
        steps = result.get("steps") or []
        adjusted_scores: list[float] = []
        applied_count = 0
        new_steps: list[dict] = []
        for step in steps:
            ctx = _hazard_context_for(
                float(step["lat"]),
                float(step["lon"]),
                int(step.get("local_hour") or 0),
                float(step.get("risk_score", 0.0)),
                when=when,
            )
            adjusted_scores.append(ctx["adjusted_risk_score"])
            applied_count += 1 if ctx["applied"] else 0
            new_steps.append({**step, "context": ctx})

        if adjusted_scores:
            adjusted_mean = sum(adjusted_scores) / len(adjusted_scores)
            adjusted_max = max(adjusted_scores)
            high_risk = sum(
                1 for score in adjusted_scores if _level_for_score(score) in risk_eval.HIGH_RISK_LEVELS
            )
            riskiest_index = max(range(len(adjusted_scores)), key=adjusted_scores.__getitem__)
            adjusted_high_fraction = high_risk / len(adjusted_scores)
            adjusted_level = _level_for_score(adjusted_max)
        else:
            adjusted_mean = adjusted_max = adjusted_high_fraction = 0.0
            riskiest_index = 0
            adjusted_level = result.get("route_risk_level")

        route_context = {
            "applied": applied_count > 0,
            "evaluated_at_utc": when.isoformat(),
            "samples_evaluated": len(steps),
            "samples_with_hazards": applied_count,
            "adjusted_route_risk_score_mean": round(adjusted_mean, 6),
            "adjusted_route_risk_score_max": round(adjusted_max, 6),
            "adjusted_route_risk_level": adjusted_level,
            "adjusted_high_risk_fraction": round(adjusted_high_fraction, 4),
            "adjusted_riskiest_index": riskiest_index,
            "note": (
                "Screening overlay: each sampled point's base model score "
                "multiplied by current work-zone and typical traffic-speed "
                "hazards. Factors are screening multipliers, not a recalibrated "
                "model, and hazard-layer coverage is uneven."
            ),
        }
        return {**result, "steps": new_steps, "context": route_context}

    def _region_hazard_context(
        samples: list[dict], profile, hour: int, frame_idx: int, region_name: str, when=None
    ) -> dict:
        """Hazard overlay for a region: re-score each grid sample, re-aggregate.

        ``samples`` are the region's live grid points ``{lat, lon, score}``. Each
        is passed through the same point overlay, then the adjusted scores are
        re-reduced (p90, as the live index does) into an adjusted representative
        risk and a hazard-adjusted relative advisory against the region's own
        (unchanged) weekly normal. Hazards are point-specific, so this flags where
        in the metro they bite rather than scaling the whole aggregate uniformly.
        """
        if when is None:
            when = work_zones.utc_now()
        adjusted: list[float] = []
        with_hazards = 0
        sources: set[str] = set()
        for sample in samples:
            ctx = _hazard_context_for(
                float(sample["lat"]),
                float(sample["lon"]),
                hour,
                float(sample["score"]),
                when=when,
            )
            adjusted.append(ctx["adjusted_risk_score"])
            if ctx["applied"]:
                with_hazards += 1
                sources.update(factor["source"] for factor in ctx["factors"])

        adjusted_p90 = round(region_index.reduce_scores(adjusted, "p90"), 4)
        adjusted_advisory = advisory.relative_advisory(adjusted_p90, profile)
        adjusted_advisory["message"] = advisory_messages.compose(
            adjusted_advisory, location_name=region_name, frame_idx=frame_idx
        )
        return {
            "applied": with_hazards > 0,
            "evaluated_at_utc": when.isoformat(),
            "samples_evaluated": len(adjusted),
            "samples_with_hazards": with_hazards,
            "factor_sources": sorted(sources),
            "adjusted_risk_score": adjusted_p90,
            "adjusted_risk_mean": round(region_index.reduce_scores(adjusted, "mean"), 4),
            "adjusted_risk_max": round(region_index.reduce_scores(adjusted, "max"), 4),
            "adjusted_advisory": adjusted_advisory,
            "note": (
                "Screening overlay: each sampled grid point's base model score "
                "multiplied by current work-zone and typical traffic-speed hazards, "
                "then re-aggregated (p90) and compared to the metro's own weekly "
                "normal. Hazards are point-specific and coverage is uneven, so this "
                "flags where the metro is affected rather than scaling it uniformly."
            ),
        }

    @router.get(
        "/risk/point",
        response_model=PointRisk,
        summary="Crash risk at a single point (climatological or live)",
    )
    def risk_point(
        response: Response,
        lat: float = Query(..., ge=-90.0, le=90.0),
        lon: float = Query(..., ge=-180.0, le=180.0),
        mode: str = Query("climatology", description="'climatology' or 'live'"),
        day_of_week: int = Query(1, ge=1, le=7, description="Monday=1..Sunday=7 (climatology)"),
        hour: int = Query(0, ge=0, le=23, description="local hour 0-23 (climatology)"),
        month: int = Query(1, ge=1, le=12, description="month 1-12 (climatology)"),
        forecast_hours: int = Query(0, ge=0, le=48, description="hours ahead (live)"),
        provider: str = Query("auto", description="live weather provider (live)"),
        explain: bool = Query(False, description="include a factor breakdown of the score"),
        context: bool = Query(
            False,
            description="apply current work-zone & traffic-speed hazards as a screening adjustment",
        ),
    ) -> dict:
        mode_norm = mode.strip().lower()
        if mode_norm not in {"climatology", "live"}:
            raise HTTPException(status_code=422, detail="mode must be 'climatology' or 'live'")

        if mode_norm == "live":
            _validate_provider(provider)
            response.headers["Cache-Control"] = "no-store"
            try:
                result = deps.predict_point_live(
                    lat=lat,
                    lon=lon,
                    forecast_hours=forecast_hours,
                    provider=provider,
                )
            except LiveWeatherProviderError as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc
            except requests.RequestException as exc:
                raise HTTPException(
                    status_code=502,
                    detail=f"weather provider request failed: {exc}",
                ) from exc
        else:
            response.headers["Cache-Control"] = "public, max-age=3600"
            result = deps.predict_point(
                lat=lat,
                lon=lon,
                day_of_week=day_of_week,
                hour=hour,
                month=month,
            )

        if explain:
            result = {**result, "explanation": deps.explain_point(result)}
        if context:
            result = {**result, "context": _hazard_context(result)}
        return result

    @router.get(
        "/advisory/point",
        summary="Road Risk Advisory ('AQI for driving') for a single point",
    )
    def advisory_point(
        response: Response,
        lat: float = Query(..., ge=-90.0, le=90.0),
        lon: float = Query(..., ge=-180.0, le=180.0),
        mode: str = Query("climatology", description="'climatology' or 'live'"),
        day_of_week: int = Query(1, ge=1, le=7, description="Monday=1..Sunday=7 (climatology)"),
        hour: int = Query(0, ge=0, le=23, description="local hour 0-23 (climatology)"),
        month: int = Query(1, ge=1, le=12, description="month 1-12 (climatology)"),
        forecast_hours: int = Query(0, ge=0, le=48, description="hours ahead (live)"),
        provider: str = Query("auto", description="live weather provider (live)"),
        compare: bool = Query(
            False, description="include a normal-vs-now comparison (live mode only)"
        ),
        context: bool = Query(
            False,
            description="apply current work-zone & traffic-speed hazards as a screening adjustment, with a hazard-adjusted advisory",
        ),
    ) -> dict:
        mode_norm = mode.strip().lower()
        if mode_norm not in {"climatology", "live"}:
            raise HTTPException(status_code=422, detail="mode must be 'climatology' or 'live'")

        if mode_norm == "live":
            _validate_provider(provider)
            response.headers["Cache-Control"] = "no-store"
            try:
                result = deps.predict_point_live(
                    lat=lat, lon=lon, forecast_hours=forecast_hours, provider=provider
                )
            except LiveWeatherProviderError as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc
            except requests.RequestException as exc:
                raise HTTPException(
                    status_code=502, detail=f"weather provider request failed: {exc}"
                ) from exc
            except RuntimeError:
                # Model bundle unavailable: degrade rather than 500 (consistent with
                # the region/national advisory endpoints).
                result = _model_unavailable_result(lat, lon, day_of_week, hour, month)
        else:
            response.headers["Cache-Control"] = "public, max-age=3600"
            try:
                result = deps.predict_point(
                    lat=lat, lon=lon, day_of_week=day_of_week, hour=hour, month=month
                )
            except RuntimeError:
                result = _model_unavailable_result(lat, lon, day_of_week, hour, month)

        score = _safe_float(result.get("risk_score")) or 0.0
        drivers = _advisory_drivers(result)

        # Relative advisory: the current score's percentile within this cell's own
        # weekly climatology, so the level reflects "how does now compare to normal
        # here" instead of saturating on absolute urban risk.
        profile_month = int(result.get("month", month))
        profile = deps.cell_weekly_profile_provider(float(lat), float(lon), profile_month)
        frame_idx = (
            int(result.get("local_day_of_week", day_of_week)) - 1
        ) * 24 + int(result.get("local_hour", hour))
        advisory_block = advisory.relative_advisory(score, profile, drivers=drivers)
        advisory_block["message"] = advisory_messages.compose(
            advisory_block, frame_idx=frame_idx
        )

        payload = {
            "lat": float(lat),
            "lon": float(lon),
            "mode": mode_norm,
            "cell_id": result.get("cell_id"),
            "in_coverage": bool(result.get("in_coverage", False)),
            "risk_score": advisory_block["risk_score"],
            "frame_idx": frame_idx,
            "reference_size": len(profile),
            "advisory": advisory_block,
            "caveats": advisory_messages.caveats(
                mode=mode_norm, basis=advisory_block["basis"]
            ),
            "weather": result.get("weather"),
            "weather_source": result.get("weather_source"),
            "hazards": result.get("hazards"),
        }

        # A normal-vs-now comparison (live only): the live score against this cell's
        # climatological score at the same time-of-week (from the profile).
        if compare and mode_norm == "live":
            normal_score = profile[frame_idx] if 0 <= frame_idx < len(profile) else 0.0
            payload["compared_to_normal"] = region_index.compare_to_normal(score, normal_score)

        # Hazard screening overlay: adjust the base score by current work-zone and
        # traffic-speed hazards, then recompute the advisory from the adjusted
        # score so the level/percentile reflect "now, given current conditions"
        # against this location's normal week. The base advisory is left intact.
        if context:
            ctx = _hazard_context_for(
                float(lat), float(lon), int(result.get("local_hour", hour)), score
            )
            adjusted_advisory = advisory.relative_advisory(
                ctx["adjusted_risk_score"], profile, drivers=drivers
            )
            adjusted_advisory["message"] = advisory_messages.compose(
                adjusted_advisory, frame_idx=frame_idx
            )
            ctx["advisory"] = adjusted_advisory
            payload["context"] = ctx

        return payload

    @router.get(
        "/advisory/region",
        summary="Road Risk Advisory for a metro region (by id or containing point)",
    )
    def advisory_region(
        response: Response,
        region: str | None = Query(None, description="region id (see /v1/meta)"),
        lat: float | None = Query(None, ge=-90.0, le=90.0, description="resolve region by point"),
        lon: float | None = Query(None, ge=-180.0, le=180.0, description="resolve region by point"),
        mode: str = Query("climatology", description="'climatology' or 'live'"),
        day_of_week: int = Query(1, ge=1, le=7, description="Monday=1..Sunday=7"),
        hour: int = Query(0, ge=0, le=23, description="local hour 0-23"),
        month: int = Query(1, ge=1, le=12, description="month 1-12 (weekly reference)"),
        provider: str = Query("auto", description="live weather provider (live)"),
        forecast_hours: int = Query(0, ge=0, le=48, description="hours ahead (live)"),
        compare: bool = Query(
            False, description="include a normal-vs-now comparison (live mode only)"
        ),
        context: bool = Query(
            False,
            description="apply current work-zone & traffic-speed hazards to each "
            "sampled grid point as a screening adjustment (live mode only)",
        ),
    ) -> dict:
        mode_norm = mode.strip().lower()
        if mode_norm not in {"climatology", "live"}:
            raise HTTPException(status_code=422, detail="mode must be 'climatology' or 'live'")

        # Resolve the region: an explicit id wins, else the containing region for a
        # point. A blank/whitespace region param counts as "not supplied" so it does
        # not shadow lat/lon resolution.
        if region is not None and region.strip():
            resolved = regions.get_region(region)
            resolved_by = "id"
            if resolved is None:
                raise HTTPException(status_code=404, detail=f"unknown region: {region}")
        elif lat is not None and lon is not None:
            resolved = regions.region_for_point(lat, lon)
            resolved_by = "point"
            if resolved is None:
                raise HTTPException(
                    status_code=404, detail="no metro region covers that point"
                )
        else:
            raise HTTPException(
                status_code=422, detail="provide a region id or both lat and lon"
            )

        def _frame_label(idx: int) -> str:
            return deps.frame_labels[idx] if 0 <= idx < len(deps.frame_labels) else str(idx)

        # The region's own weekly climatology (raw model, p90 over its grid) is the
        # reference distribution for the relative advisory. In live mode the month
        # is taken from the live prediction (below), not the request's month.
        requested_frame_idx = (day_of_week - 1) * 24 + hour

        if mode_norm == "climatology":
            response.headers["Cache-Control"] = "public, max-age=3600"
            profile = deps.region_weekly_profile_provider(resolved["id"], month)
            value = profile[requested_frame_idx] if 0 <= requested_frame_idx < len(profile) else 0.0
            advisory_block = advisory.relative_advisory(value, profile)
            advisory_block["message"] = advisory_messages.compose(
                advisory_block, location_name=resolved["name"], frame_idx=requested_frame_idx
            )
            payload = {
                "region_id": resolved["id"],
                "region_name": resolved["name"],
                "bbox": list(resolved["bbox"]),
                "mode": "climatology",
                "resolved_by": resolved_by,
                "frame_idx": requested_frame_idx,
                "frame_label": _frame_label(requested_frame_idx),
                "reference_size": len(profile),
                "risk_score": advisory_block["risk_score"],
                "advisory": advisory_block,
                "caveats": advisory_messages.caveats(
                    mode="climatology", basis=advisory_block["basis"]
                ),
            }
            if context:
                # Hazards are current conditions, so the overlay needs live sampling.
                payload["context"] = {
                    "applied": False,
                    "note": "The hazard overlay requires mode=live (work-zone and "
                    "traffic-speed hazards are current conditions, not climatology).",
                }
            return payload

        # Live: sample the live predictor across the region's representative points.
        _validate_provider(provider)
        response.headers["Cache-Control"] = "no-store"

        # Capture the live time-of-week from the first successful prediction so the
        # relative advisory / comparison align the climatological reference frame to
        # *now*, not to the request's day_of_week/hour (irrelevant in live mode).
        captured: dict = {}
        sampled: list[dict] = []  # per-point {lat, lon, score} for the hazard overlay

        def _predict(point_lat, point_lon):
            result = deps.predict_point_live(
                lat=point_lat, lon=point_lon, forecast_hours=forecast_hours, provider=provider
            )
            if "frame_idx" not in captured and isinstance(result, dict):
                dow = result.get("local_day_of_week")
                hr = result.get("local_hour")
                mo = result.get("month")
                if isinstance(dow, int) and isinstance(hr, int):
                    captured["frame_idx"] = (dow - 1) * 24 + hr
                if isinstance(mo, int):
                    captured["month"] = mo
            if context and isinstance(result, dict):
                try:
                    score_val = float(result.get("risk_score"))
                except (TypeError, ValueError):
                    score_val = None
                if score_val is not None and math.isfinite(score_val):
                    sampled.append({"lat": point_lat, "lon": point_lon, "score": score_val})
            return result

        index = region_index.live_region_index(_predict, resolved)
        if index["status"] == "unavailable":
            raise HTTPException(
                status_code=503,
                detail="live weather unavailable for every sampled point in this region",
            )

        live_frame_idx = captured.get("frame_idx", requested_frame_idx)
        # Reference the live month's climatology (as /v1/advisory/point does), not
        # the request's month, so the relative reading matches the current season.
        profile = deps.region_weekly_profile_provider(resolved["id"], captured.get("month", month))
        live_score = index["risk_score"]
        advisory_block = advisory.relative_advisory(live_score, profile)
        advisory_block["message"] = advisory_messages.compose(
            advisory_block, location_name=resolved["name"], frame_idx=live_frame_idx
        )
        payload = {
            "region_id": resolved["id"],
            "region_name": resolved["name"],
            "bbox": index["bbox"],
            "mode": "live",
            "resolved_by": resolved_by,
            "frame_idx": live_frame_idx,
            "frame_label": _frame_label(live_frame_idx),
            "reference_size": len(profile),
            "status": index["status"],
            "sample_points": index["sample_points"],
            "sample_count": index["sample_count"],
            "failed_points": index["failed_points"],
            "risk_score": live_score,
            "risk_mean": index["risk_mean"],
            "risk_max": index["risk_max"],
            "risk_p90": index["risk_p90"],
            "advisory": advisory_block,
            "caveats": advisory_messages.caveats(
                mode="live",
                basis=advisory_block["basis"],
                live_incomplete=index["failed_points"] > 0,
            ),
        }
        if compare:
            normal_score = profile[live_frame_idx] if 0 <= live_frame_idx < len(profile) else 0.0
            payload["compared_to_normal"] = region_index.compare_to_normal(live_score, normal_score)
        if context:
            payload["context"] = _region_hazard_context(
                sampled,
                profile,
                live_frame_idx % 24,
                live_frame_idx,
                resolved["name"],
            )
        return payload

    @router.get(
        "/advisory/national",
        response_model=None,
        summary="Nationwide Road Risk Advisory across all metro regions (JSON or GeoJSON)",
    )
    def advisory_national(
        response: Response,
        day_of_week: int = Query(1, ge=1, le=7, description="Monday=1..Sunday=7"),
        hour: int = Query(0, ge=0, le=23, description="local hour 0-23"),
        month: int = Query(1, ge=1, le=12, description="month 1-12 (weekly reference)"),
        min_level: int = Query(
            1, ge=1, le=5, description="only regions at/above this advisory level index (1-5)"
        ),
        output_format: str = Query("json", alias="format", description="'json' or 'geojson'"),
        geometry: str = Query(
            "point", description="geojson geometry: 'point' (centroid) or 'bbox' (polygon)"
        ),
    ):
        fmt = output_format.strip().lower()
        if fmt not in {"json", "geojson"}:
            raise HTTPException(status_code=422, detail="format must be 'json' or 'geojson'")
        geom = geometry.strip().lower()
        if geom not in {"point", "bbox"}:
            raise HTTPException(status_code=422, detail="geometry must be 'point' or 'bbox'")

        frame_idx = (day_of_week - 1) * 24 + hour
        frame_label = (
            deps.frame_labels[frame_idx]
            if 0 <= frame_idx < len(deps.frame_labels)
            else str(frame_idx)
        )
        # Each region's advisory is relative to its own weekly climatology, so the
        # level reflects how unusual this hour is for that metro (not saturated).
        indexed = []
        for reg in regions.list_regions():
            profile = deps.region_weekly_profile_provider(reg["id"], month)
            value = profile[frame_idx] if 0 <= frame_idx < len(profile) else 0.0
            advisory_block = advisory.relative_advisory(value, profile)
            advisory_block["message"] = advisory_messages.compose(
                advisory_block, location_name=reg["name"], frame_idx=frame_idx
            )
            indexed.append(
                {
                    "region_id": reg["id"],
                    "region_name": reg["name"],
                    "bbox": list(reg["bbox"]),
                    "risk_score": advisory_block["risk_score"],
                    "percentile": advisory_block["percentile"],
                    "advisory": advisory_block,
                }
            )
        # Rank by how elevated each metro is versus its own normal (percentile),
        # breaking ties by absolute risk.
        indexed.sort(
            key=lambda entry: (
                entry["percentile"] if entry["percentile"] is not None else -1.0,
                entry["risk_score"],
            ),
            reverse=True,
        )
        if min_level > 1:
            indexed = [
                entry
                for entry in indexed
                if (entry.get("advisory") or {}).get("level_index", 1) >= min_level
            ]

        national_caveats = advisory_messages.caveats(mode="climatology")

        if fmt == "geojson":
            payload = _advisory_national_geojson(indexed, geom)
            payload["mode"] = "climatology"
            payload["frame_idx"] = frame_idx
            payload["frame_label"] = frame_label
            payload["caveats"] = national_caveats
            return JSONResponse(
                content=payload,
                media_type="application/geo+json",
                headers={"Cache-Control": "public, max-age=3600"},
            )

        response.headers["Cache-Control"] = "public, max-age=3600"
        return {
            "mode": "climatology",
            "frame_idx": frame_idx,
            "frame_label": frame_label,
            "count": len(indexed),
            "regions": indexed,
            "caveats": national_caveats,
        }

    @router.get(
        "/profile/point",
        summary="Unified safety profile for a location (risk, equity, countermeasure, facility)",
    )
    def profile_point(
        response: Response,
        lat: float = Query(..., ge=-90.0, le=90.0),
        lon: float = Query(..., ge=-180.0, le=180.0),
        day_of_week: int = Query(1, ge=1, le=7, description="Monday=1..Sunday=7"),
        hour: int = Query(0, ge=0, le=23, description="local hour 0-23"),
        month: int = Query(1, ge=1, le=12),
        segment_radius_km: float = Query(
            5.0, gt=0.0, le=50.0, description="search radius for the nearest HIN segment (km)"
        ),
    ) -> dict:
        response.headers["Cache-Control"] = "public, max-age=3600"
        frame_idx = (day_of_week - 1) * 24 + hour
        frame_label = (
            deps.frame_labels[frame_idx]
            if 0 <= frame_idx < len(deps.frame_labels)
            else str(frame_idx)
        )

        # Risk advisory (relative, climatological) from this cell's weekly profile.
        profile = deps.cell_weekly_profile_provider(float(lat), float(lon), month)
        value = profile[frame_idx] if 0 <= frame_idx < len(profile) else 0.0
        advisory_block = advisory.relative_advisory(value, profile)
        advisory_block["message"] = advisory_messages.compose(advisory_block, frame_idx=frame_idx)

        # Nearest High Injury Network segment (within radius) + its best treatment.
        countermeasure = None
        cm_store = deps.countermeasure_provider()
        near = cm_store.nearest_segment(lat, lon, max_km=segment_radius_km)
        if near is not None:
            recommendation = cm_store.recommend(near["segment_id"], top_n=1)
            top = None
            if recommendation and recommendation.get("recommendations"):
                top = recommendation["recommendations"][0]
            countermeasure = {
                "segment_id": near["segment_id"],
                "distance_km": near["distance_km"],
                "segment": (recommendation or {}).get("segment"),
                "recommended": top,
            }

        # Nearest critical facility.
        nearby = deps.facility_provider().nearest(lat, lon, k=1)
        nearest_facility = nearby[0] if nearby else None

        # Pedestrian/cyclist (VRU) reading, relative to this point's own VRU weekly
        # normal. Absolute VRU probabilities are not a calibrated base rate (negative
        # sampling) and are not comparable to the all-crash score, so (as on the alerts
        # page and in VRU watches) the relative level is the meaningful one. Out-of-
        # coverage points give an all-zero profile, which degrades to a "low" reading.
        vru_layer = deps.vru_provider()
        vru_profile = vru_layer.weekly_profile(lat, lon, month=month)
        vru_value = vru_profile[frame_idx] if 0 <= frame_idx < len(vru_profile) else 0.0
        vru_advisory = advisory.relative_advisory(float(vru_value), vru_profile)
        vru_advisory["message"] = advisory_messages.compose(vru_advisory, frame_idx=frame_idx)
        vru_block = {
            "in_coverage": any(sample > 0.0 for sample in vru_profile),
            "risk_score": round(float(vru_value), 6),
            "target": vru_layer.target,
            "model_version": vru_layer.model_version,
            "advisory": vru_advisory,
        }

        return {
            "lat": float(lat),
            "lon": float(lon),
            "frame_idx": frame_idx,
            "frame_label": frame_label,
            "risk_score": advisory_block["risk_score"],
            "advisory": advisory_block,
            "vru": vru_block,
            "equity": deps.equity_provider(lat, lon),
            "countermeasure": countermeasure,
            "nearest_facility": nearest_facility,
            "caveats": [
                "A screening profile joining climatological risk, tract-level equity, "
                "the nearest mapped HIN corridor, and the nearest facility; not a "
                "site-specific assessment.",
                "The pedestrian/cyclist (VRU) reading is climatological; read its "
                "relative level (vs this point's own VRU weekly normal), as absolute VRU "
                "scores are not a calibrated base rate and are not comparable to the "
                "all-crash risk score.",
                "Countermeasure and facility coverage depend on the loaded datasets; "
                "fields are null when nothing is in range.",
            ],
        }

    @router.post(
        "/profile/route",
        response_model=None,
        summary="Unified safety profile along a route (risk, equity corridor, facilities)",
    )
    def profile_route(response: Response, body: RouteRequest):
        points = _extract_route_points(body)
        if body.mode.strip().lower() == "live":
            _validate_provider(body.provider)
        try:
            route = risk_eval.score_route(
                points,
                mode=body.mode,
                predict_point=deps.predict_point,
                predict_point_live=deps.predict_point_live,
                h3_resolution=deps.h3_resolution,
                sample_spacing_km=body.sample_spacing_km,
                day_of_week=body.day_of_week,
                hour=body.hour,
                month=body.month,
                forecast_hours=body.forecast_hours,
                provider=body.provider,
            )
        except (risk_eval.RouteConfigError, risk_eval.RouteTooLongError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except LiveWeatherProviderError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except requests.RequestException as exc:
            raise HTTPException(
                status_code=502, detail=f"weather provider request failed: {exc}"
            ) from exc

        steps = route.get("steps") or []
        # Corridor equity: sample a bounded set of steps for tract-level equity.
        stride = max(1, len(steps) // MAX_CORRIDOR_EQUITY_SAMPLES + 1) if steps else 1
        sampled = steps[::stride]
        equity_records = [deps.equity_provider(step["lat"], step["lon"]) for step in sampled]
        equity_summary = _corridor_equity_summary(equity_records)

        # Pedestrian/cyclist (VRU) corridor reading: the worst relative level (vs each
        # point's own VRU weekly normal) over the same sampled points, deduped by VRU
        # cell. Uses the request's local day/hour/month, like the point profile.
        vru_frame_idx = (int(body.day_of_week) - 1) * 24 + int(body.hour)
        vru_summary = _corridor_vru_summary(
            deps.vru_provider(), sampled, int(body.month), vru_frame_idx
        )

        # Facilities near the trip ends.
        facility_store = deps.facility_provider()
        facilities_block = {"nearest_to_origin": None, "nearest_to_destination": None}
        if steps:
            origin_near = facility_store.nearest(steps[0]["lat"], steps[0]["lon"], k=1)
            dest_near = facility_store.nearest(steps[-1]["lat"], steps[-1]["lon"], k=1)
            facilities_block["nearest_to_origin"] = origin_near[0] if origin_near else None
            facilities_block["nearest_to_destination"] = dest_near[0] if dest_near else None

        route_summary = {
            key: route.get(key)
            for key in (
                "mode", "distance_km", "sample_count", "sample_spacing_km",
                "route_risk_score_mean", "route_risk_score_max", "route_risk_level",
                "high_risk_fraction", "riskiest_point",
            )
        }
        response.headers["Cache-Control"] = (
            "no-store" if route.get("mode") == "live" else "public, max-age=3600"
        )
        return {
            "model_version": deps.model_version,
            "route": route_summary,
            "equity": equity_summary,
            "vru": vru_summary,
            "facilities": facilities_block,
            "caveats": [
                "A screening profile along the route: risk from the model, tract-level "
                "equity sampled at up to "
                f"{MAX_CORRIDOR_EQUITY_SAMPLES} points, and the nearest facilities to the "
                "trip ends. Not turn-by-turn guidance.",
                "The pedestrian/cyclist (VRU) reading is the most-elevated sampled point "
                "relative to that point's own VRU weekly normal; absolute VRU scores are "
                "not a calibrated base rate and are not comparable to the all-crash score.",
            ],
        }

    @router.get(
        "/exposure/point",
        summary="Traffic exposure (AADT) for a location — the denominator for crashes per VMT",
    )
    def exposure_point(
        response: Response,
        lat: float = Query(..., ge=-90.0, le=90.0),
        lon: float = Query(..., ge=-180.0, le=180.0),
        functional_class: str | None = Query(
            None, description="fallback road class if no HPMS segment is nearby"
        ),
        match_radius_km: float = Query(
            exposure.DEFAULT_MATCH_RADIUS_KM,
            gt=0.0,
            le=25.0,
            description="how far to look for a mapped AADT segment",
        ),
    ) -> dict:
        response.headers["Cache-Control"] = "public, max-age=3600"
        result = deps.aadt_provider().lookup(
            lat, lon, functional_class=functional_class, max_km=match_radius_km
        )
        aadt = result["aadt"]
        # Show the exposure on a nominal 1 km segment so the normalization is legible.
        annual_vmt_per_km = exposure.annual_vmt(aadt, 1.0) if aadt is not None else None
        return {
            "lat": lat,
            "lon": lon,
            "aadt": aadt,
            "basis": result["basis"],
            "distance_km": result["distance_km"],
            "functional_class": result["functional_class"],
            "segment_name": result["segment_name"],
            "source_year": result["source_year"],
            "annual_vmt_per_km": annual_vmt_per_km,
            "source": "fhwa_hpms",
            "note": (
                "AADT (vehicles/day) is the exposure denominator: crash risk is best "
                "read per million VMT (AADT x length x days). basis 'hpms_segment' is a "
                "nearby mapped segment, 'class_default' a functional-class median, "
                "'unavailable' when neither is known."
            ),
        }

    @router.get(
        "/speed/point",
        summary="Traffic-speed context (NPMRDS) at a point — congestion + speed-risk index",
    )
    def speed_point(
        response: Response,
        lat: float = Query(..., ge=-90.0, le=90.0),
        lon: float = Query(..., ge=-180.0, le=180.0),
        period: str = Query("peak", description="'peak' or 'offpeak'"),
        hour: int | None = Query(
            None, ge=0, le=23, description="local hour; overrides period (peak 7-9/16-18)"
        ),
        match_radius_km: float = Query(
            traffic_speed.DEFAULT_MATCH_RADIUS_KM, gt=0.0, le=25.0, description="segment search radius"
        ),
    ) -> dict:
        response.headers["Cache-Control"] = "public, max-age=3600"
        resolved_period = traffic_speed.period_for_hour(hour) if hour is not None else period
        result = deps.traffic_speed_provider().lookup(
            lat, lon, period=resolved_period, max_km=match_radius_km
        )
        return {
            "lat": lat,
            "lon": lon,
            **result,
            "source": "npmrds",
            "note": (
                "Congestion ratio = observed / free-flow speed; speed_risk_index is a "
                "U-shaped screening multiplier (elevated for heavy congestion and for "
                "travel well above free-flow), not a calibrated crash-modification "
                "factor. basis 'unavailable' when no nearby segment is mapped."
            ),
        }

    @router.get(
        "/work-zones/near",
        summary="Active WZDx work zones near a point, with a screening risk multiplier",
    )
    def work_zones_near(
        response: Response,
        lat: float = Query(..., ge=-90.0, le=90.0),
        lon: float = Query(..., ge=-180.0, le=180.0),
        radius_km: float = Query(
            work_zones.DEFAULT_RADIUS_KM, gt=0.0, le=25.0, description="search radius"
        ),
        when: str | None = Query(
            None, description="ISO-8601 UTC time to check activity for (default: now)"
        ),
    ) -> dict:
        response.headers["Cache-Control"] = "no-store"  # work zones are time-sensitive
        if when:
            moment = work_zones._parse_dt(when)
            if moment is None:
                raise HTTPException(status_code=422, detail="when must be an ISO-8601 datetime")
        else:
            moment = work_zones.utc_now()
        store = deps.work_zone_provider()
        impact = store.point_impact(lat, lon, when=moment, radius_km=radius_km)
        return {
            "lat": lat,
            "lon": lon,
            "radius_km": radius_km,
            "as_of_utc": moment.isoformat(),
            "in_work_zone": impact["in_work_zone"],
            "work_zone_count": impact["count"],
            "risk_multiplier": impact["risk_multiplier"],
            "work_zones": store.near(lat, lon, radius_km, when=moment),
            "source": "wzdx",
            "caveats": [
                "WZDx coverage is uneven and agency-published; 'none' means none in "
                "the loaded feed, not none on the ground.",
                "risk_multiplier is a screening factor by vehicle_impact, not a "
                "calibrated crash-modification factor.",
            ],
        }

    @router.get(
        "/vru/point",
        summary="Pedestrian/cyclist (VRU) crash risk at a point and time (climatological)",
    )
    def vru_point(
        response: Response,
        lat: float = Query(..., ge=-90.0, le=90.0),
        lon: float = Query(..., ge=-180.0, le=180.0),
        day_of_week: int = Query(1, ge=1, le=7, description="Monday=1..Sunday=7"),
        hour: int = Query(0, ge=0, le=23, description="local hour 0-23"),
        month: int = Query(1, ge=1, le=12),
    ) -> dict:
        response.headers["Cache-Control"] = "public, max-age=3600"
        result = deps.vru_provider().score_point(
            lat, lon, day_of_week=day_of_week, hour=hour, month=month
        )
        result["caveats"] = [
            "Risk of a crash involving a pedestrian or cyclist, from FARS VRU-only "
            "history — separate from the all-crash model.",
            "Climatological (typical conditions for the hour/season), not live.",
            "Out-of-coverage points (no VRU candidate cell) return risk 0.",
        ]
        return result

    @router.get(
        "/vru/point/weekly",
        summary="VRU risk across the full week at a point + safest/riskiest hour",
    )
    def vru_point_weekly(
        response: Response,
        lat: float = Query(..., ge=-90.0, le=90.0),
        lon: float = Query(..., ge=-180.0, le=180.0),
        month: int = Query(1, ge=1, le=12),
    ) -> dict:
        response.headers["Cache-Control"] = "public, max-age=3600"
        layer = deps.vru_provider()
        profile = layer.weekly_profile(lat, lon, month=month)
        in_coverage = any(value > 0.0 for value in profile)

        def _frame(idx: int) -> dict:
            label = deps.frame_labels[idx] if 0 <= idx < len(deps.frame_labels) else str(idx)
            return {"frame_idx": idx, "frame_label": label, "risk_score": profile[idx]}

        safest = min(range(len(profile)), key=lambda i: profile[i]) if profile else 0
        riskiest = max(range(len(profile)), key=lambda i: profile[i]) if profile else 0
        return {
            "layer": "vru",
            "target": layer.target,
            "model_version": layer.model_version,
            "lat": float(lat),
            "lon": float(lon),
            "month": max(1, min(12, int(month))),
            "in_coverage": in_coverage,
            "profile": profile,
            "safest_hour": _frame(safest),
            "riskiest_hour": _frame(riskiest),
            "caveats": [
                "Pedestrian/cyclist crash risk by hour of week (climatological).",
                "Out-of-coverage points return an all-zero profile.",
            ],
        }

    @router.get(
        "/vru/card",
        summary="VRU model card (transparency: details, use, metrics, caveats)",
    )
    def vru_model_card(response: Response) -> dict:
        response.headers["Cache-Control"] = "public, max-age=300"
        layer = deps.vru_provider()
        return model_card.build_model_card(
            service_name=deps.service_name,
            model_name=f"{deps.service_name} pedestrian & cyclist (VRU) model",
            target=layer.target,
            model_version=layer.model_version,
            model_ready=layer.ready,
            metadata=layer.card_metadata(),
            metrics=layer.bundle.get("metrics"),
            report={},  # the /v1/model/report backtest is the all-crash model's
            risk_thresholds=_effective_thresholds(layer.bundle.get("risk_quantiles")),
            coverage=layer.coverage,
            frame_count=len(deps.frame_labels),
            caveats=[
                "Pedestrian/cyclist crash risk from FARS VRU-only history, separate "
                "from the all-crash model.",
                "Absolute VRU scores are small; read them relative to a location's own "
                "weekly normal (the /alerts page and VRU watches do this).",
                "Climatological only — the VRU layer has no live-weather path yet.",
            ],
            data_sources={
                "training": source_catalog.resolve_sources(["fars", "noaa_ncei"]),
                "live": [],
            },
        )

    @router.get(
        "/emergency/nearest-facility",
        summary="Nearest critical facilities (hospitals, shelters, fire stations)",
    )
    def nearest_facility(
        response: Response,
        lat: float = Query(..., ge=-90.0, le=90.0),
        lon: float = Query(..., ge=-180.0, le=180.0),
        kind: str | None = Query(
            None, description="filter: hospital, fire_station, or emergency_shelter"
        ),
        k: int = Query(3, ge=1, le=25, description="how many to return"),
        max_km: float | None = Query(
            None, gt=0.0, le=500.0, description="only facilities within this radius (km)"
        ),
    ) -> dict:
        response.headers["Cache-Control"] = "public, max-age=3600"
        kind_norm = kind.strip().lower() if kind and kind.strip() else None
        if kind_norm is not None and kind_norm not in facilities.FACILITY_KINDS:
            raise HTTPException(
                status_code=422,
                detail=f"kind must be one of {list(facilities.FACILITY_KINDS)}",
            )
        store = deps.facility_provider()
        if max_km is not None:
            found = store.within_radius(lat, lon, max_km, kind=kind_norm)[:k]
        else:
            found = store.nearest(lat, lon, kind=kind_norm, k=k)
        for facility in found:
            facility["bearing_deg"] = round(
                sun_glare.bearing_deg(lat, lon, facility["lat"], facility["lon"]), 1
            )
        return {
            "lat": float(lat),
            "lon": float(lon),
            "kind": kind_norm,
            "count": len(found),
            "facilities": found,
            "caveats": [
                "Facilities are a curated illustrative sample with approximate "
                "coordinates; replace with an authoritative feed for operational use.",
                "Distance is straight-line (great-circle), not drive time or an "
                "accessible route.",
            ],
        }

    @router.get(
        "/emergency/evacuate",
        response_model=None,
        summary="Rank the safest evacuation routes out of a location",
    )
    def evacuate(
        response: Response,
        lat: float = Query(..., ge=-90.0, le=90.0),
        lon: float = Query(..., ge=-180.0, le=180.0),
        mode: str = Query("climatology", description="'climatology' or 'live'"),
        target: str = Query(
            "compass", description="'compass' (fan of headings) or 'facilities' (toward safe points)"
        ),
        distance_km: float = Query(
            25.0, ge=1.0, le=200.0, description="egress distance for compass headings (km)"
        ),
        facility_kind: str | None = Query(
            None, description="facilities target: filter kind (hospital/fire_station/emergency_shelter)"
        ),
        facility_count: int = Query(3, ge=1, le=10, description="facilities target: how many"),
        facility_radius_km: float = Query(
            100.0, gt=0.0, le=200.0, description="facilities target: only within this radius (km)"
        ),
        rank_by: str = Query("mean", description="rank by 'mean' or 'max' route risk"),
        sample_spacing_km: float = Query(2.0, gt=0.0, le=50.0),
        day_of_week: int = Query(1, ge=1, le=7),
        hour: int = Query(0, ge=0, le=23),
        month: int = Query(1, ge=1, le=12),
        forecast_hours: int = Query(0, ge=0, le=48),
        provider: str = Query("auto"),
        output_format: str = Query("json", alias="format", description="'json' or 'geojson'"),
    ):
        mode_norm = mode.strip().lower()
        if mode_norm not in {"climatology", "live"}:
            raise HTTPException(status_code=422, detail="mode must be 'climatology' or 'live'")
        target_norm = target.strip().lower()
        if target_norm not in {"compass", "facilities"}:
            raise HTTPException(status_code=422, detail="target must be 'compass' or 'facilities'")
        if rank_by.strip().lower() not in {"mean", "max"}:
            raise HTTPException(status_code=422, detail="rank_by must be 'mean' or 'max'")
        fmt = output_format.strip().lower()
        if fmt not in {"json", "geojson"}:
            raise HTTPException(status_code=422, detail="format must be 'json' or 'geojson'")
        if mode_norm == "live":
            _validate_provider(provider)

        if target_norm == "facilities":
            kind_norm = facility_kind.strip().lower() if facility_kind and facility_kind.strip() else None
            if kind_norm is not None and kind_norm not in facilities.FACILITY_KINDS:
                raise HTTPException(
                    status_code=422,
                    detail=f"facility_kind must be one of {list(facilities.FACILITY_KINDS)}",
                )
            # Evacuation destinations must be reachable, so bound to a radius (the
            # nearest facility could otherwise be across the country).
            within = deps.facility_provider().within_radius(
                lat, lon, facility_radius_km, kind=kind_norm
            )
            destinations = within[:facility_count]
            if not destinations:
                raise HTTPException(
                    status_code=404,
                    detail=f"no facilities within {facility_radius_km} km to evacuate toward",
                )
        else:
            destinations = evacuation.candidate_destinations(lat, lon, distance_km=distance_km)

        shared_cache: dict[str, dict] = {}

        def _score_route_fn(points):
            return risk_eval.score_route(
                points,
                mode=mode_norm,
                predict_point=deps.predict_point,
                predict_point_live=deps.predict_point_live,
                h3_resolution=deps.h3_resolution,
                sample_spacing_km=sample_spacing_km,
                day_of_week=day_of_week,
                hour=hour,
                month=month,
                forecast_hours=forecast_hours,
                provider=provider,
                cell_cache=shared_cache,
            )

        try:
            result = evacuation.rank_evacuation_routes(
                lat, lon, destinations, _score_route_fn,
                rank_by=rank_by, include_steps=(fmt == "geojson"),
            )
        except (risk_eval.RouteConfigError, risk_eval.RouteTooLongError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except LiveWeatherProviderError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except requests.RequestException as exc:
            raise HTTPException(
                status_code=502, detail=f"weather provider request failed: {exc}"
            ) from exc

        result["mode"] = mode_norm
        result["target"] = target_norm
        cache_control = "no-store" if mode_norm == "live" else "public, max-age=3600"
        if fmt == "geojson":
            return JSONResponse(
                content=_evacuation_geojson(result),
                media_type="application/geo+json",
                headers={"Cache-Control": cache_control},
            )
        response.headers["Cache-Control"] = cache_control
        return result

    @router.get(
        "/emergency/readiness",
        summary="Evacuation readiness for a metro region (conditions + facility coverage)",
    )
    def emergency_readiness(
        response: Response,
        region: str | None = Query(None, description="region id (see /v1/meta)"),
        lat: float | None = Query(None, ge=-90.0, le=90.0, description="resolve region by point"),
        lon: float | None = Query(None, ge=-180.0, le=180.0, description="resolve region by point"),
        day_of_week: int = Query(1, ge=1, le=7, description="Monday=1..Sunday=7"),
        hour: int = Query(0, ge=0, le=23, description="local hour 0-23"),
        month: int = Query(1, ge=1, le=12, description="month 1-12"),
    ) -> dict:
        response.headers["Cache-Control"] = "public, max-age=3600"
        if region is not None and region.strip():
            resolved = regions.get_region(region)
            resolved_by = "id"
            if resolved is None:
                raise HTTPException(status_code=404, detail=f"unknown region: {region}")
        elif lat is not None and lon is not None:
            resolved = regions.region_for_point(lat, lon)
            resolved_by = "point"
            if resolved is None:
                raise HTTPException(status_code=404, detail="no metro region covers that point")
        else:
            raise HTTPException(status_code=422, detail="provide a region id or both lat and lon")

        frame_idx = (day_of_week - 1) * 24 + hour
        frame_label = (
            deps.frame_labels[frame_idx]
            if 0 <= frame_idx < len(deps.frame_labels)
            else str(frame_idx)
        )
        profile = deps.region_weekly_profile_provider(resolved["id"], month)
        value = profile[frame_idx] if 0 <= frame_idx < len(profile) else 0.0
        advisory_block = advisory.relative_advisory(value, profile)
        advisory_block["message"] = advisory_messages.compose(
            advisory_block, location_name=resolved["name"], frame_idx=frame_idx
        )

        store = deps.facility_provider()
        bbox = resolved["bbox"]
        counts = {kind: len(store.within_bbox(bbox, kind=kind)) for kind in facilities.FACILITY_KINDS}
        readiness = evacuation.assess_readiness(advisory_block["level_index"], counts)

        return {
            "region_id": resolved["id"],
            "region_name": resolved["name"],
            "bbox": list(bbox),
            "resolved_by": resolved_by,
            "frame_idx": frame_idx,
            "frame_label": frame_label,
            "advisory": advisory_block,
            "facility_coverage": {"counts": counts, "total": sum(counts.values())},
            "readiness": readiness,
            "caveats": [
                "Readiness is a screening estimate from typical (climatological) road "
                "conditions and mapped facility coverage; use /v1/advisory/region for live "
                "conditions.",
                "Facility coverage reflects the curated illustrative dataset within the "
                "region's bounding box.",
            ],
        }

    @router.get("/datasets", summary="Catalog of open datasets produced by this service")
    def list_datasets(response: Response) -> dict:
        response.headers["Cache-Control"] = "public, max-age=3600"
        enriched = [
            source_catalog.dataset_provenance(dataset)
            for dataset in datasets_catalog.list_datasets()
        ]
        return {
            "count": len(enriched),
            "formats": sorted({fmt for dataset in enriched for fmt in dataset["formats"]}),
            "datasets": enriched,
        }

    @router.get("/datasets/{dataset_id}", summary="One open dataset with resolved provenance")
    def get_dataset(response: Response, dataset_id: str) -> dict:
        dataset = datasets_catalog.get_dataset(dataset_id)
        if dataset is None:
            raise HTTPException(status_code=404, detail=f"unknown dataset: {dataset_id}")
        response.headers["Cache-Control"] = "public, max-age=3600"
        return source_catalog.dataset_provenance(dataset)

    # Datasets that are fully materialized collections (served from a provider, not
    # a query-scoped endpoint) can be bulk-downloaded. Others are query-scoped and
    # are fetched through their serving endpoints instead.
    _bulk_downloaders = {
        "critical_facilities": lambda: deps.facility_provider().all(),
    }

    @router.get(
        "/datasets/{dataset_id}/download",
        response_model=None,
        summary="Bulk-download an open dataset (json, geojson, or csv)",
    )
    def download_dataset(
        response: Response,
        dataset_id: str,
        output_format: str = Query("json", alias="format", description="'json', 'geojson', or 'csv'"),
    ):
        dataset = datasets_catalog.get_dataset(dataset_id)
        if dataset is None:
            raise HTTPException(status_code=404, detail=f"unknown dataset: {dataset_id}")
        fmt = output_format.strip().lower()
        if fmt not in {"json", "geojson", "csv"}:
            raise HTTPException(status_code=422, detail="format must be 'json', 'geojson', or 'csv'")

        downloader = _bulk_downloaders.get(dataset["id"])
        if downloader is None:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"bulk download is not available for '{dataset['id']}'; it is query-scoped "
                    f"— use its serving endpoints {dataset['endpoints']}"
                ),
            )
        records = downloader()

        cache_control = "public, max-age=3600"
        if fmt == "csv":
            return Response(
                content=_records_to_csv(records),
                media_type="text/csv",
                headers={
                    "Cache-Control": cache_control,
                    "Content-Disposition": f'attachment; filename="{dataset["id"]}.csv"',
                },
            )
        if fmt == "geojson":
            return JSONResponse(
                content=_records_to_geojson(records),
                media_type="application/geo+json",
                headers={"Cache-Control": cache_control},
            )
        response.headers["Cache-Control"] = cache_control
        return {"dataset": dataset["id"], "count": len(records), "records": records}

    @router.post(
        "/validation/data",
        summary="Validate a dropped-in dataset against its schema",
    )
    def validate_data(response: Response, body: ValidationRequest) -> dict:
        response.headers["Cache-Control"] = "no-store"
        schema = validation.schema_for(body.dataset)
        if schema is None:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"no validation schema for '{body.dataset}'; "
                    f"available: {sorted(validation.SCHEMAS)}"
                ),
            )
        if len(body.records) > MAX_VALIDATION_RECORDS:
            raise HTTPException(
                status_code=422,
                detail=f"too many records ({len(body.records)}); max {MAX_VALIDATION_RECORDS}",
            )
        return validation.validate_dataset(body.dataset, body.records)

    @router.get(
        "/hazards/sun-glare",
        summary="Sun-glare assessment for a heading at a location/time",
    )
    def sun_glare_hazard(
        response: Response,
        lat: float = Query(..., ge=-90.0, le=90.0),
        lon: float = Query(..., ge=-180.0, le=180.0),
        bearing: float = Query(..., ge=0.0, le=360.0, description="travel heading, degrees from North"),
        at: str | None = Query(None, alias="datetime", description="ISO UTC time; defaults to now"),
    ) -> dict:
        response.headers["Cache-Control"] = "no-store"
        try:
            when = sun_glare.parse_utc(at) if at else datetime.now(timezone.utc)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=f"invalid datetime: {exc}") from exc
        assessment = sun_glare.glare_assessment(lat, lon, when, bearing)
        return {
            "lat": lat,
            "lon": lon,
            "bearing": bearing,
            "datetime_utc": when.isoformat(),
            **assessment,
        }

    @router.get(
        "/risk/point/weekly",
        response_model=WeeklyPoint,
        summary="Weekly 168-hour climatological risk profile for a point",
    )
    def risk_point_weekly(
        response: Response,
        lat: float = Query(..., ge=-90.0, le=90.0),
        lon: float = Query(..., ge=-180.0, le=180.0),
        month: int = Query(1, ge=1, le=12),
    ) -> dict:
        response.headers["Cache-Control"] = "public, max-age=3600"
        frame_count = len(deps.frame_labels) or 168
        risks: list[float] = []
        cell_id = ""
        for hour_of_week in range(frame_count):
            prediction = deps.predict_point(
                lat=lat,
                lon=lon,
                day_of_week=hour_of_week // 24 + 1,
                hour=hour_of_week % 24,
                month=month,
            )
            risks.append(float(prediction["risk_score"]))
            cell_id = prediction["cell_id"]

        labels = deps.frame_labels

        def _mark(index: int) -> dict:
            label = labels[index] if index < len(labels) else str(index)
            return {"hour_of_week": index, "label": label, "risk_score": risks[index]}

        return {
            "model_version": deps.model_version,
            "cell_id": cell_id,
            "lat": float(lat),
            "lon": float(lon),
            "month": month,
            "frame_labels": labels,
            "risk_by_hour_of_week": risks,
            "safest": _mark(min(range(len(risks)), key=lambda i: risks[i])),
            "riskiest": _mark(max(range(len(risks)), key=lambda i: risks[i])),
        }

    @router.post(
        "/risk/route",
        response_model=RouteRisk,
        summary="Score crash risk along a driving route (JSON or GeoJSON)",
    )
    def risk_route(
        response: Response,
        body: RouteRequest,
        output_format: str = Query("json", alias="format", description="'json' or 'geojson'"),
        context: bool = Query(
            False,
            description="apply current work-zone & traffic-speed hazards as a screening adjustment per sampled point",
        ),
    ):
        points = _extract_route_points(body)
        if body.mode.strip().lower() == "live":
            _validate_provider(body.provider)

        try:
            result = risk_eval.score_route(
                points,
                mode=body.mode,
                predict_point=deps.predict_point,
                predict_point_live=deps.predict_point_live,
                h3_resolution=deps.h3_resolution,
                sample_spacing_km=body.sample_spacing_km,
                day_of_week=body.day_of_week,
                hour=body.hour,
                month=body.month,
                forecast_hours=body.forecast_hours,
                provider=body.provider,
            )
        except (risk_eval.RouteConfigError, risk_eval.RouteTooLongError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except LiveWeatherProviderError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except requests.RequestException as exc:
            raise HTTPException(
                status_code=502,
                detail=f"weather provider request failed: {exc}",
            ) from exc

        result["model_version"] = deps.model_version
        result["glare_segments"] = _annotate_route_glare(result["steps"], body.glare_datetime)
        if context:
            result = _apply_route_context(result)

        cache_control = "no-store" if result["mode"] == "live" else "public, max-age=3600"
        if output_format.strip().lower() == "geojson":
            return JSONResponse(
                content=_route_geojson(result),
                media_type="application/geo+json",
                headers={"Cache-Control": cache_control},
            )
        response.headers["Cache-Control"] = cache_control
        return result

    @router.post(
        "/risk/route/compare",
        response_model=None,
        summary="Score candidate routes for the same trip and recommend the safest",
    )
    def risk_route_compare(
        response: Response,
        body: RouteCompareRequest,
        output_format: str = Query("json", alias="format", description="'json' or 'geojson'"),
        context: bool = Query(
            False,
            description="apply the work-zone & traffic-speed screening overlay and rank by the hazard-adjusted risk",
        ),
    ):
        objective = body.objective.strip().lower()
        if objective not in {"mean", "max"}:
            raise HTTPException(status_code=422, detail="objective must be 'mean' or 'max'")
        if body.mode.strip().lower() == "live":
            _validate_provider(body.provider)

        # Candidate routes for one trip usually overlap, so share the per-cell
        # prediction cache across all of them (one weather fetch per cell).
        shared_cache: dict[str, dict] = {}
        candidates: list[dict] = []
        for index, candidate in enumerate(body.routes):
            try:
                points = _extract_route_points(candidate)
                scored = risk_eval.score_route(
                    points,
                    mode=body.mode,
                    predict_point=deps.predict_point,
                    predict_point_live=deps.predict_point_live,
                    h3_resolution=deps.h3_resolution,
                    sample_spacing_km=body.sample_spacing_km,
                    day_of_week=body.day_of_week,
                    hour=body.hour,
                    month=body.month,
                    forecast_hours=body.forecast_hours,
                    provider=body.provider,
                    cell_cache=shared_cache,
                )
            except HTTPException as exc:
                raise HTTPException(
                    status_code=exc.status_code, detail=f"route[{index}]: {exc.detail}"
                ) from exc
            except (risk_eval.RouteConfigError, risk_eval.RouteTooLongError) as exc:
                raise HTTPException(status_code=422, detail=f"route[{index}]: {exc}") from exc
            except LiveWeatherProviderError as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc
            except requests.RequestException as exc:
                raise HTTPException(
                    status_code=502,
                    detail=f"weather provider request failed: {exc}",
                ) from exc
            if context:
                scored = _apply_route_context(scored)
            candidates.append({"index": index, "label": candidate.label, **scored})

        # With the overlay on, rank by the hazard-adjusted aggregate ("which route
        # is safest *now*"); otherwise rank by the base model aggregate.
        if context:
            metric = (
                "adjusted_route_risk_score_mean"
                if objective == "mean"
                else "adjusted_route_risk_score_max"
            )
            order = sorted(range(len(candidates)), key=lambda i: candidates[i]["context"][metric])
            ranking_basis = "adjusted_context"
        else:
            metric = "route_risk_score_mean" if objective == "mean" else "route_risk_score_max"
            order = sorted(range(len(candidates)), key=lambda i: candidates[i][metric])
            ranking_basis = "base"
        for position, candidate_index in enumerate(order):
            candidates[candidate_index]["rank"] = position + 1
            candidates[candidate_index]["recommended"] = position == 0
        recommended_index = order[0]

        result = {
            "objective": objective,
            "ranking_basis": ranking_basis,
            "mode": candidates[0]["mode"],
            "model_version": deps.model_version,
            "recommended_index": recommended_index,
            "recommended_label": candidates[recommended_index]["label"],
            "candidates": candidates,
        }
        cache_control = "no-store" if result["mode"] == "live" else "public, max-age=3600"
        if output_format.strip().lower() == "geojson":
            return JSONResponse(
                content=_compare_geojson(result),
                media_type="application/geo+json",
                headers={"Cache-Control": cache_control},
            )
        response.headers["Cache-Control"] = cache_control
        return result

    @router.get(
        "/risk/area",
        response_model=None,
        summary="Scored road segments within a bounding box (JSON or GeoJSON)",
    )
    def risk_area(
        response: Response,
        min_lat: float = Query(..., ge=-90.0, le=90.0),
        max_lat: float = Query(..., ge=-90.0, le=90.0),
        min_lon: float = Query(..., ge=-180.0, le=180.0),
        max_lon: float = Query(..., ge=-180.0, le=180.0),
        forecast_hours: int = Query(0, ge=0, le=48),
        provider: str = Query("auto"),
        limit: int = Query(1500, ge=1, le=5000),
        output_format: str = Query("json", alias="format", description="'json' or 'geojson'"),
    ):
        _validate_provider(provider)
        try:
            result = segment_runtime.score_segments_in_bbox(
                min_lat=min_lat,
                max_lat=max_lat,
                min_lon=min_lon,
                max_lon=max_lon,
                forecast_hours=forecast_hours,
                provider=provider,
                limit=limit,
            )
        except LiveWeatherProviderError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except requests.RequestException as exc:
            raise HTTPException(
                status_code=502,
                detail=f"weather provider request failed: {exc}",
            ) from exc

        if output_format.strip().lower() == "geojson":
            return JSONResponse(
                content=_area_geojson(result),
                media_type="application/geo+json",
                headers={"Cache-Control": "no-store"},
            )
        response.headers["Cache-Control"] = "no-store"
        return result

    @router.get(
        "/hotspots",
        response_model=None,
        summary="Ranked crash-risk hotspots in a bounding box (by risk or risk-vs-typical delta)",
    )
    def hotspots(
        response: Response,
        min_lat: float = Query(..., ge=-90.0, le=90.0),
        max_lat: float = Query(..., ge=-90.0, le=90.0),
        min_lon: float = Query(..., ge=-180.0, le=180.0),
        max_lon: float = Query(..., ge=-180.0, le=180.0),
        forecast_hours: int = Query(0, ge=0, le=48),
        provider: str = Query("auto"),
        top_n: int = Query(50, ge=1, le=500),
        rank_by: str = Query("risk", description="'risk' or 'delta' (risk vs typical)"),
        output_format: str = Query("json", alias="format", description="'json' or 'geojson'"),
    ):
        _validate_provider(provider)
        rank_norm = rank_by.strip().lower()
        if rank_norm not in {"risk", "delta"}:
            raise HTTPException(status_code=422, detail="rank_by must be 'risk' or 'delta'")
        try:
            result = segment_runtime.rank_hotspots_in_bbox(
                min_lat=min_lat,
                max_lat=max_lat,
                min_lon=min_lon,
                max_lon=max_lon,
                forecast_hours=forecast_hours,
                provider=provider,
                top_n=top_n,
                rank_by=rank_norm,
            )
        except LiveWeatherProviderError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except requests.RequestException as exc:
            raise HTTPException(
                status_code=502,
                detail=f"weather provider request failed: {exc}",
            ) from exc

        if output_format.strip().lower() == "geojson":
            return JSONResponse(
                content=_hotspots_geojson(result),
                media_type="application/geo+json",
                headers={"Cache-Control": "no-store"},
            )
        response.headers["Cache-Control"] = "no-store"
        return result

    @router.get(
        "/heatmap",
        response_model=None,
        summary="Climatological risk heatmap grid for a time window (staging/planning)",
    )
    def heatmap(
        response: Response,
        min_lat: float = Query(..., ge=-90.0, le=90.0),
        max_lat: float = Query(..., ge=-90.0, le=90.0),
        min_lon: float = Query(..., ge=-180.0, le=180.0),
        max_lon: float = Query(..., ge=-180.0, le=180.0),
        day_of_week: int = Query(1, ge=1, le=7, description="Monday=1..Sunday=7"),
        hour: int = Query(0, ge=0, le=23),
        min_risk: float = Query(0.0, ge=0.0, le=1.0, description="only return cells at/above this risk"),
        max_cells: int = Query(2000, ge=1, le=20000),
        output_format: str = Query("json", alias="format", description="'json' or 'geojson'"),
    ):
        response.headers["Cache-Control"] = "public, max-age=3600"
        frame_idx = (day_of_week - 1) * 24 + hour
        cells = _sample_risk_grid(
            deps.risk_cube,
            deps.coverage,
            frame_idx,
            (min_lat, max_lat, min_lon, max_lon),
            max_cells,
            min_risk,
        )
        frame_label = (
            deps.frame_labels[frame_idx] if frame_idx < len(deps.frame_labels) else str(frame_idx)
        )
        result = {
            "frame_idx": frame_idx,
            "frame_label": frame_label,
            "cell_count": len(cells),
            "cells": cells,
        }
        if output_format.strip().lower() == "geojson":
            return JSONResponse(
                content=_heatmap_geojson(result),
                media_type="application/geo+json",
                headers={"Cache-Control": "public, max-age=3600"},
            )
        return result

    @router.get(
        "/grants/summary",
        response_model=None,
        summary="Headline safety-analysis summary for a jurisdiction (SS4A / HSIP)",
    )
    def grants_summary(
        response: Response,
        geoid: str = Query(
            ..., description="jurisdiction GEOID: state (2-digit), county (5), or tract (11)"
        ),
    ) -> dict:
        response.headers["Cache-Control"] = "public, max-age=3600"
        summary = deps.grant_provider().summary(geoid.strip())
        if summary is None:
            raise HTTPException(
                status_code=404,
                detail=(
                    f"no grant dataset for GEOID '{geoid}'; "
                    "run scripts/build_grant_dataset.py to generate it"
                ),
            )
        return summary

    @router.get(
        "/grants/hin",
        response_model=None,
        summary="High Injury Network corridors for a jurisdiction or bbox (JSON or GeoJSON)",
    )
    def grants_hin(
        response: Response,
        geoid: str | None = Query(None, description="jurisdiction GEOID (takes precedence over bbox)"),
        min_lat: float | None = Query(None, ge=-90.0, le=90.0),
        max_lat: float | None = Query(None, ge=-90.0, le=90.0),
        min_lon: float | None = Query(None, ge=-180.0, le=180.0),
        max_lon: float | None = Query(None, ge=-180.0, le=180.0),
        top_n: int = Query(100, ge=1, le=1000),
        output_format: str = Query("json", alias="format", description="'json' or 'geojson'"),
    ):
        response.headers["Cache-Control"] = "public, max-age=3600"
        store = deps.grant_provider()
        bbox_values = (min_lat, max_lat, min_lon, max_lon)

        if geoid:
            corridors = store.hin_corridors(geoid.strip())
            if corridors is None:
                raise HTTPException(
                    status_code=404,
                    detail=(
                        f"no grant dataset for GEOID '{geoid}'; "
                        "run scripts/build_grant_dataset.py to generate it"
                    ),
                )
            corridors = corridors[:top_n]
            scope = {"geoid": geoid.strip()}
        elif any(value is not None for value in bbox_values):
            if any(value is None for value in bbox_values):
                raise HTTPException(
                    status_code=422,
                    detail="bbox requires all of min_lat, max_lat, min_lon, max_lon",
                )
            if min_lat > max_lat or min_lon > max_lon:
                raise HTTPException(status_code=422, detail="bbox min must be <= max")
            corridors = store.hin_corridors_in_bbox(bbox_values, top_n=top_n)
            scope = {"bbox": [min_lat, max_lat, min_lon, max_lon]}
        else:
            raise HTTPException(
                status_code=422,
                detail="provide a geoid or a bounding box (min_lat, max_lat, min_lon, max_lon)",
            )

        if output_format.strip().lower() == "geojson":
            return JSONResponse(
                content=_grants_hin_geojson(corridors),
                media_type="application/geo+json",
                headers={"Cache-Control": "public, max-age=3600"},
            )
        return {**scope, "count": len(corridors), "corridors": corridors}

    @router.get(
        "/grants/report",
        response_model=None,
        summary="Full downloadable safety-analysis report for a jurisdiction (JSON or HTML)",
    )
    def grants_report(
        response: Response,
        geoid: str = Query(..., description="jurisdiction GEOID: state (2), county (5), or tract (11)"),
        output_format: str = Query("json", alias="format", description="'json' or 'html'"),
    ):
        report = deps.grant_provider().get_report(geoid.strip())
        if report is None:
            raise HTTPException(
                status_code=404,
                detail=(
                    f"no grant dataset for GEOID '{geoid}'; "
                    "run scripts/build_grant_dataset.py to generate it"
                ),
            )
        if output_format.strip().lower() == "html":
            # geoid reached here only via valid_geoid (digits) -> safe filename.
            filename = f"safety-analysis-{geoid.strip()}.html"
            return HTMLResponse(
                content=grant_html.render_report(report),
                headers={
                    "Cache-Control": "public, max-age=3600",
                    "Content-Disposition": f'attachment; filename="{filename}"',
                },
            )
        response.headers["Cache-Control"] = "public, max-age=3600"
        return report

    @router.get(
        "/equity/point",
        response_model=None,
        summary="Tract equity (SVI + Justice40 disadvantaged) at a location",
    )
    def equity_point(
        response: Response,
        lat: float = Query(..., ge=-90.0, le=90.0),
        lon: float = Query(..., ge=-180.0, le=180.0),
    ) -> dict:
        response.headers["Cache-Control"] = "public, max-age=3600"
        return {"lat": lat, "lon": lon, **deps.equity_provider(lat, lon)}

    @router.get(
        "/equity/hotspots",
        response_model=None,
        summary="High-risk segments in disadvantaged / high-SVI tracts (JSON or GeoJSON)",
    )
    def equity_hotspots(
        response: Response,
        min_lat: float | None = Query(None, ge=-90.0, le=90.0),
        max_lat: float | None = Query(None, ge=-90.0, le=90.0),
        min_lon: float | None = Query(None, ge=-180.0, le=180.0),
        max_lon: float | None = Query(None, ge=-180.0, le=180.0),
        top_n: int = Query(50, ge=1, le=500),
        min_risk: float = Query(0.0, ge=0.0, le=1.0),
        only_disadvantaged: bool = Query(False, description="restrict to Justice40 tracts"),
        min_svi: float | None = Query(None, ge=0.0, le=1.0, description="minimum SVI percentile"),
        rank_by: str = Query("priority", description="'priority' (equity-weighted) or 'risk'"),
        output_format: str = Query("json", alias="format", description="'json' or 'geojson'"),
    ):
        response.headers["Cache-Control"] = "public, max-age=3600"
        bbox_values = (min_lat, max_lat, min_lon, max_lon)
        bbox = None
        if any(value is not None for value in bbox_values):
            if any(value is None for value in bbox_values):
                raise HTTPException(
                    status_code=422,
                    detail="bbox requires all of min_lat, max_lat, min_lon, max_lon",
                )
            if min_lat > max_lat or min_lon > max_lon:
                raise HTTPException(status_code=422, detail="bbox min must be <= max")
            bbox = bbox_values

        records = deps.equity_overlay_provider().hotspots(
            bbox=bbox,
            top_n=top_n,
            min_risk=min_risk,
            only_disadvantaged=only_disadvantaged,
            min_svi=min_svi,
            rank_by=rank_by,
        )
        if output_format.strip().lower() == "geojson":
            return JSONResponse(
                content=_equity_hotspots_geojson(records),
                media_type="application/geo+json",
                headers={"Cache-Control": "public, max-age=3600"},
            )
        return {"count": len(records), "hotspots": records}

    @router.get(
        "/equity/summary",
        response_model=None,
        summary="Crash/risk equity disparity for a jurisdiction (or the whole dataset)",
    )
    def equity_summary(
        response: Response,
        geoid: str | None = Query(
            None, description="state/county/tract GEOID prefix; omit for the whole dataset"
        ),
    ) -> dict:
        response.headers["Cache-Control"] = "public, max-age=3600"
        return deps.equity_overlay_provider().summary(geoid=geoid.strip() if geoid else None)

    @router.get(
        "/equity/choropleth",
        response_model=None,
        summary="Tract-level equity map (GeoJSON) by SVI / Justice40 / risk",
    )
    def equity_choropleth(
        response: Response,
        min_lat: float | None = Query(None, ge=-90.0, le=90.0),
        max_lat: float | None = Query(None, ge=-90.0, le=90.0),
        min_lon: float | None = Query(None, ge=-180.0, le=180.0),
        max_lon: float | None = Query(None, ge=-180.0, le=180.0),
        output_format: str = Query("geojson", alias="format", description="'geojson' or 'json'"),
    ):
        response.headers["Cache-Control"] = "public, max-age=3600"
        bbox_values = (min_lat, max_lat, min_lon, max_lon)
        bbox = None
        if any(value is not None for value in bbox_values):
            if any(value is None for value in bbox_values):
                raise HTTPException(
                    status_code=422,
                    detail="bbox requires all of min_lat, max_lat, min_lon, max_lon",
                )
            if min_lat > max_lat or min_lon > max_lon:
                raise HTTPException(status_code=422, detail="bbox min must be <= max")
            bbox = bbox_values

        records = deps.equity_overlay_provider().tract_records(bbox=bbox)
        if output_format.strip().lower() == "json":
            return {"count": len(records), "tracts": records}
        return JSONResponse(
            content=_equity_choropleth_geojson(records),
            media_type="application/geo+json",
            headers={"Cache-Control": "public, max-age=3600"},
        )

    @router.get(
        "/countermeasures/segment",
        response_model=None,
        summary="Ranked FHWA countermeasures with CMF benefit-cost for a segment",
    )
    def countermeasures_segment(
        response: Response,
        segment_id: str = Query(..., description="HIN segment id"),
        top_n: int = Query(5, ge=1, le=20),
    ) -> dict:
        response.headers["Cache-Control"] = "public, max-age=3600"
        result = deps.countermeasure_provider().recommend(segment_id.strip(), top_n=top_n)
        if result is None:
            raise HTTPException(
                status_code=404,
                detail=f"no segment '{segment_id}' in the High Injury Network",
            )
        return result

    @router.get(
        "/countermeasures/hotspots",
        response_model=None,
        summary="Top crash-risk segments each with a recommended treatment + BCR (JSON or GeoJSON)",
    )
    def countermeasures_hotspots(
        response: Response,
        min_lat: float | None = Query(None, ge=-90.0, le=90.0),
        max_lat: float | None = Query(None, ge=-90.0, le=90.0),
        min_lon: float | None = Query(None, ge=-180.0, le=180.0),
        max_lon: float | None = Query(None, ge=-180.0, le=180.0),
        top_n: int = Query(50, ge=1, le=500),
        min_fatal_crashes: float = Query(0.0, ge=0.0),
        output_format: str = Query("json", alias="format", description="'json' or 'geojson'"),
    ):
        response.headers["Cache-Control"] = "public, max-age=3600"
        bbox_values = (min_lat, max_lat, min_lon, max_lon)
        bbox = None
        if any(value is not None for value in bbox_values):
            if any(value is None for value in bbox_values):
                raise HTTPException(
                    status_code=422,
                    detail="bbox requires all of min_lat, max_lat, min_lon, max_lon",
                )
            if min_lat > max_lat or min_lon > max_lon:
                raise HTTPException(status_code=422, detail="bbox min must be <= max")
            bbox = bbox_values

        hotspots = deps.countermeasure_provider().hotspots(
            bbox=bbox, top_n=top_n, min_fatal_crashes=min_fatal_crashes
        )
        if output_format.strip().lower() == "geojson":
            return JSONResponse(
                content=_countermeasure_hotspots_geojson(hotspots),
                media_type="application/geo+json",
                headers={"Cache-Control": "public, max-age=3600"},
            )
        return {"count": len(hotspots), "hotspots": hotspots}

    def _authorized_watch(watch_id: str, token: str) -> dict:
        store = deps.watch_store_provider()
        record = store.get_watch(watch_id)
        if record is None:
            raise HTTPException(status_code=404, detail="watch not found")
        if store.get_watch_authorized(watch_id, token) is None:
            raise HTTPException(status_code=403, detail="invalid watch token")
        return record

    @router.post(
        "/watches",
        status_code=201,
        summary="Create a risk watch (point, route, or area); token returned once",
    )
    def create_watch(response: Response, body: WatchCreateRequest) -> dict:
        response.headers["Cache-Control"] = "no-store"
        kind = body.kind.strip().lower()
        params = _validate_watch_params(kind, body.params)
        _validate_provider(params["provider"])
        if body.channel.strip().lower() == "email" and "@" not in (body.email or ""):
            raise HTTPException(
                status_code=422, detail="email channel requires a valid email address"
            )
        try:
            record = deps.watch_store_provider().create_watch(
                kind=kind,
                params=params,
                threshold_level=body.threshold_level,
                channel=body.channel,
                webhook_url=body.webhook_url,
                email=body.email,
                cooldown_minutes=body.cooldown_minutes,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return public_view(record, include_secrets=True)

    @router.get("/watches/{watch_id}", summary="Watch status (the polling channel)")
    def get_watch(response: Response, watch_id: str, token: str = Query(...)) -> dict:
        response.headers["Cache-Control"] = "no-store"
        return public_view(_authorized_watch(watch_id, token))

    @router.patch("/watches/{watch_id}", summary="Pause or resume a watch")
    def update_watch(
        response: Response, watch_id: str, body: WatchUpdateRequest, token: str = Query(...)
    ) -> dict:
        response.headers["Cache-Control"] = "no-store"
        _authorized_watch(watch_id, token)
        record = deps.watch_store_provider().set_active(watch_id, token, body.active)
        return public_view(record)

    @router.delete("/watches/{watch_id}", summary="Delete a watch")
    def delete_watch(response: Response, watch_id: str, token: str = Query(...)) -> dict:
        response.headers["Cache-Control"] = "no-store"
        _authorized_watch(watch_id, token)
        deps.watch_store_provider().delete_watch(watch_id, token)
        return {"deleted": True, "id": watch_id}

    # --- API keys / tiering (Horizon 4) ---
    def _api_key_store():
        store = deps.api_key_store_provider() if deps.api_key_store_provider else None
        if not deps.api_keys_enabled or store is None:
            raise HTTPException(
                status_code=404, detail="API keys are not enabled on this deployment"
            )
        return store

    def _require_admin(admin_token: str | None):
        store = _api_key_store()
        configured = deps.api_key_admin_token
        if not configured:
            raise HTTPException(
                status_code=404,
                detail="API key management is not configured on this deployment",
            )
        if not admin_token or not hmac.compare_digest(str(admin_token), str(configured)):
            raise HTTPException(status_code=401, detail="invalid or missing admin token")
        return store

    def _key_usage(key_id: str) -> dict:
        meter = deps.api_key_usage_provider() if deps.api_key_usage_provider else None
        if meter is None:
            return {"requests_today": 0, "requests_total": 0, "last_request_at": None}
        usage = meter.usage(api_keys.identity_key(key_id))
        usage.pop("date", None)
        return usage

    @router.post(
        "/keys",
        status_code=201,
        summary="Mint an API key (admin only); the key is shown once",
    )
    def create_api_key(
        response: Response,
        body: ApiKeyCreateRequest,
        x_admin_token: str | None = Header(default=None),
    ) -> dict:
        response.headers["Cache-Control"] = "no-store"
        store = _require_admin(x_admin_token)
        try:
            record = store.create_key(tier=body.tier, label=body.label)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return api_keys.public_view(record, include_secret=True)

    @router.get("/keys", summary="List API keys with usage (admin only)")
    def list_api_keys(
        response: Response, x_admin_token: str | None = Header(default=None)
    ) -> dict:
        response.headers["Cache-Control"] = "no-store"
        store = _require_admin(x_admin_token)
        keys = []
        for record in store.list_keys():
            view = api_keys.public_view(record)
            view["usage"] = _key_usage(record["id"])
            keys.append(view)
        return {"count": len(keys), "keys": keys}

    @router.get("/keys/me", summary="Your API key's tier, limits, and usage")
    def api_key_self(
        response: Response, x_api_key: str | None = Header(default=None)
    ) -> dict:
        response.headers["Cache-Control"] = "no-store"
        store = _api_key_store()
        raw = api_keys.extract_key(x_api_key, None)
        record = store.authenticate(raw) if raw else None
        if record is None:
            raise HTTPException(status_code=401, detail="invalid or missing API key")
        tiers = deps.api_key_tiers or api_keys.TIERS
        spec = tiers.get(record["tier"], {})
        usage = _key_usage(record["id"])
        quota = spec.get("daily_quota")
        remaining = None if quota is None else max(0, int(quota) - int(usage["requests_today"]))
        view = api_keys.public_view(record)
        view["limits"] = {
            "rate_per_min": spec.get("rate_per_min"),
            "daily_quota": quota,
            "quota_remaining_today": remaining,
        }
        view["usage"] = usage
        return view

    @router.post("/keys/{key_id}/revoke", summary="Revoke (deactivate) a key (admin only)")
    def revoke_api_key(
        response: Response, key_id: str, x_admin_token: str | None = Header(default=None)
    ) -> dict:
        response.headers["Cache-Control"] = "no-store"
        store = _require_admin(x_admin_token)
        record = store.set_active(key_id, False)
        if record is None:
            raise HTTPException(status_code=404, detail="no such key")
        return api_keys.public_view(record)

    @router.delete("/keys/{key_id}", summary="Delete a key (admin only)")
    def delete_api_key(
        response: Response, key_id: str, x_admin_token: str | None = Header(default=None)
    ) -> dict:
        response.headers["Cache-Control"] = "no-store"
        store = _require_admin(x_admin_token)
        if not store.delete(key_id):
            raise HTTPException(status_code=404, detail="no such key")
        return {"deleted": True, "id": key_id}

    return router

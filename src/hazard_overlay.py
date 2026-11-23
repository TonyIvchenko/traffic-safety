"""Shared dynamic-hazard screening overlay (work-zone x traffic-speed).

A single pure primitive that multiplies a base model risk score by the current
work-zone (WZDx) and typical traffic-speed (NPMRDS) hazard factors at a point,
clamped to [0, 1]. The base score is never mutated -- this is a transparent
*screening* overlay, not a recalibrated model -- and every applied factor is
listed so the adjustment is auditable.

The same primitive backs both the read API's opt-in ``?context=true`` overlay
(``/v1/risk/point``, ``/risk/route``, ``/risk/route/compare``, ``/advisory/point``)
and the optional ``context`` breach basis for risk watches, so the two surfaces
can never drift apart. Degrade-not-crash: a provider that raises or returns an
unexpected shape is treated as "no hazard here" rather than failing the overlay.
"""

from __future__ import annotations

from typing import Callable, Optional

import traffic_speed
import work_zones

OVERLAY_NOTE = (
    "Screening overlay: the base model score multiplied by current work-zone "
    "and typical traffic-speed hazards. The factors are screening multipliers, "
    "not a recalibrated model, and hazard-layer coverage is uneven."
)


def _absolute_level(score: float) -> str:
    """Default level mapping when the caller supplies no model-quantile mapping."""
    if score < 0.10:
        return "low"
    if score < 0.25:
        return "moderate"
    if score < 0.45:
        return "high"
    return "extreme"


def _finite_float(value, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    if out != out or out in (float("inf"), float("-inf")):  # NaN / inf
        return default
    return out


def compute_overlay(
    base_score: float,
    lat: float,
    lon: float,
    hour: int,
    *,
    work_zone_store,
    traffic_speed_store,
    when=None,
    level_fn: Optional[Callable[[float], str]] = None,
) -> dict:
    """Return the hazard screening overlay for one point.

    ``work_zone_store`` and ``traffic_speed_store`` are injected so the API (its
    request-scoped providers) and the offline watch evaluator (process-wide
    stores) share one implementation. ``when`` may be shared across a batch of
    points (e.g. a route, or a forecast-horizon sample at a future instant) so
    every sample is evaluated against the same moment. ``level_fn`` maps the
    adjusted score to a level word (defaults to the model's standard cutoffs).
    """
    if when is None:
        when = work_zones.utc_now()
    level = level_fn or _absolute_level
    base = _finite_float(base_score)

    factors: list[dict] = []
    combined = 1.0

    try:
        wz = work_zone_store.point_impact(float(lat), float(lon), when=when)
    except (TypeError, ValueError, KeyError, AttributeError):
        wz = None
    if isinstance(wz, dict) and wz.get("in_work_zone") and wz.get("risk_multiplier", 1.0) != 1.0:
        combined *= float(wz["risk_multiplier"])
        factors.append(
            {
                "source": "work_zone",
                "multiplier": wz["risk_multiplier"],
                "detail": {"count": wz.get("count"), "nearest": wz.get("nearest")},
            }
        )

    try:
        speed = traffic_speed_store.lookup(
            float(lat), float(lon), period=traffic_speed.period_for_hour(hour)
        )
    except (TypeError, ValueError, KeyError, AttributeError):
        speed = None
    if (
        isinstance(speed, dict)
        and speed.get("basis") == "npmrds_segment"
        and speed.get("speed_risk_index", 1.0) != 1.0
    ):
        combined *= float(speed["speed_risk_index"])
        factors.append(
            {
                "source": "traffic_speed",
                "multiplier": speed["speed_risk_index"],
                "detail": {
                    "period": speed.get("period"),
                    "congestion_ratio": speed.get("congestion_ratio"),
                    "observed_speed_mph": speed.get("observed_speed_mph"),
                    "reference_speed_mph": speed.get("reference_speed_mph"),
                },
            }
        )

    adjusted = max(0.0, min(1.0, base * combined))
    return {
        "applied": bool(factors),
        "evaluated_at_utc": when.isoformat(),
        "base_risk_score": round(base, 6),
        "factors": factors,
        "combined_multiplier": round(combined, 4),
        "adjusted_risk_score": round(adjusted, 6),
        "adjusted_risk_level": level(adjusted),
        "note": OVERLAY_NOTE,
    }

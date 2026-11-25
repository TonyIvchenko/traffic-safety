"""Evaluate active risk watches and deliver webhook alerts on breaches.

Runs either as a one-shot sweep (cron / systemd timer, like
refresh_segment_tiles.py) or as a long-running daemon that sweeps on a fixed
interval (systemd service). See docs/OPERATIONS.md for deployment.

    python scripts/evaluate_watches.py              # one sweep, evaluate + notify
    python scripts/evaluate_watches.py --dry-run    # one sweep, evaluate only
    python scripts/evaluate_watches.py --interval 300  # daemon: sweep every 5 min

Each active watch is scored with the live predictors; the breach decision is
*relative* — the current risk's percentile within the watched location's own
weekly climatology — so a watch fires when conditions are unusually bad for that
place/time, not merely because dense-urban risk is always high in absolute terms.
When the relative level reaches the watch's threshold and the cooldown has
elapsed, the alert is POSTed to the subscriber's webhook signed with the watch's
secret. Poll-channel watches just get their status refreshed for
GET /v1/watches/{id}.

A watch with ``horizon_hours`` > 0 is a *forecast-horizon* watch: instead of
scoring only the current hour it samples the forecast across the next N hours
and fires on the earliest hour predicted to breach, so subscribers get lead time
(``lead_time_hours``) rather than a same-hour alarm. The full sampled window is
included in the alert as ``forecast``.

A point watch with ``params.context`` set breaches on the work-zone and
traffic-speed *hazard-adjusted* risk (the same screening overlay as
``/v1/risk/point?context=true``) instead of the raw model score, so an alert can
fire when a work zone or congestion pushes a location above its own normal. The
adjustment (factors + combined multiplier) rides along in the alert's
``context`` block, and the raw reading is preserved in ``detail``.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import math
from pathlib import Path
import signal
import sys
import threading

REPO_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_DIR / "src"
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import advisory
import advisory_messages
import hazard_overlay
import notify
import region_index
import regions
import risk_eval
import segment_runtime
from predict import (
    MODEL_BUNDLE,
    _risk_level,
    predict_traffic_safety,
    predict_traffic_safety_live,
    weekly_risk_profile,
)
from traffic_speed import load_traffic_speed_store
from vru_runtime import load_vru_layer
from watch_store import WatchStore, get_default_store, level_at_least
from work_zones import load_work_zone_store

# Map a watch's absolute threshold word to a relative advisory level index
# (Low 1, Moderate 2, Elevated 3, High 4, Extreme 5).
_THRESHOLD_TO_RELATIVE_INDEX = {"low": 1, "moderate": 2, "elevated": 3, "high": 4, "extreme": 5}

# A forecast-horizon watch is sampled at most this many times across its window
# so one watch never costs more than a handful of live-model calls per sweep.
MAX_HORIZON_SAMPLES = 9


def _work_zone_store():
    """Process-wide work-zone store (indirection kept patchable for tests)."""
    return load_work_zone_store()


def _traffic_speed_store():
    """Process-wide traffic-speed store (indirection kept patchable for tests)."""
    return load_traffic_speed_store()


def _vru_layer():
    """Process-wide VRU layer (indirection kept patchable for tests)."""
    return load_vru_layer()


def _hazard_overlay_for(outcome: dict, when: datetime):
    """Hazard screening overlay for a context watch, or None when inapplicable.

    Multiplies the outcome's base risk by the current work-zone and traffic-speed
    hazards at its reference point (the same overlay as
    ``/v1/risk/point?context=true``) so a context watch breaches on live
    conditions, not just the climatological model score. The adjusted-score
    hour comes from the outcome's forecast frame; a broken hazard layer degrades
    to None (no overlay) rather than failing the sweep.
    """
    ref = outcome.get("ref")
    if not isinstance(ref, dict) or ref.get("lat") is None or ref.get("lon") is None:
        return None
    frame = outcome.get("frame_idx")
    hour = (int(frame) % 24) if isinstance(frame, int) else when.hour
    try:
        return hazard_overlay.compute_overlay(
            outcome.get("risk_score", 0.0),
            float(ref["lat"]),
            float(ref["lon"]),
            hour,
            work_zone_store=_work_zone_store(),
            traffic_speed_store=_traffic_speed_store(),
            when=when,
            level_fn=_risk_level,
        )
    except Exception:  # noqa: BLE001 - a broken hazard layer must not stop the sweep
        return None


def _forecast_hours(params: dict, override: int | None) -> int:
    """The forecast offset to score: a horizon sample overrides the watch's own."""
    return int(params.get("forecast_hours", 0)) if override is None else int(override)


def _frame_idx_from(result) -> int | None:
    """Hour-of-week (0-167) from a live prediction's local day/hour, or None."""
    if not isinstance(result, dict):
        return None
    dow = result.get("local_day_of_week")
    hour = result.get("local_hour")
    if isinstance(dow, int) and isinstance(hour, int):
        return (dow - 1) * 24 + hour
    return None


def evaluate_point(params: dict, *, forecast_hours_override: int | None = None) -> dict:
    result = predict_traffic_safety_live(
        lat=float(params["lat"]),
        lon=float(params["lon"]),
        forecast_hours=_forecast_hours(params, forecast_hours_override),
        provider=params.get("provider", "auto"),
    )
    return {
        "risk_score": float(result["risk_score"]),
        "risk_level": result["risk_level"],
        "ref": {"lat": float(params["lat"]), "lon": float(params["lon"])},
        "location_name": None,
        "frame_idx": _frame_idx_from(result),
        "detail": {
            "weather_source": result.get("weather_source"),
            "live_provider": result.get("live_provider"),
            "hazards": (result.get("hazards") or {}).get("labels", []),
        },
    }


def evaluate_vru_point(params: dict, *, forecast_hours_override: int | None = None) -> dict:
    """Score the pedestrian/cyclist (VRU) layer at a point.

    The VRU model is climatological (lat/lon/day/hour/month), so the live
    predictor is used only to resolve the *current* local time at the point (and
    the forecast instant for horizon watches). The breach is relative to that
    point's own VRU weekly normal -- a ``relative`` block is precomputed here from
    the VRU weekly profile, exactly as the region evaluator does for its metro
    climatology -- so a watch fires when VRU risk is unusually high for the time.
    """
    lat, lon = float(params["lat"]), float(params["lon"])
    clock = predict_traffic_safety_live(
        lat=lat,
        lon=lon,
        forecast_hours=_forecast_hours(params, forecast_hours_override),
        provider=params.get("provider", "auto"),
    )
    dow = int(clock.get("local_day_of_week") or 1)
    hour = int(clock.get("local_hour") or 0)
    month = int(clock.get("month") or datetime.now(timezone.utc).month)

    layer = _vru_layer()
    scored = layer.score_point(lat, lon, day_of_week=dow, hour=hour, month=month)
    profile = layer.weekly_profile(lat, lon, month=month)
    relative = advisory.relative_advisory(float(scored["risk_score"]), list(profile))
    return {
        "risk_score": float(scored["risk_score"]),
        "risk_level": scored["risk_level"],
        "ref": {"lat": lat, "lon": lon},
        "relative": relative,
        "location_name": None,
        "frame_idx": _frame_idx_from(clock),
        "detail": {
            "layer": "vru",
            "target": scored.get("target"),
            "in_coverage": scored.get("in_coverage"),
            "confidence": scored.get("confidence"),
            "model_version": scored.get("model_version"),
        },
    }


def evaluate_route(params: dict, *, forecast_hours_override: int | None = None) -> dict:
    points = [(float(lon), float(lat)) for lon, lat in params["waypoints"]]
    scored = risk_eval.score_route(
        points,
        mode="live",
        predict_point=predict_traffic_safety,
        predict_point_live=predict_traffic_safety_live,
        h3_resolution=int(MODEL_BUNDLE.get("resolution", 5)),
        sample_spacing_km=float(params.get("sample_spacing_km", 2.0)),
        forecast_hours=_forecast_hours(params, forecast_hours_override),
        provider=params.get("provider", "auto"),
    )
    riskiest = scored["riskiest_point"]
    return {
        "risk_score": float(scored["route_risk_score_max"]),
        "risk_level": scored["route_risk_level"],
        "ref": {"lat": riskiest["lat"], "lon": riskiest["lon"]},
        "location_name": None,
        "frame_idx": None,
        "detail": {
            "distance_km": scored["distance_km"],
            "high_risk_fraction": scored["high_risk_fraction"],
            "riskiest_point": {
                "lat": scored["riskiest_point"]["lat"],
                "lon": scored["riskiest_point"]["lon"],
            },
        },
    }


def evaluate_area(params: dict, *, forecast_hours_override: int | None = None) -> dict:
    result = segment_runtime.score_segments_in_bbox(
        min_lat=float(params["min_lat"]),
        max_lat=float(params["max_lat"]),
        min_lon=float(params["min_lon"]),
        max_lon=float(params["max_lon"]),
        forecast_hours=_forecast_hours(params, forecast_hours_override),
        provider=params.get("provider", "auto"),
        limit=int(params.get("limit", 100)),
    )
    segments = result.get("segments", [])
    top_score = max((float(s["risk_score"]) for s in segments), default=0.0)
    top = max(segments, key=lambda s: float(s["risk_score"]), default=None)
    ref = None
    if top and top.get("center_lat") is not None and top.get("center_lon") is not None:
        ref = {"lat": float(top["center_lat"]), "lon": float(top["center_lon"])}
    return {
        "risk_score": top_score,
        "risk_level": _risk_level(top_score),
        "ref": ref,
        "location_name": (top["fullname"] if top else None),
        "frame_idx": None,
        "detail": {
            "segment_count": result.get("count", 0),
            "riskiest_segment": (
                {"segment_id": top["segment_id"], "name": top["fullname"]} if top else None
            ),
        },
    }


def evaluate_region(params: dict, *, forecast_hours_override: int | None = None) -> dict:
    region = regions.get_region(params.get("region_id"))
    if region is None:
        raise ValueError(f"unknown region_id: {params.get('region_id')!r}")
    forecast_hours = _forecast_hours(params, forecast_hours_override)
    provider = params.get("provider", "auto")

    captured: dict = {}

    def _predict(point_lat, point_lon):
        result = predict_traffic_safety_live(
            lat=point_lat, lon=point_lon, forecast_hours=forecast_hours, provider=provider
        )
        if isinstance(result, dict):
            if "month" not in captured and isinstance(result.get("month"), int):
                captured["month"] = result["month"]
            if "frame_idx" not in captured:
                frame = _frame_idx_from(result)
                if frame is not None:
                    captured["frame_idx"] = frame
        return result

    index = region_index.live_region_index(_predict, region)
    if index is None or index["status"] != "ok":
        raise RuntimeError(f"live weather unavailable across region {region['id']!r}")

    live_score = float(index["risk_score"])
    month = captured.get("month", datetime.now(timezone.utc).month)
    profile = region_index.region_weekly_profile_batched(weekly_risk_profile, region, month=month)
    # The region's own weekly climatology (p90 over its grid) is the reference, so
    # the breach is relative to that metro's normal — precomputed here rather than
    # via the point-based relative_assessment the other kinds use.
    relative = region_index.relative_advisory_from_profile(profile, value=live_score, region=region)
    min_lat, max_lat, min_lon, max_lon = regions.region_bbox(region)
    return {
        "risk_score": live_score,
        "risk_level": _risk_level(live_score),
        "ref": {"lat": round((min_lat + max_lat) / 2, 6), "lon": round((min_lon + max_lon) / 2, 6)},
        "relative": relative,
        "location_name": region["name"],
        "frame_idx": captured.get("frame_idx"),
        "detail": {
            "region_id": region["id"],
            "region_name": region["name"],
            "status": index["status"],
            "sample_count": index["sample_count"],
            "failed_points": index["failed_points"],
            "risk_mean": index["risk_mean"],
            "risk_p90": index["risk_p90"],
        },
    }


EVALUATORS = {
    "point": evaluate_point,
    "vru": evaluate_vru_point,
    "route": evaluate_route,
    "area": evaluate_area,
    "region": evaluate_region,
}


def relative_breach(level_index, threshold_level) -> bool:
    """True when a relative advisory level meets a watch's threshold word."""
    target = _THRESHOLD_TO_RELATIVE_INDEX.get(str(threshold_level).strip().lower(), 99)
    try:
        return int(level_index) >= target
    except (TypeError, ValueError):
        return False


def relative_assessment(risk_score, ref, *, month: int):
    """Relative advisory of a score vs its reference cell's weekly climatology.

    Returns the :func:`advisory.relative_advisory` block, or None when there is no
    usable reference point (the caller then falls back to the absolute level).
    """
    if not isinstance(ref, dict):
        return None
    try:
        profile = weekly_risk_profile(float(ref["lat"]), float(ref["lon"]), int(month))
    except Exception:  # noqa: BLE001 - a bad reference falls back to absolute, never fatal
        return None
    return advisory.relative_advisory(risk_score, list(profile))


def _horizon_offsets(horizon_hours: int) -> list[int]:
    """Forecast offsets (hours ahead) to sample across a watch's look-ahead window.

    Always includes 0 (now) and ``horizon_hours`` (the far edge), spaced so no
    watch exceeds :data:`MAX_HORIZON_SAMPLES` live-model calls. ``horizon_hours``
    <= 0 means a single-shot watch, handled by the caller (not here).
    """
    horizon = max(1, int(horizon_hours))
    step = max(1, math.ceil(horizon / (MAX_HORIZON_SAMPLES - 1)))
    offsets = list(range(0, horizon + 1, step))
    if offsets[-1] != horizon:
        offsets.append(horizon)
    return offsets


def _decide(outcome: dict, watch: dict, month: int):
    """(level, breached, relative) for one scored outcome, relative with fallback.

    An evaluator may precompute its own ``relative`` block (region watches score
    against the metro's weekly normal); otherwise it is derived from the outcome's
    reference point. Either way the breach falls back to the absolute level when
    no usable local-normal reference exists.
    """
    relative = outcome.get("relative")
    if relative is None:
        relative = relative_assessment(outcome["risk_score"], outcome.get("ref"), month=month)
    if relative is not None and relative.get("basis") == "relative_to_local_weekly_normal":
        level = str(relative["level"]).lower()
        return level, relative_breach(relative["level_index"], watch["threshold_level"]), relative
    level = outcome["risk_level"]
    return level, level_at_least(level, watch["threshold_level"]), relative


def _assess_watch(watch: dict, now: datetime) -> dict:
    """Score a watch, scanning its forecast horizon when it has one.

    Returns the decision that drives notification: the earliest hour predicted to
    breach (maximum lead time) when any does, otherwise the current hour for
    status. ``forecast`` is the per-hour sampled window (None for single-shot).
    """
    params = watch["params"]
    evaluator = EVALUATORS[watch["kind"]]
    horizon = int(params.get("horizon_hours", 0) or 0)
    context_on = bool(params.get("context"))
    # None => evaluator honors the watch's own forecast_hours (single-shot, back-compat).
    offsets = _horizon_offsets(horizon) if horizon > 0 else [None]

    samples = []
    forecast = []
    for offset in offsets:
        outcome = evaluator(params, forecast_hours_override=offset)
        context = None
        decision = outcome
        if context_on:
            # Score the work-zone/traffic-speed overlay at this sample's instant,
            # then decide the breach on the hazard-adjusted risk. The base outcome
            # is kept intact for the payload; context carries the adjustment.
            context = _hazard_overlay_for(outcome, now + timedelta(hours=int(offset or 0)))
            if context is not None and context["applied"]:
                decision = {
                    **outcome,
                    "risk_score": context["adjusted_risk_score"],
                    "risk_level": context["adjusted_risk_level"],
                }
        level, breached, relative = _decide(decision, watch, now.month)
        samples.append({"offset": offset, "level": level, "breached": breached,
                        "relative": relative, "outcome": outcome, "context": context})
        if horizon > 0:
            forecast.append({
                "hour": int(offset),
                "risk_level": level,
                "basis": relative.get("basis") if relative else "absolute",
                "percentile": relative.get("percentile") if relative else None,
                "breached": breached,
            })

    breaching = [s for s in samples if s["breached"]]
    if breaching:
        chosen = min(breaching, key=lambda s: s["offset"] if s["offset"] is not None else 0)
        lead_time = chosen["offset"]
    else:
        chosen = samples[0]  # offset 0 / current hour, for status
        lead_time = None

    return {
        "level": chosen["level"],
        "breached": bool(breaching),
        "relative": chosen["relative"],
        "outcome": chosen["outcome"],
        "context": chosen["context"],
        "lead_time_hours": lead_time,
        "horizon_hours": horizon,
        "forecast": forecast or None,
    }


def _cooldown_active(watch: dict, now: datetime) -> bool:
    last = watch.get("last_notified_at")
    if not last:
        return False
    return now - datetime.fromisoformat(last) < timedelta(minutes=int(watch["cooldown_minutes"]))


def _advisory_summary(advisory_block, level) -> dict:
    """The full advisory block for the alert, from the relative/advisory dict."""
    if isinstance(advisory_block, dict):
        return {
            "level": advisory_block.get("level"),
            "level_index": advisory_block.get("level_index"),
            "color": advisory_block.get("color"),
            "advice": advisory_block.get("advice"),
            "message": advisory_block.get("message"),
            "basis": advisory_block.get("basis", "absolute"),
            "relative_descriptor": advisory_block.get("relative_descriptor"),
            "percentile": advisory_block.get("percentile"),
        }
    return {
        "level": str(level).title(),
        "level_index": None,
        "color": None,
        "advice": None,
        "message": None,
        "basis": "absolute",
        "relative_descriptor": None,
        "percentile": None,
    }


def _alert_payload(watch: dict, now: datetime, assessment: dict) -> dict:
    """The channel-independent alert body (also the webhook JSON).

    Carries a ready-to-use ``headline`` sentence, the full ``advisory`` block,
    honest ``caveats`` and a ``location`` label so subscribers (and downstream
    apps) do not have to reconstruct the prose from raw fields.
    """
    level = assessment["level"]
    outcome = assessment["outcome"]
    detail = outcome.get("detail") or {}
    context = assessment.get("context")
    context_applied = bool(context and context.get("applied"))
    # When a context watch's hazards fire, the breach is on the adjusted risk, so
    # the alert speaks in adjusted terms; the base reading stays in context/detail.
    risk_score = context["adjusted_risk_score"] if context_applied else outcome["risk_score"]
    advisory_block = assessment["relative"] if isinstance(assessment["relative"], dict) else None
    basis = advisory_block.get("basis", "absolute") if advisory_block else "absolute"
    ref = outcome.get("ref") or {}
    location = {
        "name": outcome.get("location_name"),
        "lat": ref.get("lat"),
        "lon": ref.get("lon"),
    }
    headline = (
        advisory_messages.compose(
            advisory_block, location_name=location["name"], frame_idx=outcome.get("frame_idx")
        )
        if advisory_block
        else f"{str(level).title()} road risk for your {watch['kind']} watch."
    )
    return {
        "watch_id": watch["id"],
        "kind": watch["kind"],
        "evaluated_at_utc": now.isoformat(),
        "risk_score": risk_score,
        "risk_level": level,
        "headline": headline,
        "advisory": _advisory_summary(advisory_block, level),
        "context": context,
        "caveats": advisory_messages.caveats(
            mode="live", basis=basis, live_incomplete=bool(detail.get("failed_points"))
        ),
        "location": location,
        "percentile": advisory_block.get("percentile") if advisory_block else None,
        "basis": basis,
        "relative_descriptor": advisory_block.get("relative_descriptor") if advisory_block else None,
        "lead_time_hours": assessment["lead_time_hours"],
        "horizon_hours": assessment["horizon_hours"],
        "forecast": assessment["forecast"],
        "threshold_level": watch["threshold_level"],
        "params": watch["params"],
        "detail": {**detail, "absolute_risk_level": outcome["risk_level"]},
    }


def _email_message(watch: dict, payload: dict) -> tuple[str, str]:
    """A plain-text subject/body built from a prepared alert ``payload``."""
    advisory_block = payload["advisory"]
    level = str(advisory_block.get("level") or payload["risk_level"]).title()
    where = f" for {payload['location']['name']}" if payload["location"].get("name") else ""
    subject = f"[RoadRiskMonitor] {level} risk alert{where} ({watch['kind']} watch)"

    lines = [payload["headline"]]
    lead = payload.get("lead_time_hours")
    if lead:
        lines.append(
            f"Predicted about {int(lead)} hour(s) ahead "
            f"(within a {int(payload['horizon_hours'])}-hour forecast horizon)."
        )
    if advisory_block.get("advice"):
        lines.append(str(advisory_block["advice"]))
    if payload.get("caveats"):
        lines += ["", "Notes:"]
        lines += [f"  - {caveat}" for caveat in payload["caveats"]]
    lines += [
        "",
        f"Threshold: {payload['threshold_level']}  |  Watch ID: {watch['id']}",
        "You are receiving this because you subscribed to a RoadRiskMonitor risk watch.",
    ]
    return subject, "\n".join(lines)


def _deliver(watch: dict, now: datetime, assessment: dict) -> dict:
    """Deliver an alert over the watch's channel; returns a delivery record."""
    payload = _alert_payload(watch, now, assessment)
    channel = watch["channel"]
    if channel == "webhook" and watch.get("webhook_url"):
        return notify.post_webhook(watch["webhook_url"], payload, watch["webhook_secret"])
    if channel == "email" and watch.get("email"):
        subject, body = _email_message(watch, payload)
        return notify.send_email(watch["email"], subject, body)
    return {"delivered": False, "error": f"channel {channel!r} has no destination"}


def run_once(store: WatchStore, *, dry_run: bool = False, now: datetime | None = None) -> dict:
    now = now or datetime.now(timezone.utc)
    summary = {"evaluated": 0, "breached": 0, "notified": 0, "errors": 0}
    for watch in store.list_active():
        if watch["kind"] not in EVALUATORS:
            print(f"watch {watch['id']}: unknown kind {watch['kind']!r}")
            summary["errors"] += 1
            continue
        try:
            assessment = _assess_watch(watch, now)
        except Exception as exc:  # one broken watch must not stop the sweep
            print(f"watch {watch['id']} ({watch['kind']}): evaluation failed: {exc}")
            summary["errors"] += 1
            continue

        # Breach: how unusual the risk is for this place/time, scanning the watch's
        # forecast horizon when it has one so the alert carries lead time.
        level = assessment["level"]
        breached = assessment["breached"]

        notified = False
        if (
            breached
            and not dry_run
            and watch["channel"] != "poll"
            and not _cooldown_active(watch, now)
        ):
            delivery = _deliver(watch, now, assessment)
            notified = bool(delivery["delivered"])
            if not notified:
                print(f"watch {watch['id']}: {watch['channel']} delivery failed: {delivery}")

        store.record_evaluation(
            watch["id"], level=level, breached=breached, notified=notified, now_iso=now.isoformat()
        )
        summary["evaluated"] += 1
        summary["breached"] += int(breached)
        summary["notified"] += int(notified)
    return summary


# Set by SIGINT/SIGTERM so daemon mode finishes the current sweep then exits.
_SHUTDOWN = threading.Event()


def _request_shutdown(signum, _frame=None) -> None:
    print(f"evaluate_watches: signal {signum} received; exiting after the current sweep")
    _SHUTDOWN.set()


def _install_signal_handlers() -> None:
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _request_shutdown)
        except (ValueError, OSError):  # e.g. not running in the main thread
            pass


def _log_summary(summary: dict, *, now: datetime | None = None) -> None:
    stamp = (now or datetime.now(timezone.utc)).isoformat()
    print(
        f"{stamp} evaluate_watches "
        f"evaluated={summary['evaluated']} breached={summary['breached']} "
        f"notified={summary['notified']} errors={summary['errors']}"
    )


def run_loop(store: WatchStore, *, interval: float, dry_run: bool = False,
             iterations: int | None = None, wait=None) -> int:
    """Sweep on a fixed interval until a shutdown signal (daemon mode).

    Always runs at least one sweep, then waits ``interval`` seconds between
    sweeps, returning early from the wait when a shutdown signal arrives. ``wait``
    (defaults to the shutdown event's interruptible wait) and ``iterations`` are
    injectable for tests. Returns the number of sweeps performed.
    """
    waiter = wait if wait is not None else _SHUTDOWN.wait
    count = 0
    while True:
        _log_summary(run_once(store, dry_run=dry_run))
        count += 1
        if _SHUTDOWN.is_set() or (iterations is not None and count >= iterations):
            break
        waiter(max(0.0, float(interval)))
    return count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--db", type=Path, default=None, help="override the watch DB path")
    parser.add_argument("--dry-run", action="store_true", help="evaluate without notifying")
    parser.add_argument(
        "--interval",
        type=float,
        default=None,
        help="daemon mode: seconds between sweeps (omit for a single sweep)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    store = WatchStore(args.db) if args.db else get_default_store()
    if args.interval is not None:
        if args.interval <= 0:
            raise SystemExit("--interval must be greater than 0")
        _install_signal_handlers()
        print(f"evaluate_watches: daemon mode, interval={args.interval}s, dry_run={args.dry_run}")
        run_loop(store, interval=args.interval, dry_run=args.dry_run)
        print("evaluate_watches: stopped")
    else:
        _log_summary(run_once(store, dry_run=args.dry_run))


if __name__ == "__main__":
    main()

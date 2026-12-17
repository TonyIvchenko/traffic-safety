from __future__ import annotations

from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
import pytest

REPO_DIR = Path(__file__).resolve().parents[1]
for _path in (REPO_DIR / "scripts", REPO_DIR / "src", REPO_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import train_model as tm
import calibration


def _climatology(rows: list[dict]) -> pd.DataFrame:
    base_columns = ["station_index", "month", "hour_of_week", *tm.WEATHER_FEATURE_NAMES]
    return pd.DataFrame(rows, columns=base_columns)


def test_weather_defaults_average_features_and_zero_fill_nan():
    climatology = _climatology(
        [
            {"station_index": 0, "month": 1, "hour_of_week": 0,
             "temp_c": 10.0, "dewpoint_c": 4.0, "relative_humidity_pct": 60.0,
             "wind_speed_mps": 2.0, "wet_hour": 0.0},
            {"station_index": 0, "month": 1, "hour_of_week": 1,
             "temp_c": 20.0, "dewpoint_c": 6.0, "relative_humidity_pct": 80.0,
             "wind_speed_mps": 4.0, "wet_hour": 1.0},
        ]
    )

    defaults = tm.weather_defaults_from_climatology(climatology)

    assert defaults.dtype == np.float32
    assert defaults.shape == (len(tm.WEATHER_FEATURE_NAMES),)
    assert defaults[0] == pytest.approx(15.0)  # temp mean
    assert defaults[3] == pytest.approx(3.0)  # wind mean


def test_weather_defaults_replace_all_nan_column_with_zero():
    climatology = _climatology(
        [
            {"station_index": 0, "month": 1, "hour_of_week": 0,
             "temp_c": np.nan, "dewpoint_c": 4.0, "relative_humidity_pct": 60.0,
             "wind_speed_mps": 2.0, "wet_hour": 0.0},
        ]
    )
    defaults = tm.weather_defaults_from_climatology(climatology)
    assert defaults[0] == 0.0  # all-NaN temp column collapses to 0.0


def test_build_weather_cube_fills_gaps_and_uses_defaults():
    climatology = _climatology(
        [
            {"station_index": 0, "month": 1, "hour_of_week": 5,
             "temp_c": 10.0, "dewpoint_c": 5.0, "relative_humidity_pct": 60.0,
             "wind_speed_mps": np.nan, "wet_hour": 0.0},
        ]
    )
    weather_defaults = np.array([0.0, 0.0, 0.0, 7.0, 0.0], dtype=np.float32)

    cube = tm.build_weather_cube(climatology, weather_defaults)

    assert cube.shape == (1, 12, 24 * 7, len(tm.WEATHER_FEATURE_NAMES))
    assert cube.dtype == np.float32
    # The observed temperature is preserved at its month/hour slot.
    assert cube[0, 0, 5, 0] == pytest.approx(10.0)
    # Gaps are back-filled, so no NaNs survive.
    assert not np.isnan(cube).any()
    # Wind has no observations anywhere, so it falls back to the provided default.
    assert np.allclose(cube[:, :, :, 3], 7.0)


def test_build_weather_cube_does_not_emit_runtime_warnings():
    # Sparse climatology used to leak "Mean of empty slice" RuntimeWarnings.
    climatology = _climatology(
        [
            {"station_index": 0, "month": 1, "hour_of_week": 5,
             "temp_c": 10.0, "dewpoint_c": 5.0, "relative_humidity_pct": 60.0,
             "wind_speed_mps": np.nan, "wet_hour": 0.0},
        ]
    )
    weather_defaults = np.zeros(len(tm.WEATHER_FEATURE_NAMES), dtype=np.float32)

    with warnings.catch_warnings():
        warnings.simplefilter("error", category=RuntimeWarning)
        tm.build_weather_cube(climatology, weather_defaults)


def _candidate_cells() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "cell_id": ["a", "b"],
            "center_lat": [34.0, 41.0],
            "center_lon": [-118.0, -87.0],
            "station_index": [0, 1],
        }
    )


def test_build_context_summarizes_history_and_geometry():
    history = pd.DataFrame(
        {
            "cell_id": ["a", "a", "b"],
            "hour_of_week": [5, 5, 10],
        }
    )

    context = tm.build_context(history, _candidate_cells())

    assert context.lat_by_cell["a"] == pytest.approx(34.0)
    assert context.lon_by_cell["b"] == pytest.approx(-87.0)
    assert context.total_by_cell["a"] == 2
    assert context.hour_by_cell[("a", 5)] == 2
    assert context.hour_by_cell[("b", 10)] == 1


def test_sample_negatives_is_deterministic_and_well_formed():
    candidate_cells = _candidate_cells()
    first = tm.sample_negatives(2022, 50, candidate_cells, np.random.default_rng(7))
    second = tm.sample_negatives(2022, 50, candidate_cells, np.random.default_rng(7))

    assert len(first) == 50
    assert list(first.columns) == [
        "cell_id", "station_index", "month", "day", "hour", "hour_of_week"
    ]
    # Same seed -> identical samples.
    pd.testing.assert_frame_equal(first, second)
    assert set(first["cell_id"]).issubset({"a", "b"})
    assert first["hour_of_week"].between(0, 167).all()
    assert first["month"].between(1, 12).all()
    assert first["hour"].between(0, 23).all()


def _feature_values(base: float) -> dict[str, float]:
    return {name: base + idx for idx, name in enumerate(tm.WEATHER_FEATURE_NAMES)}


def test_prepare_climatology_lookup_prefixes_feature_columns():
    climatology = pd.DataFrame(
        [{"station_index": 0, "month": 1, "hour_of_week": 5, **_feature_values(10.0)}]
    )

    lookup = tm.prepare_climatology_lookup(climatology)

    assert list(lookup.columns) == (
        tm.WEATHER_CLIMATOLOGY_KEYS + [f"clim_{name}" for name in tm.WEATHER_FEATURE_NAMES]
    )
    assert lookup.iloc[0]["clim_temp_c"] == pytest.approx(10.0)


def test_attach_weather_features_prefers_exact_then_climatology_then_default():
    exact_weather = pd.DataFrame(
        [{"station_index": 0, "month": 1, "day": 2, "hour": 3, **_feature_values(20.0)}]
    )
    climatology_lookup = tm.prepare_climatology_lookup(
        pd.DataFrame(
            [{"station_index": 0, "month": 1, "hour_of_week": 5, **_feature_values(10.0)}]
        )
    )
    weather_defaults = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float32)
    rows = pd.DataFrame(
        [
            {"station_index": 0, "month": 1, "day": 2, "hour": 3, "hour_of_week": 5},  # exact hit
            {"station_index": 0, "month": 1, "day": 9, "hour": 9, "hour_of_week": 5},  # climatology
            {"station_index": 0, "month": 1, "day": 9, "hour": 9, "hour_of_week": 99},  # default
        ]
    )

    merged, exact_hit_rate = tm.attach_weather_features(
        rows, exact_weather, climatology_lookup, weather_defaults
    )

    assert merged["temp_c"].tolist() == [20.0, 10.0, 1.0]
    assert exact_hit_rate == pytest.approx(1.0 / 3.0)
    # Helper columns are dropped from the result.
    assert not [col for col in merged.columns if col.startswith(("exact_", "clim_"))]


def test_build_examples_maps_cell_geometry_and_history():
    history = pd.DataFrame({"cell_id": ["a", "a"], "hour_of_week": [5, 5]})
    context = tm.build_context(history, _candidate_cells())
    rows = pd.DataFrame(
        [
            {"cell_id": "a", "hour_of_week": 5, "month": 9, **_feature_values(18.0)},
            {"cell_id": "z", "hour_of_week": 5, "month": 9, **_feature_values(0.0)},  # unknown cell
        ]
    )

    features = tm.build_examples(rows, context)

    assert features.shape == (2, 16)
    # Columns 0/1 are latitude/longitude pulled from the cell geometry lookup.
    assert features[0, 0] == pytest.approx(34.0)
    assert features[0, 1] == pytest.approx(-118.0)
    # Unknown cells fall back to zeroed geometry and history.
    assert features[1, 0] == pytest.approx(0.0)
    assert features[1, 1] == pytest.approx(0.0)
    # Column 8 is log1p(total events for the cell): a has 2, z has 0.
    assert features[0, 8] == pytest.approx(np.log1p(2.0))
    assert features[1, 8] == pytest.approx(0.0)


class _ConstantModel:
    """A stand-in classifier whose predict_proba ignores features and returns a fixed
    positive-class probability, so risk-quantile tests are fully deterministic."""

    def __init__(self, p: float):
        self.p = float(p)

    def predict_proba(self, X):
        col = np.full(len(X), self.p, dtype=float)
        return np.column_stack([1.0 - col, col])


def _quantile_inputs():
    candidate_cells = _candidate_cells()
    history = pd.DataFrame({"cell_id": ["a", "a", "b"], "hour_of_week": [5, 5, 10]})
    context = tm.build_context(history, candidate_cells)
    weather_defaults = np.array([10.0, 5.0, 60.0, 3.0, 0.0], dtype=np.float32)
    climatology = _climatology(
        [
            {"station_index": s, "month": 1, "hour_of_week": 5, "temp_c": 10.0,
             "dewpoint_c": 5.0, "relative_humidity_pct": 60.0, "wind_speed_mps": 3.0,
             "wet_hour": 0.0}
            for s in (0, 1)
        ]
    )
    weather_cube = tm.build_weather_cube(climatology, weather_defaults)
    return candidate_cells, context, weather_cube, weather_defaults


def test_estimate_risk_quantiles_without_calibrator_uses_raw_scores():
    cc, ctx, cube, wd = _quantile_inputs()
    quantiles = tm.estimate_risk_quantiles(_ConstantModel(0.4), cc, ctx, cube, wd, month=1)
    assert quantiles == pytest.approx([0.4, 0.4, 0.4], abs=1e-6)


def test_estimate_risk_quantiles_identity_calibrator_matches_raw():
    cc, ctx, cube, wd = _quantile_inputs()
    model = _ConstantModel(0.4)
    raw = tm.estimate_risk_quantiles(model, cc, ctx, cube, wd, month=1)
    identity = tm.estimate_risk_quantiles(
        model, cc, ctx, cube, wd, month=1, calibrator=calibration.identity_calibrator()
    )
    assert identity == pytest.approx(raw, abs=1e-6)


def test_estimate_risk_quantiles_applies_calibrator_to_threshold_scale():
    # The baked calibrator must move the low/moderate/high/extreme thresholds onto the
    # same calibrated scale the API serves, or they would be misaligned with scores.
    cc, ctx, cube, wd = _quantile_inputs()
    calibrator = calibration.fit_calibrator(
        np.array([0, 0, 1, 1] * 50), np.linspace(0.05, 0.95, 200), method="isotonic"
    )
    assert calibrator["method"] != "identity"
    expected = float(calibration.apply_calibrator(calibrator, np.array([0.4]))[0])
    assert abs(expected - 0.4) > 1e-6  # the calibrator is genuinely non-trivial

    quantiles = tm.estimate_risk_quantiles(
        _ConstantModel(0.4), cc, ctx, cube, wd, month=1, calibrator=calibrator
    )
    assert quantiles == pytest.approx([expected, expected, expected], abs=1e-6)


def _tiny_trained_model():
    from sklearn.ensemble import HistGradientBoostingClassifier

    rng = np.random.default_rng(0)
    features = rng.random((60, 16))
    labels = np.array([0, 1] * 30)  # both classes present
    return HistGradientBoostingClassifier(max_iter=10).fit(features, labels)


def _bundle_inputs():
    candidate_cells = _candidate_cells()
    events = pd.DataFrame({"cell_id": ["a", "a", "b"], "hour_of_week": [5, 5, 10]})
    weather_defaults = np.array([10.0, 5.0, 60.0, 3.0, 0.0], dtype=np.float32)
    climatology = _climatology(
        [
            {"station_index": s, "month": 1, "hour_of_week": 5, "temp_c": 10.0,
             "dewpoint_c": 5.0, "relative_humidity_pct": 60.0, "wind_speed_mps": 3.0,
             "wet_hour": 0.0}
            for s in (0, 1)
        ]
    )
    return candidate_cells, events, climatology, weather_defaults


def test_build_bundle_assembles_a_complete_calibrated_bundle():
    candidate_cells, events, climatology, weather_defaults = _bundle_inputs()
    model = _tiny_trained_model()
    calibrator = calibration.fit_calibrator(
        np.array([0, 0, 1, 1] * 50), np.linspace(0.05, 0.95, 200), method="isotonic"
    )

    bundle = tm.build_bundle(
        model=model,
        events=events,
        candidate_cells=candidate_cells,
        climatology=climatology,
        weather_defaults=weather_defaults,
        metrics={"val_roc_auc": 0.9},
        train_years=[2020, 2021],
        eval_years=[2022],
        calibrator=calibrator,
    )

    assert bundle["model"] is model
    assert bundle["model_version"] == "0.3.0"
    assert len(bundle["feature_names"]) == 16
    assert bundle["train_years"] == [2020, 2021] and bundle["eval_years"] == [2022]
    assert list(bundle["candidate_cells"]) == ["a", "b"]
    assert bundle["cell_hour_counts"].shape == (2, 24 * 7)
    # The baked calibrator is stored, and the thresholds are a sorted triple in [0, 1].
    assert bundle["calibrator"] == calibrator
    quantiles = bundle["risk_quantiles"]
    assert len(quantiles) == 3
    assert quantiles == sorted(quantiles)
    assert all(0.0 <= value <= 1.0 for value in quantiles)
    # Bundle must round-trip through JSON-free pickling paths; ensure no surprises.
    assert bundle["weather_climatology"].shape[0] == 2  # one slab per station


def test_build_bundle_defaults_to_identity_calibrator():
    candidate_cells, events, climatology, weather_defaults = _bundle_inputs()
    bundle = tm.build_bundle(
        model=_tiny_trained_model(),
        events=events,
        candidate_cells=candidate_cells,
        climatology=climatology,
        weather_defaults=weather_defaults,
        metrics={},
        train_years=[2020],
        eval_years=[2021],
    )
    assert bundle["calibrator"] == calibration.identity_calibrator()

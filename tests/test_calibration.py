from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import calibration


def test_brier_score_known_values():
    assert calibration.brier_score([1, 0], [1.0, 0.0]) == pytest.approx(0.0)
    assert calibration.brier_score([1, 0], [0.5, 0.5]) == pytest.approx(0.25)
    assert calibration.brier_score([], []) == 0.0


def test_reliability_bins_partition_all_samples():
    y_prob = np.array([0.05, 0.15, 0.95, 0.5])
    y_true = np.array([0, 0, 1, 1])
    bins = calibration.reliability_bins(y_true, y_prob, n_bins=10)
    assert len(bins) == 10
    assert sum(b["count"] for b in bins) == 4
    # Top bin includes the 1.0 edge; the 0.95 sample lands there.
    assert bins[-1]["count"] == 1


def test_ece_zero_when_perfectly_calibrated():
    # Predict 0 for negatives and 1 for positives: each bin matches observed.
    y_true = np.array([0, 0, 1, 1])
    y_prob = np.array([0.0, 0.0, 1.0, 1.0])
    assert calibration.expected_calibration_error(y_true, y_prob, n_bins=10) == pytest.approx(0.0)


def test_ece_large_when_overconfident():
    # Predict 0.9 for everything but nothing actually happens.
    y_true = np.zeros(10)
    y_prob = np.full(10, 0.9)
    assert calibration.expected_calibration_error(y_true, y_prob, n_bins=10) == pytest.approx(0.9)


def test_summarize_shape():
    summary = calibration.summarize([0, 1, 0, 1], [0.2, 0.8, 0.3, 0.7], n_bins=5)
    assert summary["count"] == 4
    assert summary["positive_rate"] == pytest.approx(0.5)
    assert {"brier_score", "ece", "reliability_bins", "mean_predicted"} <= set(summary)
    assert len(summary["reliability_bins"]) == 5


# --------------------------------------------------------------------------
# Recalibration
# --------------------------------------------------------------------------


def _overconfident_dataset(n=4000, sharpen=3.0, seed=0):
    """Labels drawn from a calibrated latent prob; raw scores are overconfident."""
    rng = np.random.default_rng(seed)
    latent = rng.normal(0.0, 1.0, size=n)
    true_prob = 1.0 / (1.0 + np.exp(-latent))
    y = (rng.uniform(size=n) < true_prob).astype(float)
    raw = 1.0 / (1.0 + np.exp(-sharpen * latent))  # pushed toward 0/1
    return y, raw


def test_fit_isotonic_is_monotone_and_serializable():
    y, raw = _overconfident_dataset(seed=1)
    cal = calibration.fit_isotonic(y, raw)
    assert cal["method"] == "isotonic"
    # JSON round-trips (plain floats, no numpy).
    assert json.loads(json.dumps(cal)) == cal
    # Applying the map is non-decreasing in the input probability.
    grid = np.linspace(0.0, 1.0, 50)
    out = calibration.apply_calibrator(cal, grid)
    assert np.all(np.diff(out) >= -1e-9)
    assert out.min() >= 0.0 and out.max() <= 1.0


def test_platt_reduces_error_on_overconfident_scores():
    y, raw = _overconfident_dataset(seed=2)
    cal = calibration.fit_platt(y, raw)
    assert cal["method"] == "platt"
    assert json.loads(json.dumps(cal)) == cal
    calibrated = calibration.apply_calibrator(cal, raw)
    assert calibration.brier_score(y, calibrated) < calibration.brier_score(y, raw)
    assert calibration.expected_calibration_error(
        y, calibrated
    ) < calibration.expected_calibration_error(y, raw)


def test_fit_calibrator_auto_picks_an_improvement():
    y, raw = _overconfident_dataset(seed=3)
    cal = calibration.fit_calibrator(y, raw, method="auto")
    assert cal["method"] in {"platt", "isotonic"}  # identity should lose here
    calibrated = calibration.apply_calibrator(cal, raw)
    assert calibration.expected_calibration_error(
        y, calibrated
    ) <= calibration.expected_calibration_error(y, raw)


def test_fit_calibrator_keeps_identity_when_already_calibrated():
    rng = np.random.default_rng(4)
    prob = rng.uniform(size=6000)
    y = (rng.uniform(size=prob.size) < prob).astype(float)  # perfectly calibrated
    cal = calibration.fit_calibrator(y, prob, method="auto")
    # On already-calibrated data, recalibration must not meaningfully worsen ECE.
    before = calibration.expected_calibration_error(y, prob)
    after = calibration.expected_calibration_error(y, calibration.apply_calibrator(cal, prob))
    assert after <= before + 1e-3


def test_apply_calibrator_identity_clips_passthrough():
    out = calibration.apply_calibrator(calibration.identity_calibrator(), [-0.5, 0.25, 1.5])
    assert list(out) == [0.0, 0.25, 1.0]
    # A non-dict calibrator still degrades to a clipped pass-through.
    assert list(calibration.apply_calibrator(None, [2.0, -1.0])) == [1.0, 0.0]


@pytest.mark.parametrize(
    "y_true,y_prob",
    [
        ([], []),
        ([1, 0, 1], [0.2, 0.8]),  # length mismatch
        ([1, 1, 1, 1], [0.3, 0.3, 0.3, 0.3]),  # single class / constant
        ([0, 1, float("nan")], [0.1, float("inf"), 0.9]),  # non-finite
    ],
)
def test_fitters_degrade_to_identity_on_bad_input(y_true, y_prob):
    for fitter in (calibration.fit_platt, calibration.fit_isotonic, calibration.fit_calibrator):
        cal = fitter(y_true, y_prob)
        assert isinstance(cal, dict) and "method" in cal
        # Whatever is returned must apply without raising.
        calibration.apply_calibrator(cal, [0.1, 0.5, 0.9])


def test_recalibration_summary_reports_before_and_after():
    y, raw = _overconfident_dataset(seed=5)
    cal = calibration.fit_platt(y, raw)
    report = calibration.recalibration_summary(y, raw, cal)
    assert report["method"] == "platt"
    assert report["count"] == len(y)
    assert set(report) >= {"ece_before", "ece_after", "brier_before", "brier_after", "reliability_bins"}
    assert report["ece_after"] <= report["ece_before"]

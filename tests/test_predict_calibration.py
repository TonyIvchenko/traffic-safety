"""The baked-in probability calibrator applied at inference (predict.py).

Pure-logic: exercises the `_calibrate_*` helpers directly against a synthetic
bundle calibrator, so these run without the trained model bundle (CI-safe). The
end-to-end score path is covered by the model-gated predictor tests, which see an
identity (or absent) calibrator and so stay byte-identical to the old behaviour.
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import calibration
import predict


def test_absent_calibrator_is_identity_with_clamping(monkeypatch):
    monkeypatch.setattr(predict, "MODEL_BUNDLE", {})  # a bundle with no calibrator
    assert predict._calibrate_scalar(0.37) == pytest.approx(0.37)
    # Out-of-range inputs are clamped to [0, 1] exactly as before.
    assert predict._calibrate_scalar(1.4) == 1.0
    assert predict._calibrate_scalar(-0.2) == 0.0


def test_identity_calibrator_matches_raw(monkeypatch):
    monkeypatch.setattr(
        predict, "MODEL_BUNDLE", {"calibrator": calibration.identity_calibrator()}
    )
    for prob in (0.0, 0.2, 0.55, 1.0):
        assert predict._calibrate_scalar(prob) == pytest.approx(prob)


def test_scalar_applies_the_bundle_calibrator(monkeypatch):
    cal = {"method": "platt", "a": 0.5, "b": -1.0}
    monkeypatch.setattr(predict, "MODEL_BUNDLE", {"calibrator": cal})
    shifted = 0
    for prob in (0.1, 0.4, 0.8, 0.95):
        expected = float(calibration.apply_calibrator(cal, np.asarray([prob]))[0])
        assert predict._calibrate_scalar(prob) == pytest.approx(expected)
        shifted += 1 if abs(predict._calibrate_scalar(prob) - prob) > 1e-6 else 0
    # The calibrator is non-trivial: it moves the scores off their raw values.
    assert shifted == 4


def test_array_applies_calibrator_and_preserves_order(monkeypatch):
    cal = {"method": "platt", "a": 0.5, "b": -1.0}
    monkeypatch.setattr(predict, "MODEL_BUNDLE", {"calibrator": cal})
    raw = np.array([0.05, 0.2, 0.5, 0.7, 0.9], dtype=np.float32)
    out = predict._calibrate_array(raw)
    assert out.dtype == np.float32
    expected = calibration.apply_calibrator(cal, raw.astype(np.float64))
    assert np.allclose(out, expected, atol=1e-6)
    # Calibration is monotonic, so ranks (and thus relative-advisory percentiles)
    # are unchanged — only the absolute scores shift.
    assert list(np.argsort(out)) == list(np.argsort(raw))


def test_array_without_calibrator_is_clamped_float32(monkeypatch):
    monkeypatch.setattr(predict, "MODEL_BUNDLE", {})
    raw = np.array([-0.1, 0.3, 1.2], dtype=np.float64)
    out = predict._calibrate_array(raw)
    assert out.dtype == np.float32
    assert out.tolist() == pytest.approx([0.0, 0.3, 1.0])

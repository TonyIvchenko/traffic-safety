"""Pure calibration / reliability metrics for binary risk probabilities.

NumPy-only so they can be unit-tested without the training pipeline and reused
by scripts/evaluate_model.py.
"""

from __future__ import annotations

import numpy as np


def brier_score(y_true, y_prob) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    if y_true.size == 0:
        return 0.0
    return float(np.mean((y_prob - y_true) ** 2))


def reliability_bins(y_true, y_prob, n_bins: int = 10) -> list[dict]:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: list[dict] = []
    for index in range(n_bins):
        lower, upper = float(edges[index]), float(edges[index + 1])
        if index == n_bins - 1:
            mask = (y_prob >= lower) & (y_prob <= upper)
        else:
            mask = (y_prob >= lower) & (y_prob < upper)
        count = int(mask.sum())
        bins.append(
            {
                "bin_lower": lower,
                "bin_upper": upper,
                "count": count,
                "mean_predicted": float(y_prob[mask].mean()) if count else None,
                "mean_observed": float(y_true[mask].mean()) if count else None,
            }
        )
    return bins


def expected_calibration_error(y_true, y_prob, n_bins: int = 10) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    total = y_true.size
    if total == 0:
        return 0.0
    ece = 0.0
    for bucket in reliability_bins(y_true, y_prob, n_bins):
        if bucket["count"]:
            ece += (bucket["count"] / total) * abs(
                bucket["mean_observed"] - bucket["mean_predicted"]
            )
    return float(ece)


def summarize(y_true, y_prob, n_bins: int = 10) -> dict:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    count = int(y_true.size)
    return {
        "count": count,
        "positive_rate": float(y_true.mean()) if count else 0.0,
        "mean_predicted": float(y_prob.mean()) if count else 0.0,
        "brier_score": brier_score(y_true, y_prob),
        "ece": expected_calibration_error(y_true, y_prob, n_bins),
        "reliability_bins": reliability_bins(y_true, y_prob, n_bins),
    }


# ---------------------------------------------------------------------------
# Probability recalibration
#
# The functions above *measure* calibration; the ones below *correct* it. A
# fitted calibrator is a plain JSON-serializable dict (no numpy, no pickled
# estimator) so it can be stored in the model bundle or a report and applied
# anywhere. Everything degrades to the identity map (clip to [0, 1]) rather
# than raising when the inputs are empty, misaligned, constant, or garbage.
# ---------------------------------------------------------------------------

_CLIP_EPS = 1e-6


def identity_calibrator() -> dict:
    """A calibrator that leaves probabilities unchanged (clipped to [0, 1])."""
    return {"method": "identity"}


def _as_pair(y_true, y_prob):
    """Coerce to aligned 1-D float arrays, dropping non-finite rows.

    Returns empty arrays (never raises) when the inputs cannot be aligned.
    """
    try:
        yt = np.asarray(y_true, dtype=np.float64).ravel()
        yp = np.asarray(y_prob, dtype=np.float64).ravel()
    except (TypeError, ValueError):
        return np.empty(0), np.empty(0)
    if yt.size != yp.size or yt.size == 0:
        return np.empty(0), np.empty(0)
    mask = np.isfinite(yt) & np.isfinite(yp)
    return yt[mask], yp[mask]


def _clip01(values):
    return np.clip(np.asarray(values, dtype=np.float64), 0.0, 1.0)


def _logit(prob):
    prob = np.clip(np.asarray(prob, dtype=np.float64), _CLIP_EPS, 1.0 - _CLIP_EPS)
    return np.log(prob / (1.0 - prob))


def _sigmoid(z):
    z = np.clip(np.asarray(z, dtype=np.float64), -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-z))


def _pav(values, weights):
    """Pool-Adjacent-Violators: nearest non-decreasing fit to ``values``."""
    vals: list[float] = []
    wts: list[float] = []
    counts: list[int] = []
    for value, weight in zip(values.tolist(), weights.tolist()):
        v = float(value)
        w = float(weight)
        c = 1
        while vals and vals[-1] > v:
            pv, pw, pc = vals.pop(), wts.pop(), counts.pop()
            v = (pv * pw + v * w) / (pw + w)
            w = pw + w
            c = pc + c
        vals.append(v)
        wts.append(w)
        counts.append(c)
    out = np.empty(values.size, dtype=np.float64)
    idx = 0
    for v, c in zip(vals, counts):
        out[idx : idx + c] = v
        idx += c
    return out


def fit_isotonic(y_true, y_prob) -> dict:
    """Fit a non-decreasing (isotonic) map from raw probability to outcome rate."""
    yt, yp = _as_pair(y_true, y_prob)
    if yt.size < 2 or np.unique(yp).size < 2 or np.unique(yt).size < 2:
        return identity_calibrator()
    order = np.argsort(yp, kind="mergesort")
    xs = yp[order]
    ys = yt[order]
    fitted = _pav(ys, np.ones_like(ys))
    uniq, inverse = np.unique(xs, return_inverse=True)
    sums = np.zeros(uniq.size, dtype=np.float64)
    cnts = np.zeros(uniq.size, dtype=np.float64)
    np.add.at(sums, inverse, fitted)
    np.add.at(cnts, inverse, 1.0)
    yv = np.maximum.accumulate(sums / cnts)
    return {
        "method": "isotonic",
        "x": [float(v) for v in uniq],
        "y": [float(v) for v in yv],
    }


def apply_isotonic(calibrator: dict, y_prob):
    x = np.asarray(calibrator.get("x", []), dtype=np.float64)
    y = np.asarray(calibrator.get("y", []), dtype=np.float64)
    prob = _clip01(y_prob)
    if x.size < 2 or y.size != x.size:
        return prob
    # np.interp clamps to the end knots outside [x[0], x[-1]].
    return _clip01(np.interp(prob, x, y))


def fit_platt(y_true, y_prob, max_iter: int = 100, tol: float = 1e-7) -> dict:
    """Fit Platt scaling ``sigmoid(a * logit(p) + b)`` by Newton's method.

    The feature is ``logit(p)`` so that ``a=1, b=0`` reproduces the input,
    giving a well-behaved starting point when the raw scores are probabilities.
    """
    yt, yp = _as_pair(y_true, y_prob)
    if yt.size < 4 or np.unique(yt).size < 2:
        return identity_calibrator()
    n_pos = float((yt > 0.5).sum())
    n_neg = float((yt <= 0.5).sum())
    if n_pos == 0.0 or n_neg == 0.0:
        return identity_calibrator()
    # Platt's target smoothing keeps the fit away from 0/1 saturation.
    hi = (n_pos + 1.0) / (n_pos + 2.0)
    lo = 1.0 / (n_neg + 2.0)
    target = np.where(yt > 0.5, hi, lo)
    feature = _logit(yp)

    def nll(a_: float, b_: float) -> float:
        prob = np.clip(_sigmoid(a_ * feature + b_), 1e-12, 1.0 - 1e-12)
        return float(-np.sum(target * np.log(prob) + (1.0 - target) * np.log(1.0 - prob)))

    a, b = 1.0, 0.0
    loss = nll(a, b)
    for _ in range(max_iter):
        prob = _sigmoid(a * feature + b)
        diff = prob - target
        grad_a = float(np.sum(diff * feature))
        grad_b = float(np.sum(diff))
        wgt = prob * (1.0 - prob)
        h_aa = float(np.sum(wgt * feature * feature)) + 1e-12
        h_ab = float(np.sum(wgt * feature))
        h_bb = float(np.sum(wgt)) + 1e-12
        det = h_aa * h_bb - h_ab * h_ab
        if not np.isfinite(det) or abs(det) < 1e-18:
            break
        step_a = (h_bb * grad_a - h_ab * grad_b) / det
        step_b = (h_aa * grad_b - h_ab * grad_a) / det
        # Damped Newton: backtrack until the step actually reduces the loss,
        # so a far-from-optimum start cannot blow the parameters up.
        scale = 1.0
        moved = False
        for _ls in range(24):
            na, nb = a - scale * step_a, b - scale * step_b
            if np.isfinite(na) and np.isfinite(nb):
                new_loss = nll(na, nb)
                if np.isfinite(new_loss) and new_loss <= loss + 1e-12:
                    moved = True
                    break
            scale *= 0.5
        if not moved:
            break
        a, b = na, nb
        if loss - new_loss < tol:
            loss = new_loss
            break
        loss = new_loss
    if not (np.isfinite(a) and np.isfinite(b)):
        return identity_calibrator()
    return {"method": "platt", "a": float(a), "b": float(b)}


def apply_platt(calibrator: dict, y_prob):
    try:
        a = float(calibrator.get("a", 1.0))
        b = float(calibrator.get("b", 0.0))
    except (TypeError, ValueError):
        return _clip01(y_prob)
    return _clip01(_sigmoid(a * _logit(y_prob) + b))


def apply_calibrator(calibrator, y_prob):
    """Apply a fitted calibrator dict; unknown/identity maps just clip to [0, 1]."""
    if not isinstance(calibrator, dict):
        return _clip01(y_prob)
    method = calibrator.get("method", "identity")
    try:
        if method == "isotonic":
            return apply_isotonic(calibrator, y_prob)
        if method == "platt":
            return apply_platt(calibrator, y_prob)
    except (TypeError, ValueError):
        return _clip01(y_prob)
    return _clip01(y_prob)


def fit_calibrator(y_true, y_prob, method: str = "auto", n_bins: int = 10) -> dict:
    """Fit a recalibration map, choosing the lowest-ECE candidate when ``auto``.

    ``method`` is one of ``auto`` (compare identity/platt/isotonic), ``platt``,
    ``isotonic``, or ``identity``. The candidates are scored on the data passed
    in; callers that need an unbiased comparison should fit on one split and
    measure on another (see :func:`recalibration_summary`).
    """
    yt, yp = _as_pair(y_true, y_prob)
    if yt.size == 0:
        return identity_calibrator()
    candidates: dict[str, dict] = {}
    if method in ("auto", "identity"):
        candidates["identity"] = identity_calibrator()
    if method in ("auto", "platt"):
        candidates["platt"] = fit_platt(yt, yp)
    if method in ("auto", "isotonic"):
        candidates["isotonic"] = fit_isotonic(yt, yp)
    if not candidates:
        return identity_calibrator()
    best_key = None
    best_score = None
    for key, calibrator in candidates.items():
        calibrated = apply_calibrator(calibrator, yp)
        score = (
            expected_calibration_error(yt, calibrated, n_bins),
            brier_score(yt, calibrated),
        )
        if best_score is None or score < best_score:
            best_score = score
            best_key = key
    return dict(candidates[best_key])


def recalibration_summary(y_true, raw_prob, calibrator, n_bins: int = 10) -> dict:
    """Before/after calibration metrics for applying ``calibrator`` to raw scores."""
    yt, yp = _as_pair(y_true, raw_prob)
    calibrated = apply_calibrator(calibrator, yp)
    method = calibrator.get("method", "identity") if isinstance(calibrator, dict) else "identity"
    return {
        "method": method,
        "count": int(yt.size),
        "ece_before": expected_calibration_error(yt, yp, n_bins),
        "ece_after": expected_calibration_error(yt, calibrated, n_bins),
        "brier_before": brier_score(yt, yp),
        "brier_after": brier_score(yt, calibrated),
        "reliability_bins": reliability_bins(yt, calibrated, n_bins),
    }

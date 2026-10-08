"""
aim2/metrics.py - calibration metrics for an interval [q10, q90] and a median q50.

    PICP      share of residuals inside [q10, q90]  (nominal 0.80)
    MPIL      mean interval length in seconds
    pinball   mean pinball loss at alpha 0.1 / 0.5 / 0.9
    coverage  empirical coverage below each predicted quantile (reliability)
All reported overall, per density stratum and per horizon band.
"""
from __future__ import annotations

import numpy as np

ALPHAS = (0.1, 0.5, 0.9)


def _vectors(*values):
    arrays = tuple(np.asarray(v, dtype=np.float64) for v in values)
    if any(a.ndim != 1 or a.shape != arrays[0].shape for a in arrays):
        raise ValueError("Targets and quantiles must be matching one-dimensional arrays")
    if any(not np.isfinite(a).all() for a in arrays):
        raise ValueError("Targets and quantiles must be finite (no NaN/inf)")
    return arrays


def _ordered(q10, q50, q90):
    if np.any(q10 > q50) or np.any(q50 > q90):
        raise ValueError("Invalid quantile order: require q10 <= q50 <= q90")


def pinball(y: np.ndarray, q: np.ndarray, alpha: float) -> float:
    d = y - q
    return float(np.mean(np.maximum(alpha * d, (alpha - 1) * d)))


def summarise(y, q10, q50, q90, mask=None) -> dict:
    y, q10, q50, q90 = _vectors(y, q10, q50, q90)
    _ordered(q10, q50, q90)  # fail closed, never report a negative width as a gain
    if mask is not None:
        y, q10, q50, q90 = y[mask], q10[mask], q50[mask], q90[mask]
    if len(y) == 0:
        return {"n": 0}
    inside = (y >= q10) & (y <= q90)
    return {
        "n": int(len(y)),
        "PICP": round(float(inside.mean()), 4),
        "MPIL_s": round(float(np.mean(q90 - q10)), 1),
        "pinball_0.1": round(pinball(y, q10, 0.1), 2),
        "pinball_0.5": round(pinball(y, q50, 0.5), 2),
        "pinball_0.9": round(pinball(y, q90, 0.9), 2),
        "MAE_median_s": round(float(np.mean(np.abs(y - q50))), 1),
        "cov_below_q10": round(float((y <= q10).mean()), 4),
        "cov_below_q50": round(float((y <= q50).mean()), 4),
        "cov_below_q90": round(float((y <= q90).mean()), 4),
    }


def conformal_widths(y_cal, q10_cal, q90_cal, alpha: float = 0.2) -> tuple[float, float]:
    """Signed, one-sided CQR shifts (down for lower, up for upper).

    Finite-sample order statistics; a negative shift legitimately shrinks a
    bound. Coverage guarantees require a frozen model, independent calibration
    and exchangeability; this function alone does not establish those conditions.
    """
    y_cal, q10_cal, q90_cal = _vectors(y_cal, q10_cal, q90_cal)
    if not 0 < alpha < 1 or np.any(q10_cal > q90_cal):
        raise ValueError("Require 0 < alpha < 1 and ordered calibration bounds")
    n = len(y_cal)
    k = int(np.ceil((n + 1) * (1 - alpha / 2)))
    if n == 0 or k > n:
        raise ValueError("Too few calibration rows for a finite interval at this alpha")
    d_lo = float(np.partition(q10_cal - y_cal, k - 1)[k - 1])
    d_hi = float(np.partition(y_cal - q90_cal, k - 1)[k - 1])
    return d_lo, d_hi


def apply_conformal(q10, q50, q90, d_lo, d_hi):
    """Median-anchored signed CQR: keep the median, allow ordered shrinkage.

    lower = min(q10 - d_lo, q50); upper = max(q90 + d_hi, q50).
    This only expands the signed-CQR set to contain the unchanged median;
    it never sorts/swaps bounds or changes q50. Degenerate point intervals
    are allowed and explicitly counted, not confused with empty intervals.
    Report anchoring counts: this is a disclosed output convention, not raw CQR.
    """
    q10, q50, q90 = _vectors(q10, q50, q90)
    _ordered(q10, q50, q90)
    if not np.isfinite([d_lo, d_hi]).all():
        raise ValueError("Conformal shifts must be finite")
    lower, upper = q10 - d_lo, q90 + d_hi
    low, high = np.minimum(lower, q50), np.maximum(upper, q50)
    _vectors(low, q50, high)
    _ordered(low, q50, high)
    info = {"method": "signed one-sided CQR with median anchoring",
            "q10_down": float(d_lo), "q90_up": float(d_hi),
            "pre_anchor_crossed_n": int((lower > upper).sum()),
            "lower_anchored_n": int((lower > q50).sum()),
            "upper_anchored_n": int((upper < q50).sum()),
            "zero_width_n": int((low == high).sum()), "n": len(q50)}
    return low, q50.copy(), high, info


def report(name: str, y, q10, q50, q90, strata: np.ndarray, hband: np.ndarray, hband_names,
           day=None, day_names=None) -> dict:
    out = {"model": name, "overall": summarise(y, q10, q50, q90), "by_density": {}, "by_horizon": {}}
    for lab, key in ((0, "sparse"), (1, "medium"), (2, "dense")):
        out["by_density"][key] = summarise(y, q10, q50, q90, strata == lab)
    for i, nm in enumerate(hband_names):
        out["by_horizon"][nm] = summarise(y, q10, q50, q90, hband == i)
    if day is not None and day_names:
        out["by_day"] = {nm: summarise(y, q10, q50, q90, day == i) for i, nm in enumerate(day_names)}
    return out


def print_report(r: dict) -> None:
    def row(k, s):
        if s.get("n", 0) == 0:
            return f"  {k:10} n=0"
        return (f"  {k:10} n={s['n']:>9,}  PICP={s['PICP']:.3f}  MPIL={s['MPIL_s']:6.0f}s  "
                f"pin(.1/.5/.9)={s['pinball_0.1']:.1f}/{s['pinball_0.5']:.1f}/{s['pinball_0.9']:.1f}  "
                f"MAE={s['MAE_median_s']:.0f}s  cov<q10={s['cov_below_q10']:.3f} cov<q90={s['cov_below_q90']:.3f}")
    print(f"== {r['model']} ==")
    print(row("overall", r["overall"]))
    for k, s in r["by_density"].items():
        print(row(k, s))
    for k, s in r["by_horizon"].items():
        print(row(k, s))
    for k, s in r.get("by_day", {}).items():
        print(row(k, s))

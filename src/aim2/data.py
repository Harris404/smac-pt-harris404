"""
aim2/data.py - shared loading, splitting, strata and grid features for Aim 2.

Split is by prediction-issue service day:
    train 18-25 Aug -> val 26-27 Aug -> cal 28-29 Aug -> test 30 Aug - 1 Sep
Validation selects the model; calibration is opened only after that model is
frozen. These chronological blocks do not establish statistical independence.

Observation-density strata (the Aim 2 hypothesis): stops are ranked by their
mean number of geofence-observed visits per training day and cut into
terciles - sparse / medium / dense. Every metric is reported per stratum.

Grid features come from history.py's separate raw-feed cache, NOT from the
labelled sample table. Both models see only completed bins of published
delays/counts/horizons, never realised residuals from the held-out period.
"""
from __future__ import annotations

import json
import os
import sqlite3
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rtdata import ARRIVALS_DB                  # noqa: E402
from reconstruct import _midnight_epoch, SERVICE_DAY_CUTOVER  # noqa: E402
from aim2.dataset import OUT_DIR               # noqa: E402
from aim2.history import FEATURE_VERSION, load as load_history  # noqa: E402

BIN_S = 300
BINS_PER_DAY = 24 * 3600 // BIN_S
# The frozen split every published Aim 2 number rests on (v1), and a second one over the whole
# archive for the convergence runs of 24 Sep 2026 (v2: three times the training days, four term-time
# weekdays held out). Select with AIM2_SPLIT=v2; results land under their own SPLIT_VERSION folder.
SPLITS = {
    "independent-cal-v1": {"train": ("2026-08-18", "2026-08-25"), "val": ("2026-08-26", "2026-08-27"),
                           "cal": ("2026-08-28", "2026-08-29"), "test": ("2026-08-30", "2026-09-01")},
    "independent-cal-v2": {"train": ("2026-08-18", "2026-09-10"), "val": ("2026-09-11", "2026-09-12"),
                           "cal": ("2026-09-13", "2026-09-14"), "test": ("2026-09-15", "2026-09-18")},
}
SPLIT_VERSION = {"v1": "independent-cal-v1", "v2": "independent-cal-v2"}[os.environ.get("AIM2_SPLIT", "v1")]
SPLIT = SPLITS[SPLIT_VERSION]
H_BANDS = [(30, 300, "0-5m"), (300, 900, "5-15m"), (900, 1800, "15-30m"), (1800, 3600, "30-60m")]
FIELDS = ("node", "route", "obs_ts", "h", "y", "seq", "delay", "sched_dev")


TRIPFEAT_VERSION = "tripfeat-v3"
PATH_K = 4   # v3: confirmed upstream visits of the trip carried per sample, closest first
TRIPFEAT_FIELDS = ("up_dev", "up_minus_delay", "up_age", "up_gap",
                   "rev_n", "rev_drift", "rev_maxstep", "rev_age",
                   "hw_actual", "hw_sched", "hw_ratio",
                   # v2: the operator's realised error on THIS trip upstream (matched horizon,
                   # and of its final pre-arrival prediction), the published gaps to the buses
                   # behind and ahead at this stop, and static stop context
                   "up_op_err", "up_op_err_last", "gap_behind", "gap_ahead",
                   "route_pos", "n_routes_stop", "stop_is_station",
                   # v3: the trip's 2nd..PATH_K-th most recent confirmed upstream visits (the 1st is
                   # up_*): schedule deviation there, seconds since it became known, stops between
                   *(f"path_{f}{k}" for k in range(2, PATH_K + 1) for f in ("dev", "age", "gap")))
# node index of each of the PATH_K visits (NaN = none); read by the STGCN path head only,
# never a LightGBM column
PATH_NODE_FIELDS = tuple(f"path_node{k}" for k in range(1, PATH_K + 1))


def load_tripfeat(data: dict, n_nodes: int, n_routes: int) -> dict | None:
    """Per-sample causal trip features (aim2/tripfeat.py), row-aligned with
    the dataset `data` returned by load_days. None when no cache exists for
    any of its days or when the dataset is not the cached one (synthetic
    runs: row counts differ) - callers record trip_features=False. A partial
    cache fails closed."""
    days = data["days"]
    paths = [OUT_DIR / f"tripfeat_{d}.npz" for d in days]
    present = [p.exists() for p in paths]
    if not any(present):
        return None
    if not all(present):
        raise FileNotFoundError("tripfeat cache incomplete; run python aim2/tripfeat.py --all")
    cached_rows = 0
    for p in paths:
        with np.load(p, allow_pickle=False) as z:
            cached_rows += int(z["n_rows"])
    if cached_rows != len(data["y"]):
        print(f"trip features skipped: dataset has {len(data['y']):,} rows, cache {cached_rows:,}", flush=True)
        return None
    node_ids = [n["stop_id"] for n in json.loads((OUT_DIR / "nodes.json").read_text())]
    route_ids = json.loads((OUT_DIR / "routes.json").read_text())
    parts = {k: [] for k in TRIPFEAT_FIELDS + PATH_NODE_FIELDS}
    for p, d in zip(paths, days):
        with np.load(p, allow_pickle=False) as z:
            if (str(z["feature_version"]) != TRIPFEAT_VERSION or str(z["date"]) != d
                    or not np.array_equal(z["node_ids"], node_ids)
                    or not np.array_equal(z["route_ids"], route_ids)):
                raise ValueError(f"Stale/incompatible tripfeat cache: {p}; rebuild it.")
            n_rows = int(z["n_rows"])
            for k in TRIPFEAT_FIELDS + PATH_NODE_FIELDS:
                if len(z[k]) != n_rows:
                    raise ValueError(f"tripfeat rows mismatch for {d}")
                parts[k].append(z[k])
    return {k: np.concatenate(v) for k, v in parts.items()}


def days_available() -> list[str]:
    return sorted(p.stem.split("_")[1] for p in OUT_DIR.glob("residuals_*.npz"))


def load_days(days: list[str]) -> dict[str, np.ndarray]:
    if not days:
        raise ValueError("Cannot load an empty split")
    parts = {k: [] for k in FIELDS}
    day_of = []
    for d in days:
        with np.load(OUT_DIR / f"residuals_{d}.npz") as z:
            n = len(z["y"])
            for k in FIELDS:
                parts[k].append(z[k])
        day_of.append(np.full(n, days.index(d), np.int16))
    out = {k: np.concatenate(v) for k, v in parts.items()}
    if len(out["y"]) == 0:
        raise ValueError(f"No labelled samples for split days: {days}")
    out["day"] = np.concatenate(day_of)
    out["days"] = days
    # derived
    mids = np.asarray([_midnight_epoch(d) for d in days], np.int64)
    out["sod"] = (out["obs_ts"] - mids[out["day"]]).astype(np.int32)          # seconds after midnight
    out["bin"] = (out["sod"] // BIN_S).astype(np.int32)                       # may exceed BINS_PER_DAY past midnight
    out["dow"] = np.asarray([__import__("datetime").date.fromisoformat(d).weekday() for d in days],
                            np.int8)[out["day"]]
    out["hband"] = np.searchsorted([300, 900, 1800], out["h"], side="right").astype(np.int8)
    return out


def thin_rows(d: dict, keep: np.ndarray) -> dict:
    """A load_days() dataset (or any row-aligned dict) with only the rows where keep is True."""
    n = len(keep)
    return {k: (v[keep] if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == n else v)
            for k, v in d.items()}


def thinned_caches(d: dict, keep: np.ndarray, n_nodes: int, n_routes: int) -> tuple[dict | None, dict | None]:
    """(tripfeat, kinfeat) rows for the samples of d where keep is True, read one day at a time so that
    a split with many days never holds a whole cache in memory, and so that each day's cache still
    matches its day's full row count. None where a cache is missing, as the plain loaders return."""
    from aim2 import kinfeat as K
    tf_parts, kf_parts = [], []
    tf_missing = kf_missing = False
    for i, day in enumerate(d["days"]):
        rows = np.flatnonzero(d["day"] == i)
        sub = {k: (v[rows] if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == len(keep) else v)
               for k, v in d.items()}
        sub["days"] = [day]
        m = keep[rows]
        tf = load_tripfeat(sub, n_nodes, n_routes)
        if tf is None:
            tf_missing = True
        else:
            tf_parts.append({k: v[m] for k, v in tf.items()})
        kf = K.load_kinfeat(sub)
        if kf is None:
            kf_missing = True
        else:
            kf_parts.append({k: v[m] for k, v in kf.items()})
    tf_out = None if tf_missing or not tf_parts else {k: np.concatenate([p[k] for p in tf_parts]) for k in tf_parts[0]}
    kf_out = None if kf_missing or not kf_parts else {k: np.concatenate([p[k] for p in kf_parts]) for k in kf_parts[0]}
    return tf_out, kf_out


def split_days(split: str) -> list[str]:
    lo, hi = SPLIT[split]
    start, end = date.fromisoformat(lo), date.fromisoformat(hi)
    days = [(start + timedelta(days=i)).isoformat() for i in range((end - start).days + 1)]
    missing = sorted(set(days) - set(days_available()))
    if missing:
        raise FileNotFoundError(f"Missing residual datasets for {split}: {missing}; no split fallback")
    return days


def validate_split_days(days: dict[str, list[str]]) -> None:
    """Fail closed on empty, overlapping or out-of-order service-day blocks."""
    if set(days) != set(SPLIT):
        raise ValueError("Require exactly train, val, cal and test splits")
    previous = None
    for split in SPLIT:
        values = days[split]
        if not values or values != sorted(set(values)):
            raise ValueError(f"{split} dates must be nonempty, sorted and unique")
        parsed = [date.fromisoformat(d) for d in values]
        if previous is not None and parsed[0] <= previous:
            raise ValueError("Require disjoint chronological train < val < cal < test dates")
        previous = parsed[-1]


def experiment_days() -> dict[str, list[str]]:
    days = {s: split_days(s) for s in SPLIT}
    validate_split_days(days)
    return days


def evaluation_protocol() -> dict:
    """Usage contract, not a claim that chronological samples are exchangeable."""
    return {"split_version": SPLIT_VERSION, "split_basis": "prediction-issue service day",
            "fit_and_priors_split": "train", "model_selection_split": "val",
            "calibration_split": "cal", "final_scoring_split": "test",
            "model_frozen_before_calibration": True, "refit_after_calibration": False,
            "nominal_interval_coverage": 0.8, "coverage_guarantee_claimed": False,
            "limitations": ["Temporal dependence and distribution shift remain unchecked.",
                            "Outcome availability at split boundaries remains unaudited.",
                            "Historical dates were used in earlier experiments; not a fresh confirmatory holdout."]}


def density_strata(train_days: list[str], n_nodes: int) -> tuple[np.ndarray, dict]:
    """Per node: mean observed visits per training day -> tercile label 0/1/2
    (sparse / medium / dense); nodes never observed in training get -1."""
    nodes = json.loads((OUT_DIR / "nodes.json").read_text())
    idx = {n["stop_id"]: i for i, n in enumerate(nodes)}
    ob = sqlite3.connect(f"file:{ARRIVALS_DB}?mode=ro", uri=True)
    q = ",".join("?" * len(train_days))
    visits = np.zeros(n_nodes)
    for sid, c in ob.execute(f"SELECT stop_id, COUNT(*) FROM observed WHERE service_date IN ({q}) "
                             "AND seq > 1 GROUP BY stop_id", train_days):
        if sid in idx:
            visits[idx[sid]] = c / len(train_days)
    ob.close()
    label = np.full(n_nodes, -1, np.int8)
    seen = visits > 0
    cuts = np.quantile(visits[seen], [1 / 3, 2 / 3])
    label[seen] = np.digitize(visits[seen], cuts)
    info = {"cuts_visits_per_day": [float(c) for c in cuts],
            "n_nodes": {k: int((label == v).sum()) for k, v in (("sparse", 0), ("medium", 1), ("dense", 2))},
            "mean_visits_per_day": {k: float(visits[label == v].mean()) for k, v in (("sparse", 0), ("medium", 1), ("dense", 2))}}
    return label, info


def grid(*args, **kwargs):
    """Reject the old API rather than silently rebuilding leaky features."""
    raise RuntimeError("Label-derived grids were removed for target leakage; use load_history().")

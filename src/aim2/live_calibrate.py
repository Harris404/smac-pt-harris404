"""
aim2/live_calibrate.py - the daily job behind the served intervals.

    python aim2/live_calibrate.py                    # yesterday's service day, window 2
    python aim2/live_calibrate.py --date 2026-09-08 --window 2 [--no-build] [--deploy]

For the newest complete service days it (1) makes sure every offline cache exists -
batch geofence reconstruction for trips the live stream missed, the residual dataset,
history grid, trip features, kinematics/disruption features, and the weather CSV -
building only what is missing, with the builders' own collector-friendly throttling;
(2) scores those days with the deployed frozen boosters (cached per day and run);
(3) refits the density x horizon CQR shifts on the window (mondrian.mondrian_shifts,
MIN_GROUP rows per group, global fallback) and writes live/shifts_<date>.json with a
raw-vs-calibrated coverage report per day, horizon and density; the served model picks
up the newest file within five minutes. The boosters themselves are not retrained here.

--deploy writes live/model.json pointing at the bundle (--results/--tag, default the
current lgbm.RESULTS) when none exists.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import date as _date, datetime, timedelta
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from aim2 import data as D, lgbm as L, kinfeat as K, weather as W, mondrian as C, live as LV, holdout as HO  # noqa: E402
from aim2.dataset import OUT_DIR                                                                       # noqa: E402
from reconstruct import _service_date                                                                  # noqa: E402

SRC = Path(__file__).resolve().parent.parent
PY = sys.executable


def run(*args) -> None:
    print(f"$ {' '.join(str(a) for a in args)}", flush=True)
    subprocess.run([PY, *[str(a) for a in args]], cwd=SRC, check=True)


def ensure_caches(day: str) -> None:
    """Build what is missing for one service day, in dependency order."""
    if not (OUT_DIR / f"residuals_{day}.npz").exists():
        run("reconstruct.py", "--run", "--date", day)          # fills what the stream missed; never overwrites it
        run("aim2/dataset.py", "--date", day)
    for script, name in (("aim2/history.py", "history"), ("aim2/tripfeat.py", "tripfeat"), ("aim2/kinfeat.py", "kinfeat")):
        if not (OUT_DIR / f"{name}_{day}.npz").exists():
            run(script, "--date", day)


def predict_day(model: LV.LiveModel, day: str, threads: int):
    """Raw quantiles of the frozen boosters on the day's cached features (per-day cache)."""
    cache = LV.LIVE_DIR / f"pred_{model.tag}_{day}.npz"
    d = D.load_days([day])
    if cache.exists():
        with np.load(cache, allow_pickle=False) as z:
            if str(z["run_id"]) == model.run_id and int(z["n"]) == len(d["y"]):
                return d, (z["q10"], z["q50"], z["q90"])
    n_nodes, n_routes = len(model.node_ids), len(model.route_ids)
    g = D.load_history([day], n_nodes, n_routes)
    lag = L.lag_features(d, g, n_nodes, n_routes)
    tf = D.load_tripfeat(d, n_nodes, n_routes)
    if tf is None:
        raise RuntimeError(f"tripfeat cache missing for {day}")
    kf = K.load_kinfeat(d) if model.kinfeat else None
    wx = W.load_weather(d) if model.weather else None
    X, names = L.build_matrix(d, lag, model.node_mean, model.node_std, model.density, model.route_mean, tf, kf, wx)
    if names != model.names:
        raise ValueError("Cached features differ from the deployed feature schema")
    model.threads = threads
    q10, q50, q90 = model.predict(X)
    np.savez_compressed(cache, q10=q10, q50=q50, q90=q90, run_id=model.run_id, n=len(d["y"]), day=day)
    return d, (q10, q50, q90)


def fit(model: LV.LiveModel, days: list[str], threads: int) -> dict:
    parts, qs = [], [[], [], []]
    for day in days:
        d, q = predict_day(model, day, threads)
        parts.append(d)
        for i in range(3):
            qs[i].append(q[i])
    d = {k: np.concatenate([p[k] for p in parts]) for k in ("node", "route", "obs_ts", "h", "y", "seq", "delay",
                                                            "sched_dev", "sod", "bin", "dow", "hband")}
    d["day"] = np.concatenate([np.full(len(p["y"]), i, np.int16) for i, p in enumerate(parts)]); d["days"] = days
    q10, q50, q90 = (np.concatenate(v) for v in qs)
    st = model.strata[d["node"]]
    labels = C.combine_groups(st, d["hband"])
    shifts = C.mondrian_shifts(d["y"], q10, q90, labels, C.DH_GROUPS)
    lo, med, hi, info = C.apply_mondrian(q10, q50, q90, labels, shifts, C.DH_GROUPS)
    w = HO.pair_weights(d)
    report = {"raw": HO.report("raw", d["y"], (q10, q50, q90), d, st, w),
              "calibrated": HO.report("density x horizon CQR (in-sample on the window)", d["y"], (lo, med, hi), d, st, w),
              "calibration_output": {k: v for k, v in info.items() if k != "by_group"},
              "by_group": info["by_group"]}
    return {"scheme": "density_horizon", "fitted_on": days, "n_rows": int(len(d["y"])), "n_pairs": int(round(w.sum())),
            "min_group": C.MIN_GROUP, "groups": [name for _, name in C.DH_GROUPS],
            "model": {"results": str(model.results), "tag": model.tag, "run_id": model.run_id,
                      "trained_on": model.days["train"]},
            "shifts": shifts, "report": report, "written_at": datetime.now().isoformat(timespec="seconds"),
            "note": "shifts fitted on the listed days only; the coverage report is in-sample on those days"}


def main(a) -> None:
    t0 = time.time()
    LV.LIVE_DIR.mkdir(parents=True, exist_ok=True)
    if a.deploy and not LV.MODEL_JSON.exists():
        results = Path(a.results) if a.results else L.RESULTS
        rel = results.relative_to(OUT_DIR) if str(results).startswith(str(OUT_DIR)) else results
        LV.MODEL_JSON.write_text(json.dumps({"results": str(rel), "tag": a.tag,
                                             "deployed": datetime.now().date().isoformat()}, indent=1))
        print(f"deployed {rel} ({a.tag}) -> {LV.MODEL_JSON}")
    results, tag = (Path(a.results), a.tag) if a.results else LV.deployed()
    model = LV.LiveModel(results, tag)
    end = _date.fromisoformat(a.date) if a.date else _date.fromisoformat(_service_date(int(time.time()))) - timedelta(days=1)
    days = [(end - timedelta(days=i)).isoformat() for i in range(a.window)][::-1]
    print(f"model {tag} run {model.run_id[:8]} (trained {model.days['train'][0]}..{model.days['train'][-1]}); "
          f"calibration window {days}", flush=True)
    if not a.no_build:
        for day in days:
            ensure_caches(day)
        try:
            run("aim2/weather.py", "--fetch")
        except subprocess.CalledProcessError as exc:
            print(f"weather refresh failed ({exc}); continuing with the existing CSV")
    out = fit(model, days, a.threads)
    path = LV.LIVE_DIR / f"shifts_{days[-1]}.json"
    path.write_text(json.dumps(out, indent=1, allow_nan=False, default=float))
    r = out["report"]
    for key in ("raw", "calibrated"):
        o = r[key]["overall"]
        print(f"{key:10s} PICP={o['PICP']:.3f} width={o['MPIL_s']:.0f}s pin(.1/.5/.9)={o['pinball_0.1']:.1f}/"
              f"{o['pinball_0.5']:.1f}/{o['pinball_0.9']:.1f}")
        print("   by day     " + "  ".join(f"{k}: {v['PICP']:.3f}" for k, v in r[key]["by_day"].items()))
        print("   by horizon " + "  ".join(f"{k}: {v['PICP']:.3f}" for k, v in r[key]["by_horizon"].items()))
        print("   by density " + "  ".join(f"{k}: {v['PICP']:.3f}" for k, v in r[key]["by_density"].items()))
    fallback = [g for g, s in out["shifts"].items() if s.get("fallback_reason")]
    print(f"shifts: {len(out['shifts'])} entries, fallback to global: {fallback or 'none'}")
    print(f"wrote {path}  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--date", default=None, help="last service day of the window (default: yesterday)")
    ap.add_argument("--window", type=int, default=2)
    ap.add_argument("--no-build", action="store_true", help="fail instead of building missing caches")
    ap.add_argument("--deploy", action="store_true", help="write live/model.json if it does not exist")
    ap.add_argument("--results", default=None); ap.add_argument("--tag", default="lgbm")
    ap.add_argument("--threads", type=int, default=4)
    main(ap.parse_args())

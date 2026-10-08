"""
aim2/live_retrain.py - the weekly job behind the served model: retrain the LightGBM
boosters on a rolling window, gate the candidate against the deployed boosters on the
newest complete day, deploy only when it is not worse, then refit the day's shifts.

    python aim2/live_retrain.py [--date YYYY-MM-DD] [--window 14] [--tolerance 0.01] [--dry-run]

The rolling-origin protocol of aim2/backtest.py moved into production:
  window     the newest --window complete service days ending at --date (default: yesterday);
             train = all but the last two, val = the second-last day (early stopping),
             gate = the last day. Missing offline caches are built first (live_calibrate.ensure_caches).
  features   exactly what the served model computes: lgbm.build_matrix with lag, tripfeat,
             kinfeat and weather columns; density strata and target-encoding priors from the
             training days only; uniform row sampling to --train-cap; no decay weights (the
             backtest found tau=10 worthless and tau=4 harmful).
  gate       raw pair-weighted pinball .5 on the gate day, candidate against the deployed
             boosters scored on the same rows; the candidate is deployed when it is not worse
             by more than --tolerance (relative). Otherwise the bundle stays on disk, the pointer
             does not move, and the reason is logged.
  deploy     the bundle is written in the bound-artifact layout LiveModel reads
             (results/live-retrain/<gate day>/: boosters, context npz, lgbm_bundle.json with
             file digests); the density x horizon shifts are refitted for the new boosters on the
             last two days (live/shifts_<gate day>.json, the file the served model reads next),
             and only then live/model.json is replaced atomically; the previous pointer is
             appended to live/model_history.jsonl. The served process follows the pointer
             (LiveService._maybe_reload) without a restart.
Scheduled weekly by launchd (au.edu.uq.reit7820.retrain, Sunday 02:00, before the 04:30
calibration), log data/collector/live-retrain.log. --dry-run trains and gates but writes no
shifts and moves no pointer.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import uuid
from datetime import date as _date, datetime, timedelta
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from aim2 import data as D, lgbm as L, kinfeat as K, weather as W, metrics as M, live as LV, holdout as HO  # noqa: E402
from aim2 import artifacts as A, live_calibrate as LC                                                   # noqa: E402
from aim2.backtest import weighted_priors, KIN_CLIP                                                      # noqa: E402
from aim2.dataset import OUT_DIR                                                                          # noqa: E402
from reconstruct import _service_date                                                                    # noqa: E402

RETRAIN_ROOT = OUT_DIR / "results" / "live-retrain"


def features_for(day: str, n_nodes: int, n_routes: int, priors, density) -> tuple[dict, np.ndarray, list[str]]:
    """The served feature matrix for one day under a given context (mirrors live_calibrate.predict_day)."""
    d = D.load_days([day])
    g = D.load_history([day], n_nodes, n_routes)
    lag = L.lag_features(d, g, n_nodes, n_routes)
    tf = D.load_tripfeat(d, n_nodes, n_routes)
    if tf is None:
        raise RuntimeError(f"tripfeat cache missing for {day}")
    kf = K.load_kinfeat(d)
    if kf is None:
        raise RuntimeError(f"kinfeat cache missing for {day}")
    wx = W.load_weather(d)
    nm, ns, rm = priors
    x, names = L.build_matrix(d, lag, nm, ns, density, rm, tf, kf, wx)
    return d, x, names


def train(train_days: list[str], val_day: str, n_nodes: int, n_routes: int, train_cap: int, threads: int):
    import lightgbm as lgb
    t0 = time.time()
    rows = []
    for day in train_days:
        d = D.load_days([day])
        rows.append((d["node"], d["route"], d["y"], np.ones(len(d["y"]), np.float32)))
    priors = weighted_priors(rows, n_nodes, n_routes)
    strata, sinfo = D.density_strata(train_days, n_nodes)
    density = np.zeros(n_nodes, np.float32); density[strata >= 0] = strata[strata >= 0] + 1
    n_total = sum(len(r[2]) for r in rows); del rows
    rng = np.random.default_rng(0); keep = min(1.0, train_cap / max(n_total, 1))
    X, Y = [], []
    names = None
    for day in train_days:
        d, x, names = features_for(day, n_nodes, n_routes, priors, density)
        idx = np.flatnonzero(rng.random(len(x)) < keep)
        X.append(x[idx]); Y.append(d["y"][idx])
    X, Y = np.concatenate(X), np.concatenate(Y)
    dv, Xv, names_v = features_for(val_day, n_nodes, n_routes, priors, density)
    if names_v != names:
        raise RuntimeError("validation features differ from training features")
    vi = rng.choice(len(Xv), min(1_000_000, len(Xv)), replace=False)
    cat = [names.index("route"), names.index("hband"), names.index("dow")]
    print(f"train {train_days[0]}..{train_days[-1]} ({len(train_days)} days, {len(X):,} rows sampled of {n_total:,}), "
          f"val {val_day}, features {len(names)}  ({time.time()-t0:.0f}s)", flush=True)
    models, best = {}, {}
    for a in M.ALPHAS:
        t1 = time.time()
        params = dict(objective="quantile", alpha=a, learning_rate=0.05, num_leaves=127, min_data_in_leaf=200,
                      feature_fraction=0.9, bagging_fraction=0.8, bagging_freq=1, num_threads=threads, verbose=-1)
        dtr = lgb.Dataset(X, Y, feature_name=names, categorical_feature=cat, free_raw_data=False)
        dva = lgb.Dataset(Xv[vi], dv["y"][vi], reference=dtr, categorical_feature=cat)
        m = lgb.train(params, dtr, num_boost_round=3000, valid_sets=[dva], callbacks=[lgb.early_stopping(50, verbose=False)])
        models[a] = m; best[str(a)] = int(m.best_iteration)
        print(f"  alpha {a}: {m.best_iteration} rounds ({time.time()-t1:.0f}s)", flush=True)
    context = {"strata": strata, "node_mean": priors[0], "node_std": priors[1], "route_mean": priors[2], "density": density}
    fit_digest = {"train": A.dataset_digest({"days": train_days, "y": Y}), "val": A.dataset_digest(dv)}
    del X, Y, Xv
    return models, best, names, context, sinfo, fit_digest


def predict_with(models, best, x: np.ndarray, threads: int):
    p = [models[a].predict(x, num_iteration=best[str(a)], num_threads=threads).astype(np.float32) for a in M.ALPHAS]
    q10 = p[0]; q50 = np.maximum(p[1], q10)
    return q10, q50, np.maximum(p[2], q50)


def score(d: dict, q, strata) -> dict:
    st = strata[d["node"]]
    w = HO.pair_weights(d)
    return HO.report("gate", d["y"], q, d, st, w)["overall"]


def write_bundle(root: Path, models, best, names, context, days: dict, node_ids, route_ids, sinfo, fit_digest, gate: dict) -> dict:
    root.mkdir(parents=True, exist_ok=True)
    for a in M.ALPHAS:
        models[a].save_model(str(root / f"lgbm_q{int(a*100)}.txt"))
    np.savez_compressed(root / "lgbm_context.npz", node_ids=np.asarray(node_ids), route_ids=np.asarray(route_ids), **context)
    bundle = {"artifact_version": A.VERSION, "run_id": str(uuid.uuid4()), "tag": "lgbm", "kind": "lgbm", "days": days,
              "feature_version": D.FEATURE_VERSION, "tripfeat_version": D.TRIPFEAT_VERSION,
              "protocol": {**D.evaluation_protocol(), "split_version": "rolling-retrain-v1",
                           "note": "weekly rolling retrain: train < val < gate day; test = the days the model then serves"},
              "metadata": {"features": names, "trip_features": True, "kinfeat": True, "weather": True, "best_iterations": best,
                           "implementation_sha256": A.file_digest(Path(__file__)), "density_strata": sinfo, "gate": gate},
              "context": A._entry(root, "lgbm_context.npz"),
              "models": [A._entry(root, f"lgbm_q{int(a*100)}.txt") for a in M.ALPHAS],
              "fit_data": fit_digest, "predictions": {}}
    (root / "lgbm_bundle.json").write_text(json.dumps(bundle, indent=2, allow_nan=False, default=float))
    return bundle


def main(a) -> None:
    t0 = time.time()
    LV.LIVE_DIR.mkdir(parents=True, exist_ok=True)
    end = _date.fromisoformat(a.date) if a.date else _date.fromisoformat(_service_date(int(time.time()))) - timedelta(days=1)
    wanted = [(end - timedelta(days=i)).isoformat() for i in range(a.window)][::-1]
    if not a.no_build:
        for day in wanted:
            try:
                LC.ensure_caches(day)
            except subprocess.CalledProcessError as exc:
                print(f"cache build failed for {day} ({exc}); the day is skipped")
        try:
            LC.run("aim2/weather.py", "--fetch")
        except subprocess.CalledProcessError as exc:
            print(f"weather refresh failed ({exc}); continuing with the existing CSV")
    have = set(D.days_available())
    days = [d for d in wanted if d in have and (OUT_DIR / f"kinfeat_{d}.npz").exists() and (OUT_DIR / f"tripfeat_{d}.npz").exists()]
    if len(days) < 5:
        raise SystemExit(f"only {len(days)} complete days in the window {wanted[0]}..{wanted[-1]}; need at least 5")
    train_days, val_day, gate_day = days[:-2], days[-2], days[-1]
    nodes = json.loads((OUT_DIR / "nodes.json").read_text()); routes = json.loads((OUT_DIR / "routes.json").read_text())
    node_ids = [n["stop_id"] for n in nodes]; n_nodes, n_routes = len(nodes), len(routes)

    results, tag = LV.deployed()
    current = LV.LiveModel(results, tag); current.threads = a.threads
    print(f"deployed {results.name} run {current.run_id[:8]} trained {current.days['train'][0]}..{current.days['train'][-1]}; "
          f"window {days[0]}..{days[-1]}: train {len(train_days)} days, val {val_day}, gate {gate_day}", flush=True)

    models, best, names, context, sinfo, fit_digest = train(train_days, val_day, n_nodes, n_routes, a.train_cap, a.threads)
    if names != current.names:
        raise RuntimeError("candidate feature schema differs from the deployed model's; the served feature builder must match")

    # the gate: both models on the gate day, pair-weighted, raw quantiles
    priors = (context["node_mean"], context["node_std"], context["route_mean"])
    d, x, _ = features_for(gate_day, n_nodes, n_routes, priors, context["density"])
    cand = score(d, predict_with(models, best, x, a.threads), context["strata"])
    d2, q_dep = LC.predict_day(current, gate_day, a.threads)
    dep = score(d2, q_dep, current.strata)
    rel = cand["pinball_0.5"] / dep["pinball_0.5"] - 1
    accept = rel <= a.tolerance
    gate = {"day": gate_day, "candidate": cand, "deployed": dep, "relative_pinball_0.5": round(rel, 4),
            "tolerance": a.tolerance, "accepted": accept}
    print(f"gate {gate_day}: candidate pin.5 {cand['pinball_0.5']:.2f} PICP {cand['PICP']:.3f} | deployed pin.5 {dep['pinball_0.5']:.2f} "
          f"PICP {dep['PICP']:.3f} | {rel:+.2%} -> {'ACCEPT' if accept else 'REJECT'}", flush=True)

    root = RETRAIN_ROOT / gate_day
    next_day = (_date.fromisoformat(gate_day) + timedelta(days=1)).isoformat()
    bundle = write_bundle(root, models, best, names, context,
                          {"train": train_days, "val": [val_day], "cal": [gate_day], "test": [next_day]},
                          node_ids, routes, sinfo, fit_digest, gate)
    report = {"window": days, "train_days": train_days, "val_day": val_day, "gate_day": gate_day, "best_iterations": best,
              "gate": gate, "bundle": str(root.relative_to(OUT_DIR)), "run_id": bundle["run_id"], "dry_run": a.dry_run,
              "deployed_before": {"results": str(results), "run_id": current.run_id}, "seconds": round(time.time() - t0),
              "written_at": datetime.now().isoformat(timespec="seconds")}
    (root / "retrain.json").write_text(json.dumps(report, indent=1, default=float))
    if not accept or a.dry_run:
        print(f"{'dry run: ' if a.dry_run else ''}bundle kept at {root}, pointer unchanged  ({time.time()-t0:.0f}s)")
        return

    # shifts for the new boosters first, then the pointer: the served process reads the newest shift file
    new_model = LV.LiveModel(root, "lgbm")
    shifts = LC.fit(new_model, days[-2:], a.threads)
    (LV.LIVE_DIR / f"shifts_{gate_day}.json").write_text(json.dumps(shifts, indent=1, allow_nan=False, default=float))
    rel_root = root.relative_to(OUT_DIR)
    previous = json.loads(LV.MODEL_JSON.read_text()) if LV.MODEL_JSON.exists() else None
    with (LV.LIVE_DIR / "model_history.jsonl").open("a") as fh:
        fh.write(json.dumps({"replaced_at": datetime.now().isoformat(timespec="seconds"), "previous": previous,
                             "new": str(rel_root), "gate": gate}, default=float) + "\n")
    tmp = LV.MODEL_JSON.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({"results": str(rel_root), "tag": "lgbm", "deployed": datetime.now().date().isoformat(),
                               "run_id": bundle["run_id"],
                               "note": f"weekly rolling retrain on {train_days[0]}..{train_days[-1]}, gated on {gate_day} "
                                       f"({rel:+.2%} pinball .5 vs the previous boosters); shifts refitted daily by aim2/live_calibrate.py"}, indent=1))
    os.replace(tmp, LV.MODEL_JSON)
    print(f"deployed {rel_root} (run {bundle['run_id'][:8]}); shifts_{gate_day}.json refitted  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--date", default=None, help="gate day = last day of the window (default: yesterday)")
    ap.add_argument("--window", type=int, default=14)
    ap.add_argument("--train-cap", type=int, default=4_000_000)
    ap.add_argument("--tolerance", type=float, default=0.01, help="accept when candidate pinball .5 <= deployed x (1 + tolerance)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--no-build", action="store_true", help="do not build missing caches")
    ap.add_argument("--dry-run", action="store_true", help="train and gate, write the bundle, but move no pointer and write no shifts")
    main(ap.parse_args())

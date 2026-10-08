"""
aim2/backtest.py - rolling-origin backtest for the LightGBM control with time-decay
sample weights and optional batch-one features (kinfeat), without touching the
frozen four-way protocol or any shared module.

    python aim2/backtest.py --folds 2026-08-27 2026-08-30 2026-09-02 [--tau 10] [--kinfeat] [--train-cap 4000000]

Fold "t": train on every labelled day <= t (sample weight 0.5 ** ((t - day) / tau)
days; tau 0 = unweighted), early-stop on t+1, score t+2..t+4. Priors (stop/route
residual means) are refitted per fold on the weighted training labels; density
strata on the training days. Every fold is scored on days after its own training
end, so nothing is ever selected on a day it was scored on.

Reports revision- and pair-weighted pinball .1/.5/.9, raw PICP and width, overall
and by horizon, daytype, vehicle-seen and chain-known (the regimes kinfeat targets),
plus the official point prediction and the train-fitted lookup baseline, into
data/aim2/results/backtest-v1/<tag>.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from aim2 import data as D, lgbm as L, metrics as M, kinfeat as K, holdout as Hd   # noqa: E402
from aim2 import demand as Q, calendar_feat as CF, capacity as CP, roadevents as RE, scatsfeat as SC                    # noqa: E402
from aim2.dataset import OUT_DIR                                                  # noqa: E402

OUT = OUT_DIR / "results" / "backtest-v1"
KIN_CLIP = {"kin_eta_gap_s": 3600.0}


def all_days():
    return D.days_available()


def weights_for(days, t_end, tau):
    age = np.array([(np.datetime64(t_end) - np.datetime64(d)).astype(int) for d in days], float)
    return np.ones(len(days)) if tau <= 0 else 0.5 ** (age / tau)


def weighted_priors(day_rows, n_nodes, n_routes, k=50.0):
    """Weighted version of lgbm.target_encoding on (node, route, y, w) per training day."""
    node = np.concatenate([r[0] for r in day_rows]); route = np.concatenate([r[1] for r in day_rows])
    y = np.concatenate([r[2] for r in day_rows]).astype(np.float64); w = np.concatenate([r[3] for r in day_rows])
    g = float(np.sum(w * y) / np.sum(w))
    def enc(idx, n):
        c = np.bincount(idx, weights=w, minlength=n)
        s = np.bincount(idx, weights=w * y, minlength=n); s2 = np.bincount(idx, weights=w * y * y, minlength=n)
        mean = (s + k * g) / (c + k)
        var = np.where(c > 0, s2 / np.maximum(c, 1e-9) - (s / np.maximum(c, 1e-9)) ** 2, 0.0)
        return mean.astype(np.float32), np.sqrt(np.maximum(var, 0)).astype(np.float32)
    nm, ns = enc(node, n_nodes); rm, _ = enc(route, n_routes)
    return nm, ns, rm


def day_matrix(day, n_nodes, n_routes, priors, density, use_kin, use_demand=False, use_calendar=False,
               use_capacity=False, use_roadevents=False, use_scats=False):
    d = D.load_days([day])
    g = D.load_history([day], n_nodes, n_routes)
    lag = L.lag_features(d, g, n_nodes, n_routes)
    tf = D.load_tripfeat(d, n_nodes, n_routes)
    if tf is None:
        raise RuntimeError(f"tripfeat missing for {day}")
    nm, ns, rm = priors
    x, names = L.build_matrix(d, lag, nm, ns, density, rm, tf)
    if use_kin:
        kf = K.load_kinfeat(d)
        if kf is None:
            raise RuntimeError(f"kinfeat missing for {day}")
        cols = []
        for k in K.FIELDS:
            v = kf[k].astype(np.float32)
            if k in KIN_CLIP:
                v = np.clip(v, -KIN_CLIP[k], KIN_CLIP[k])
            cols.append(v)
        x = np.column_stack([x, np.column_stack(cols)]); names = names + list(K.FIELDS)
    if use_demand:
        dm = Q.load_demand(d)
        if dm is None:
            raise RuntimeError("demand table missing: python aim2/demand.py --build")
        x = np.column_stack([x] + [dm[k].astype(np.float32) for k in Q.DEMAND_FIELDS]); names = names + list(Q.DEMAND_FIELDS)
    if use_calendar:
        cf = CF.load_calendar(d)
        x = np.column_stack([x] + [cf[k] for k in CF.CALENDAR_FIELDS]); names = names + list(CF.CALENDAR_FIELDS)
    if use_capacity:
        cp = CP.load_capacity(d)
        if cp is None:
            raise RuntimeError("capacity table missing: python aim2/capacity.py --build")
        x = np.column_stack([x] + [cp[k] for k in CP.CAPACITY_FIELDS]); names = names + list(CP.CAPACITY_FIELDS)
    if use_roadevents:
        rv = RE.load_roadevents(d)
        if rv is None:
            raise RuntimeError("road event table missing: python aim2/roadevents.py --build")
        x = np.column_stack([x] + [rv[k] for k in RE.FIELDS]); names = names + list(RE.FIELDS)
    if use_scats:
        sc = SC.load_scats(d)
        if sc is None:
            raise RuntimeError("SCATS table missing: python aim2/scatsfeat.py --build")
        x = np.column_stack([x] + [sc[k] for k in SC.FIELDS]); names = names + list(SC.FIELDS)
    return d, x, names


def fit_fold(t_end, args, n_nodes, n_routes, days_all):
    import lightgbm as lgb
    t0 = time.time()
    train_days = [d for d in days_all if d <= t_end]
    later = [d for d in days_all if d > t_end]
    val_day, test_days = later[0], later[1:1 + args.horizon]
    if not test_days:
        raise ValueError(f"no test days after {t_end}")
    w_day = dict(zip(train_days, weights_for(train_days, t_end, args.tau)))
    # pass 1: weighted priors + density from training labels only
    rows = []
    for day in train_days:
        d = D.load_days([day]); rows.append((d["node"], d["route"], d["y"], np.full(len(d["y"]), w_day[day], np.float32)))
    priors = weighted_priors(rows, n_nodes, n_routes)
    strata, sinfo = D.density_strata(train_days, n_nodes)
    density = np.zeros(n_nodes, np.float32); density[strata >= 0] = strata[strata >= 0] + 1
    n_total = sum(len(r[2]) for r in rows); del rows
    # pass 2: per-day features, uniform row sampling to the cap, explicit decay weights
    rng = np.random.default_rng(0); keep = args.train_cap / max(n_total, 1)
    X, Y, W = [], [], []
    for day in train_days:
        d, x, names = day_matrix(day, n_nodes, n_routes, priors, density, args.kinfeat, args.demand, args.calendar, args.capacity, args.roadevents, args.scats)
        idx = np.flatnonzero(rng.random(len(x)) < keep)
        X.append(x[idx]); Y.append(d["y"][idx]); W.append(np.full(len(idx), w_day[day], np.float32))
    X, Y, W = np.concatenate(X), np.concatenate(Y), np.concatenate(W)
    dv, Xv, _ = day_matrix(val_day, n_nodes, n_routes, priors, density, args.kinfeat, args.demand, args.calendar, args.capacity, args.roadevents, args.scats)
    vi = rng.choice(len(Xv), min(1_000_000, len(Xv)), replace=False)
    cat = [names.index("route"), names.index("hband"), names.index("dow")]
    print(f"[{t_end}] train {len(train_days)} days ({len(X):,} rows sampled of {n_total:,}), val {val_day}, test {test_days}, "
          f"features {len(names)}, tau {args.tau}  ({time.time()-t0:.0f}s)", flush=True)
    models, rounds = {}, {}
    for a in M.ALPHAS:
        params = dict(objective="quantile", alpha=a, learning_rate=0.05, num_leaves=127, min_data_in_leaf=200,
                      feature_fraction=0.9, bagging_fraction=0.8, bagging_freq=1, num_threads=args.threads, verbose=-1)
        dtr = lgb.Dataset(X, Y, weight=W, feature_name=names, categorical_feature=cat, free_raw_data=False)
        dva = lgb.Dataset(Xv[vi], dv["y"][vi], reference=dtr, categorical_feature=cat)
        m = lgb.train(params, dtr, num_boost_round=1500, valid_sets=[dva], callbacks=[lgb.early_stopping(50, verbose=False)])
        models[a] = m; rounds[str(a)] = int(m.best_iteration)
        imp = sorted(zip(names, m.feature_importance("gain")), key=lambda kv: -kv[1])[:8]
        print(f"  alpha {a}: {m.best_iteration} rounds  top gain: " + ", ".join(f"{n}={int(v/1e3)}k" for n, v in imp), flush=True)
    del X, Y, W, Xv
    # score the test days
    parts, preds = [], [[], [], []]
    for day in test_days:
        d, x, _ = day_matrix(day, n_nodes, n_routes, priors, density, args.kinfeat, args.demand, args.calendar, args.capacity, args.roadevents, args.scats)
        p = [models[a].predict(x, num_iteration=rounds[str(a)], num_threads=args.threads).astype(np.float32) for a in M.ALPHAS]
        q10 = p[0]; q50 = np.maximum(p[1], q10); q90 = np.maximum(p[2], q50)
        for i, q in enumerate((q10, q50, q90)): preds[i].append(q)
        kf = K.load_kinfeat(d)
        d["veh_seen"] = kf["veh_seen"] if kf is not None else np.full(len(d["y"]), np.nan)
        d["chain_known"] = kf["chain_known"] if kf is not None else np.full(len(d["y"]), np.nan)
        parts.append(d)
    te = {k: np.concatenate([p[k] for p in parts]) for k in ("node", "route", "obs_ts", "h", "y", "seq", "sched_dev", "dow", "hband", "veh_seen", "chain_known")}
    te["day"] = np.concatenate([np.full(len(p["y"]), i, np.int16) for i, p in enumerate(parts)]); te["days"] = test_days
    q = tuple(np.concatenate(v) for v in preds); y = te["y"].astype(np.float64); st = strata[te["node"]]; w_pair = Hd.pair_weights(te)
    def rep(name, qq, w=None):
        r = Hd.report(name, y, qq, te, st, w)
        for key, arr in (("by_vehicle_seen", te["veh_seen"]), ("by_chain_known", te["chain_known"])):
            r[key] = {"no": Hd.summarise(y, *qq, arr == 0, w), "yes": Hd.summarise(y, *qq, arr == 1, w)}
        return r
    zero = np.zeros(len(y), np.float32)
    tr_for_lookup = {"route": np.concatenate([D.load_days([d_])["route"] for d_ in train_days])}
    out = {"fold": t_end, "train_days": train_days, "val_day": val_day, "test_days": test_days, "tau": args.tau,
           "kinfeat": args.kinfeat, "demand": args.demand, "calendar": args.calendar, "capacity": args.capacity, "roadevents": args.roadevents, "scats": args.scats, "first_day": args.first_day, "features": names, "rounds": rounds, "n_test_rows": int(len(y)),
           "n_test_pairs": int(round(w_pair.sum())), "density": sinfo,
           "model": {"revision_weighted": rep("lgbm", q), "pair_weighted": rep("lgbm (pair-weighted)", q, w_pair)},
           "official": {"revision_weighted": rep("official", (zero, zero, zero)), "pair_weighted": rep("official (pair)", (zero, zero, zero), w_pair)}}
    Hd.print_report(out["model"]["revision_weighted"], keys=("by_horizon", "by_daytype", "by_day"))
    for key in ("by_vehicle_seen", "by_chain_known"):
        print(f"  {key}: " + "  ".join(f"{k} n={v['n']:,}" + (f" pin.5={v['pinball_0.5']:.1f} PICP={v['PICP']:.3f}" if v.get("n") else "")
                                       for k, v in out["model"]["revision_weighted"][key].items()))
    np.savez_compressed(OUT / f"{args.tag}_{t_end}_pred.npz", q10=q[0], q50=q[1], q90=q[2], days=test_days)
    print(f"[{t_end}] done ({time.time()-t0:.0f}s)", flush=True)
    return out


def main(args):
    OUT.mkdir(parents=True, exist_ok=True)
    node_ids = [n["stop_id"] for n in json.loads((OUT_DIR / "nodes.json").read_text())]
    route_ids = json.loads((OUT_DIR / "routes.json").read_text())
    days_all = [d for d in all_days() if d >= args.first_day]
    results = [fit_fold(t, args, len(node_ids), len(route_ids), days_all) for t in args.folds]
    path = OUT / f"{args.tag}.json"
    path.write_text(json.dumps({"tag": args.tag, "config": vars(args), "days_available": days_all, "folds": results},
                               indent=1, allow_nan=False, default=float))
    print(f"wrote {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--folds", nargs="+", default=["2026-08-27", "2026-08-30", "2026-09-02"], help="last training day of each fold")
    ap.add_argument("--horizon", type=int, default=3, help="test days after the validation day")
    ap.add_argument("--tau", type=float, default=0.0, help="half-life in days of the training weights; 0 = unweighted")
    ap.add_argument("--kinfeat", action="store_true", help="add the kinfeat columns")
    ap.add_argument("--demand", action="store_true", help="add the OD demand columns (aim2/demand.py)")
    ap.add_argument("--calendar", action="store_true", help="add the calendar flags (constant inside Aug-Sep 2026)")
    ap.add_argument("--capacity", action="store_true", help="add the Service Capacity Tracker crowding level (aim2/capacity.py)")
    ap.add_argument("--scats", action="store_true", help="add the SCATS intersection traffic columns (aim2/scatsfeat.py)")
    ap.add_argument("--first-day", default="2026-08-18", help="ignore cached days before this date, e.g. 2026-09-06")
    ap.add_argument("--roadevents", action="store_true",
                    help="add the QLDTraffic road event exposure columns (aim2/roadevents.py)")
    ap.add_argument("--train-cap", type=int, default=4_000_000)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--tag", required=True)
    main(ap.parse_args())

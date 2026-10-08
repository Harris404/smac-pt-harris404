"""
aim2/lgbm.py - the non-spatial control (LightGBM, quantile objective) and the
lookup baseline the live tool uses today.

    python aim2/lgbm.py [--train-cap 6000000]

Features, per sample (no neighbour information - that is what the graph
model adds):
    horizon h, horizon band, seconds of day, weekday, stop sequence,
    operator delay field, predicted deviation from timetable,
    node density (observed visits/day in training), node and route target
    encodings from training days only,
    lag aggregates at the same node over the previous 1 / 3 / 6 five-minute
    bins (count, mean published delay) and at the same route over the previous 3 bins,
    route id (categorical).
Three models, alpha 0.1 / 0.5 / 0.9, early-stopped on the validation days,
then frozen before a separate chronological calibration block is opened,
reported on the test days overall, per density stratum and per horizon band.

Baseline "lookup": quantiles per (route, day type, time band, horizon band)
from the training days with route/global fallback - the v1 method served now.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from aim2 import data as D                     # noqa: E402
from aim2 import metrics as M                  # noqa: E402
from aim2 import kinfeat as K, weather as W    # noqa: E402
from aim2 import artifacts as A                # noqa: E402
from aim2.dataset import OUT_DIR               # noqa: E402

RESULTS = OUT_DIR / "results" / "causal-v8" / D.SPLIT_VERSION / A.VERSION


def time_band(sod: np.ndarray) -> np.ndarray:
    hour = (sod // 3600) % 24
    band = np.full(len(sod), 4, np.int8)          # night
    band[(hour >= 6) & (hour < 9)] = 0            # am_peak
    band[(hour >= 9) & (hour < 15)] = 1           # day
    band[(hour >= 15) & (hour < 19)] = 2          # pm_peak
    band[(hour >= 19) & (hour < 24)] = 3          # evening
    return band


def lookup_baseline(tr: dict, te: dict, n_routes: int) -> tuple[np.ndarray, ...]:
    """Stratified empirical quantiles, the way rtdata.residual_quantiles works."""
    def key(d):
        wk = (d["dow"] >= 5).astype(np.int64)
        return ((d["route"].astype(np.int64) * 2 + wk) * 5 + time_band(d["sod"])) * 4 + d["hband"]
    k_tr, k_te = key(tr), key(te)
    order = np.argsort(k_tr, kind="stable")
    ks, ys = k_tr[order], tr["y"][order]
    uniq, start = np.unique(ks, return_index=True)
    end = np.append(start[1:], len(ks))
    q = {}
    for u, s, e in zip(uniq, start, end):
        if e - s >= 30:
            q[int(u)] = np.percentile(ys[s:e], [10, 50, 90])
    # route-level fallback
    rk_tr = tr["route"].astype(np.int64) * 4 + tr["hband"]
    order = np.argsort(rk_tr, kind="stable"); ks, ys = rk_tr[order], tr["y"][order]
    uniq, start = np.unique(ks, return_index=True); end = np.append(start[1:], len(ks))
    qr = {int(u): np.percentile(ys[s:e], [10, 50, 90]) for u, s, e in zip(uniq, start, end) if e - s >= 30}
    qg = np.percentile(tr["y"], [10, 50, 90])
    out = np.empty((len(k_te), 3), np.float32)
    rk_te = te["route"].astype(np.int64) * 4 + te["hband"]
    for i in range(len(k_te)):
        v = q.get(int(k_te[i]))
        if v is None:
            v = qr.get(int(rk_te[i]), qg)
        out[i] = v
    return out[:, 0], out[:, 1], out[:, 2]


def lag_features(d: dict, g: dict, n_nodes: int, n_routes: int) -> dict[str, np.ndarray]:
    """Completed raw-feed bins only; never read d['y'] or the current bin."""
    T = g["T"]
    cnt, valid = g["count"], g["delay_count"]
    delay_sum = g["delay_mean"] * valid
    ccnt = np.concatenate([np.zeros_like(cnt[:, :1]), np.cumsum(cnt, axis=1)], axis=1)
    cvalid = np.concatenate([np.zeros_like(valid[:, :1]), np.cumsum(valid, axis=1)], axis=1)
    cds = np.concatenate([np.zeros_like(delay_sum[:, :1]), np.cumsum(delay_sum, axis=1)], axis=1)
    day, b, node = d["day"].astype(np.int64), np.clip(d["bin"], 0, T - 1).astype(np.int64), d["node"].astype(np.int64)
    feats = {}
    for k in (1, 3, 6):
        hi = b                                    # cumulative index of bins < b
        lo = np.maximum(b - k, 0)
        n = ccnt[day, hi, node] - ccnt[day, lo, node]
        nv = cvalid[day, hi, node] - cvalid[day, lo, node]
        s = cds[day, hi, node] - cds[day, lo, node]
        feats[f"lag{k}_n"] = n.astype(np.float32)
        feats[f"lag{k}_delay_n"] = nv.astype(np.float32)
        feats[f"lag{k}_delay"] = np.where(nv > 0, s / np.maximum(nv, 1), np.nan).astype(np.float32)
    # Same raw history, not the outcome-selected target rows.
    rc, rv = g["route_count"], g["route_delay_count"]
    rd = g["route_delay_mean"] * rv
    rcc = np.concatenate([np.zeros_like(rc[:, :1]), np.cumsum(rc, axis=1)], axis=1)
    rcv = np.concatenate([np.zeros_like(rv[:, :1]), np.cumsum(rv, axis=1)], axis=1)
    rcd = np.concatenate([np.zeros_like(rd[:, :1]), np.cumsum(rd, axis=1)], axis=1)
    r = d["route"].astype(np.int64); lo = np.maximum(b - 3, 0)
    n = rcc[day, b, r] - rcc[day, lo, r]
    nv = rcv[day, b, r] - rcv[day, lo, r]
    s = rcd[day, b, r] - rcd[day, lo, r]
    feats["rlag3_n"] = n.astype(np.float32)
    feats["rlag3_delay_n"] = nv.astype(np.float32)
    feats["rlag3_delay"] = np.where(nv > 0, s / np.maximum(nv, 1), np.nan).astype(np.float32)
    # Causally confirmed schedule deviation available in completed bins.
    oc, od = g["obs_count"], g["obs_delay_mean"] * g["obs_count"]
    coc = np.concatenate([np.zeros_like(oc[:, :1]), np.cumsum(oc, axis=1)], axis=1)
    cod = np.concatenate([np.zeros_like(od[:, :1]), np.cumsum(od, axis=1)], axis=1)
    for k in (1, 3, 6):
        lo = np.maximum(b - k, 0)
        n = coc[day, b, node] - coc[day, lo, node]
        s = cod[day, b, node] - cod[day, lo, node]
        feats[f"olag{k}_n"] = n.astype(np.float32)
        feats[f"olag{k}_delay"] = np.where(n > 0, s / np.maximum(n, 1), np.nan).astype(np.float32)
    roc, rod = g["route_obs_count"], g["route_obs_delay_mean"] * g["route_obs_count"]
    croc = np.concatenate([np.zeros_like(roc[:, :1]), np.cumsum(roc, axis=1)], axis=1)
    crod = np.concatenate([np.zeros_like(rod[:, :1]), np.cumsum(rod, axis=1)], axis=1)
    lo = np.maximum(b - 3, 0)
    n = croc[day, b, r] - croc[day, lo, r]; s = crod[day, b, r] - crod[day, lo, r]
    feats["rolag3_n"] = n.astype(np.float32)
    feats["rolag3_delay"] = np.where(n > 0, s / np.maximum(n, 1), np.nan).astype(np.float32)
    # v5: node-level revision activity in completed bins (the same grid the graph model sees)
    vc, vs, va = g["rev_count"], g["rev_step_mean"] * g["rev_count"], g["rev_abs_mean"] * g["rev_count"]
    cvc = np.concatenate([np.zeros_like(vc[:, :1]), np.cumsum(vc, axis=1)], axis=1)
    cvs = np.concatenate([np.zeros_like(vs[:, :1]), np.cumsum(vs, axis=1)], axis=1)
    cva = np.concatenate([np.zeros_like(va[:, :1]), np.cumsum(va, axis=1)], axis=1)
    for k in (1, 3):
        lo = np.maximum(b - k, 0)
        n = cvc[day, b, node] - cvc[day, lo, node]
        feats[f"vlag{k}_n"] = n.astype(np.float32)
        feats[f"vlag{k}_step"] = np.where(n > 0, (cvs[day, b, node] - cvs[day, lo, node]) / np.maximum(n, 1), np.nan).astype(np.float32)
        feats[f"vlag{k}_abs"] = np.where(n > 0, (cva[day, b, node] - cva[day, lo, node]) / np.maximum(n, 1), np.nan).astype(np.float32)
    # v5: node-level revision activity in completed bins (the same grid the graph model sees)
    vc, vs, va = g["rev_count"], g["rev_step_mean"] * g["rev_count"], g["rev_abs_mean"] * g["rev_count"]
    cvc = np.concatenate([np.zeros_like(vc[:, :1]), np.cumsum(vc, axis=1)], axis=1)
    cvs = np.concatenate([np.zeros_like(vs[:, :1]), np.cumsum(vs, axis=1)], axis=1)
    cva = np.concatenate([np.zeros_like(va[:, :1]), np.cumsum(va, axis=1)], axis=1)
    for k in (1, 3):
        lo = np.maximum(b - k, 0)
        n = cvc[day, b, node] - cvc[day, lo, node]
        feats[f"vlag{k}_n"] = n.astype(np.float32)
        feats[f"vlag{k}_step"] = np.where(n > 0, (cvs[day, b, node] - cvs[day, lo, node]) / np.maximum(n, 1), np.nan).astype(np.float32)
        feats[f"vlag{k}_abs"] = np.where(n > 0, (cva[day, b, node] - cva[day, lo, node]) / np.maximum(n, 1), np.nan).astype(np.float32)
    return feats


def target_encoding(tr: dict, n_nodes: int, n_routes: int, k: float = 50.0):
    """Fit OFFLINE on training labels only; freeze for validation/calibration/test.

    These are learned training priors, not online residual-history channels.
    Never recompute them from validation/calibration/test labels.
    """
    g = float(tr["y"].mean())
    def enc(idx, n):
        c = np.bincount(idx, minlength=n).astype(np.float64)
        s = np.bincount(idx, weights=tr["y"], minlength=n)
        s2 = np.bincount(idx, weights=tr["y"].astype(np.float64) ** 2, minlength=n)
        mean = (s + k * g) / (c + k)
        var = np.where(c > 1, s2 / np.maximum(c, 1) - (s / np.maximum(c, 1)) ** 2, 0.0)
        return mean.astype(np.float32), np.sqrt(np.maximum(var, 0)).astype(np.float32), c.astype(np.float32)
    node_mean, node_std, node_n = enc(tr["node"], n_nodes)
    route_mean, _, _ = enc(tr["route"], n_routes)
    return node_mean, node_std, node_n, route_mean


def build_matrix(d: dict, lag: dict, node_mean, node_std, density, route_mean, tripfeat=None, kinfeat=None, weather=None):
    cols = {
        "h": d["h"], "hband": d["hband"], "sod": d["sod"], "dow": d["dow"], "seq": d["seq"],
        "delay": np.where(d["delay"] == -99999, np.nan, d["delay"]).astype(np.float32),
        "sched_dev": d["sched_dev"],
        "node_density": density[d["node"]], "node_mean_y": node_mean[d["node"]],
        "node_std_y": node_std[d["node"]], "route_mean_y": route_mean[d["route"]],
        **lag,
        **({k: tripfeat[k] for k in D.TRIPFEAT_FIELDS} if tripfeat is not None else {}),
        # v8: the bus's own kinematics, vehicle chain, disruption and rail exposure (aim2/kinfeat.py)
        **({k: (np.clip(kinfeat[k], -3600, 3600) if k == "kin_eta_gap_s" else kinfeat[k]) for k in K.FIELDS}
           if kinfeat is not None else {}),
        **({k: weather[k] for k in W.WEATHER_FIELDS} if weather is not None else {}),
        "route": d["route"],
    }
    names = list(cols)
    X = np.column_stack([np.asarray(cols[c], np.float32) for c in names])
    return X, names


def main(train_cap: int, sample_frac: float = 1.0) -> None:
    import lightgbm as lgb
    t0 = time.time()
    nodes = json.loads((OUT_DIR / "nodes.json").read_text()); n_nodes = len(nodes)
    RESULTS.mkdir(parents=True, exist_ok=True)
    routes = json.loads((OUT_DIR / "routes.json").read_text()); n_routes = len(routes)
    days = D.experiment_days()
    print("days:", days)
    sets = {s: D.load_days(days[s]) for s in ("train", "val")}
    pre_caches = {}
    if sample_frac < 1.0:
        # the feature matrix is built for every training sample before the row cap; with three times the
        # days of the v1 split that no longer fits, so thin the training samples first (seeded), reading
        # the per-sample caches day by day against the full day and thinning them with the same mask
        keep = np.random.default_rng(1).random(len(sets["train"]["y"])) < sample_frac
        pre_caches["train"] = D.thinned_caches(sets["train"], keep, n_nodes, n_routes)
        sets["train"] = D.thin_rows(sets["train"], keep)
        print(f"  training samples thinned to {sample_frac:.2f}: {int(keep.sum()):,}")
    for s in sets:
        print(f"  {s}: {len(sets[s]['y']):,} samples")
    strata, sinfo = D.density_strata(days["train"], n_nodes)
    print("density strata:", json.dumps(sinfo))
    density = np.zeros(n_nodes, np.float32)      # visits/day proxy from strata info
    density[strata >= 0] = strata[strata >= 0] + 1
    node_mean, node_std, node_n, route_mean = target_encoding(sets["train"], n_nodes, n_routes)

    trip_flag = {"on": False}
    def features(d, caches=None):
        g = D.load_history(d["days"], n_nodes, n_routes)
        lag = lag_features(d, g, n_nodes, n_routes)
        if caches is not None:
            tf, kf = caches
        else:
            tf = D.load_tripfeat(d, n_nodes, n_routes)
            kf = K.load_kinfeat(d)
        trip_flag["on"] = tf is not None
        wx = W.load_weather(d)
        trip_flag["kinfeat"] = kf is not None; trip_flag["weather"] = wx is not None
        return build_matrix(d, lag, node_mean, node_std, density, route_mean, tf, kf, wx)

    feats = {}
    for s in sets:
        feats[s], names = features(sets[s], pre_caches.get(s))
    print(f"features {len(names)}: {names}  ({time.time()-t0:.0f}s)", flush=True)

    rng = np.random.default_rng(0)
    tr_idx = rng.choice(len(sets["train"]["y"]), min(train_cap, len(sets["train"]["y"])), replace=False)
    va_idx = rng.choice(len(sets["val"]["y"]), min(1_000_000, len(sets["val"]["y"])), replace=False)
    Xtr, ytr = feats["train"][tr_idx], sets["train"]["y"][tr_idx]
    Xva, yva = feats["val"][va_idx], sets["val"]["y"][va_idx]
    cat = [names.index("route"), names.index("hband"), names.index("dow")]
    models, best_iterations = {}, {}
    for alpha in M.ALPHAS:
        t1 = time.time()
        params = dict(objective="quantile", alpha=alpha, learning_rate=0.05, num_leaves=127,
                      min_data_in_leaf=200, feature_fraction=0.9, bagging_fraction=0.8, bagging_freq=1,
                      num_threads=8, verbose=-1)
        dtr = lgb.Dataset(Xtr, ytr, feature_name=names, categorical_feature=cat, free_raw_data=False)
        dva = lgb.Dataset(Xva, yva, reference=dtr, categorical_feature=cat)
        m = lgb.train(params, dtr, num_boost_round=3000, valid_sets=[dva],
                      callbacks=[lgb.early_stopping(50, verbose=False)])
        models[alpha] = m
        best_iterations[str(alpha)] = int(m.best_iteration)
        m.save_model(str(RESULTS / f"lgbm_q{int(alpha*100)}.txt"))
        imp = sorted(zip(names, m.feature_importance("gain")), key=lambda kv: -kv[1])[:8]
        print(f"  alpha {alpha}: {m.best_iteration} rounds ({time.time()-t1:.0f}s)  top gain: "
              + ", ".join(f"{n}={int(v/1e3)}k" for n, v in imp), flush=True)

    # All three boosters are now frozen. Neither calibration nor test data has
    # been loaded during fitting, early stopping or training-prior estimation.
    bundle = A.begin(RESULTS, "lgbm", "lgbm", days,
                     [f"lgbm_q{int(a*100)}.txt" for a in M.ALPHAS],
                     {"node_ids": [n["stop_id"] for n in nodes], "route_ids": routes,
                      "strata": strata, "node_mean": node_mean, "node_std": node_std,
                      "route_mean": route_mean, "density": density},
                     {"features": names, "trip_features": trip_flag["on"],
                      "kinfeat": bool(trip_flag.get("kinfeat")), "weather": bool(trip_flag.get("weather")),
                      "best_iterations": best_iterations,
                      "implementation_sha256": A.file_digest(Path(__file__))},
                     sets["train"], sets["val"])

    def predict_quantiles(d):
        x, current_names = features(d)
        if current_names != names:
            raise ValueError("Held-out features differ from the frozen LightGBM schema")
        pred = [models[a].predict(x, num_iteration=best_iterations[str(a)],
                                  num_threads=8).astype(np.float32) for a in M.ALPHAS]
        q10 = pred[0]
        q50 = np.maximum(pred[1], q10)
        return q10, q50, np.maximum(pred[2], q50)

    cal = D.load_days(days["cal"])
    cq10, cq50, cq90 = predict_quantiles(cal)
    d_lo, d_hi = M.conformal_widths(cal["y"], cq10, cq90)
    A.save_predictions(RESULTS, bundle, "cal", cal, (cq10, cq50, cq90))
    cal_n = len(cal["y"])
    print(f"calibration: {cal_n:,} samples, shifts {d_lo:.3f}/{d_hi:.3f}s", flush=True)
    del cal, cq10, cq50, cq90

    # Test labels are opened only after model selection AND calibration finish.
    te = D.load_days(days["test"])
    q10, q50, q90 = predict_quantiles(te)
    hb_names = [b[2] for b in D.H_BANDS]
    st = strata[te["node"]]
    r_lgb = M.report("LightGBM (non-spatial control)", te["y"], q10, q50, q90, st, te["hband"], hb_names,
                     te["day"], days["test"])
    c10, c50, c90, cinfo = M.apply_conformal(q10, q50, q90, d_lo, d_hi)
    r_cqr = M.report("LightGBM + CQR (median-anchored; held-out-calibrated)", te["y"], c10, c50, c90,
                     st, te["hband"], hb_names, te["day"], days["test"])
    r_cqr["conformal_shift_s"] = {"q10_down": d_lo, "q90_up": d_hi}
    r_cqr["calibration_output"] = cinfo
    r_cqr["calibration"] = {"split": "cal", "days": days["cal"],
                            "samples_total": cal_n, "samples_used": cal_n}
    b10, b50, b90 = lookup_baseline(sets["train"], te, n_routes)
    r_base = M.report("lookup baseline (route x daytype x band x horizon)", te["y"], b10, b50, b90, st,
                      te["hband"], hb_names, te["day"], days["test"])
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "lgbm.json").write_text(json.dumps({"lgbm": r_lgb, "lgbm_cqr": r_cqr, "lookup": r_base, "strata": sinfo,
                                                    "days": days, "features": names,
                                                    "train_cap": int(train_cap),
                                                    "best_iterations": best_iterations,
                                                    "model_selection_samples": len(yva),
                                                    "evaluation_protocol": D.evaluation_protocol(),
                                                    "artifact_version": A.VERSION, "run_id": bundle["run_id"],
                                                    "feature_version": D.FEATURE_VERSION, "trip_features": trip_flag["on"],
                                                    "history_source": "raw stu_rev + causal GPS prefix replay; completed bins only"}, indent=1))
    M.print_report(r_base); M.print_report(r_lgb); M.print_report(r_cqr)
    A.save_predictions(RESULTS, bundle, "test", te, (q10, q50, q90),
                       q10_cqr=c10, q50_cqr=c50, q90_cqr=c90)
    A.finish(RESULTS, bundle)
    print(f"done ({time.time()-t0:.0f}s) -> {RESULTS}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--train-cap", type=int, default=6_000_000)
    ap.add_argument("--sample-frac", type=float, default=1.0,
                    help="seeded thinning of the training samples before features are built (many-day splits)")
    a = ap.parse_args()
    main(a.train_cap, a.sample_frac)

"""
aim2/holdout.py - confirmatory holdout: score the FROZEN bound models on days no
model, epoch choice or calibration shift has ever seen (default 2026-09-02..06).

    python aim2/holdout.py --mode predict --tags lgbm            # LightGBM process
    python aim2/holdout.py --mode predict --tags stgcn_v8 ...   # STGCN process (separate: libomp)
    python aim2/holdout.py --mode score                          # shifts from cal, then the holdout report

What it does, and deliberately does not do
- Rebuilds each holdout day's inputs with the same code the models were trained
  with (history v5 grids, tripfeat v3, LightGBM lag features) and predicts with
  the saved boosters / STGCN checkpoints, reconstructed from their bound context.
- Calibration shifts come from the CAL block's saved forecasts (28-29 Aug), never
  from the holdout: global CQR, per density x horizon (12 groups) and, new here,
  per density x horizon x daytype (24 groups; the cal block holds Fri+Sat, the
  holdout Wed-Sun, so weekday/weekend is a real shift axis).
- Reports every model raw and calibrated, plus the official point prediction
  (residual 0) and the train-fitted lookup baseline, revision-weighted AND
  pair-weighted (one weight per (trip, stop) pair, so a pair revised 40 times
  does not count 40 times), by day, daytype, density and horizon.
- Writes holdout_<first>_<last>.json next to the bundles. It never modifies a
  bundle, never refits anything, and never reads the holdout before shifts are fixed.
Shared modules (data/lgbm/stgcn/metrics/mondrian) are imported, not edited.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from aim2 import artifacts as A, data as D, metrics as M, mondrian as C, lgbm as L   # noqa: E402
from aim2 import kinfeat as K, weather as W                                          # noqa: E402
from aim2.dataset import OUT_DIR                                                    # noqa: E402

RESULTS = L.RESULTS
Y_SCALE = 100.0
HB = [b[2] for b in D.H_BANDS]
DAYTYPE = ("weekday", "weekend")
DHD_GROUPS = tuple(((lab * 4 + i) * 2 + t, f"{name}·{hb}·{dt}")
                   for lab, name in C.GROUPS for i, hb in enumerate(HB) for t, dt in enumerate(DAYTYPE))


# ------------------------------------------------------------------ metrics

def pair_weights(d: dict) -> np.ndarray:
    """1 / (number of revisions of the same (day, stop, route, seq, scheduled arrival))."""
    sched = d["obs_ts"].astype(np.int64) + d["h"].astype(np.int64) - d["sched_dev"].astype(np.int64)
    key = np.stack([d["day"].astype(np.int64), d["node"].astype(np.int64), d["route"].astype(np.int64),
                    d["seq"].astype(np.int64), sched], 1)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    return (1.0 / cnt[inv.ravel()]).astype(np.float64)


def summarise(y, q10, q50, q90, mask=None, w=None) -> dict:
    y, q10, q50, q90 = M._vectors(y, q10, q50, q90)
    M._ordered(q10, q50, q90)
    w = np.ones(len(y)) if w is None else np.asarray(w, np.float64)
    if mask is not None:
        y, q10, q50, q90, w = y[mask], q10[mask], q50[mask], q90[mask], w[mask]
    if len(y) == 0:
        return {"n": 0}
    W = w.sum()
    def wm(v): return float(np.sum(w * v) / W)
    def pin(q, a): d = y - q; return wm(np.maximum(a * d, (a - 1) * d))
    return {"n": int(len(y)), "w": round(float(W), 1),
            "PICP": round(wm((y >= q10) & (y <= q90)), 4), "MPIL_s": round(wm(q90 - q10), 1),
            "pinball_0.1": round(pin(q10, .1), 2), "pinball_0.5": round(pin(q50, .5), 2),
            "pinball_0.9": round(pin(q90, .9), 2), "MAE_median_s": round(wm(np.abs(y - q50)), 1),
            "cov_below_q10": round(wm(y <= q10), 4), "cov_below_q50": round(wm(y <= q50), 4),
            "cov_below_q90": round(wm(y <= q90), 4)}


def report(name, y, q, d, strata, w=None) -> dict:
    q10, q50, q90 = q
    out = {"model": name, "overall": summarise(y, q10, q50, q90, None, w), "by_density": {}, "by_horizon": {},
           "by_day": {}, "by_daytype": {}}
    for lab, key in C.GROUPS:
        out["by_density"][key] = summarise(y, q10, q50, q90, strata == lab, w)
    for i, nm in enumerate(HB):
        out["by_horizon"][nm] = summarise(y, q10, q50, q90, d["hband"] == i, w)
    for i, nm in enumerate(d["days"]):
        out["by_day"][nm] = summarise(y, q10, q50, q90, d["day"] == i, w)
    wk = d["dow"] >= 5
    out["by_daytype"] = {"weekday": summarise(y, q10, q50, q90, ~wk, w), "weekend": summarise(y, q10, q50, q90, wk, w)}
    return out


def print_report(r: dict, keys=("by_density", "by_horizon", "by_daytype", "by_day")) -> None:
    def row(k, s):
        if s.get("n", 0) == 0:
            return f"  {k:12} n=0"
        return (f"  {k:12} n={s['n']:>9,}  PICP={s['PICP']:.3f}  MPIL={s['MPIL_s']:6.0f}s  "
                f"pin(.1/.5/.9)={s['pinball_0.1']:.1f}/{s['pinball_0.5']:.1f}/{s['pinball_0.9']:.1f}  "
                f"MAE={s['MAE_median_s']:.0f}s  cov<q10={s['cov_below_q10']:.3f} cov<q90={s['cov_below_q90']:.3f}")
    print(f"== {r['model']} ==")
    print(row("overall", r["overall"]))
    for key in keys:
        for k, s in r.get(key, {}).items():
            print(row(k, s))


# ------------------------------------------------------------- calibration

def labels(strata_rows, hband, dow, scheme):
    if scheme == "global":
        return None
    if scheme == "density_horizon":
        return C.combine_groups(strata_rows, hband)
    if scheme == "density_horizon_daytype":
        base = C.combine_groups(strata_rows, hband)
        out = np.where(base < 0, -1, base * 2 + (np.asarray(dow) >= 5).astype(np.int64))
        return out.astype(np.int64)
    raise ValueError(scheme)


SCHEMES = {"global": None, "density_horizon": C.DH_GROUPS, "density_horizon_daytype": DHD_GROUPS}


def fit_shifts(cal, cal_raw, ccov, strata):
    """All shifts from the CAL block only (saved forecasts of the frozen model)."""
    y, q10, q90 = cal["y"][ccov], cal_raw[0][ccov], cal_raw[2][ccov]
    st, hb, dow = strata[cal["node"]][ccov], cal["hband"][ccov], cal["dow"][ccov]
    out = {"global": M.conformal_widths(y, q10, q90)}
    for scheme, table in SCHEMES.items():
        if table is not None:
            out[scheme] = C.mondrian_shifts(y, q10, q90, labels(st, hb, dow, scheme), table)
    return out


def apply_shifts(q, shifts, scheme, strata_rows, hband, dow):
    q10, q50, q90 = q
    if scheme == "global":
        lo, med, hi, _ = M.apply_conformal(q10, q50, q90, *shifts["global"])
        return lo, med, hi
    lo, med, hi, _ = C.apply_mondrian(q10, q50, q90, labels(strata_rows, hband, dow, scheme),
                                      shifts[scheme], SCHEMES[scheme])
    return lo, med, hi


# --------------------------------------------------------------- inference

def lgbm_predict(bundle, context, d, n_nodes, n_routes, threads):
    import lightgbm as lgb
    names = bundle["metadata"]["features"]; best = bundle["metadata"]["best_iterations"]
    g = D.load_history(d["days"], n_nodes, n_routes)
    lag = L.lag_features(d, g, n_nodes, n_routes)
    tf = D.load_tripfeat(d, n_nodes, n_routes)
    if tf is None:
        raise RuntimeError("tripfeat cache missing for holdout days")
    kf = K.load_kinfeat(d) if bundle["metadata"].get("kinfeat") else None
    wx = W.load_weather(d) if bundle["metadata"].get("weather") else None
    x, cur = L.build_matrix(d, lag, context["node_mean"], context["node_std"], context["density"],
                            context["route_mean"], tf, kf, wx)
    if cur != names:
        raise ValueError("Holdout features differ from the frozen LightGBM schema")
    pred = []
    for a in M.ALPHAS:
        booster = lgb.Booster(model_file=str(RESULTS / f"lgbm_q{int(a*100)}.txt"))
        pred.append(booster.predict(x, num_iteration=best[str(a)], num_threads=threads).astype(np.float32))
    q10 = pred[0]; q50 = np.maximum(pred[1], q10)
    return q10, q50, np.maximum(pred[2], q50), np.ones(len(q10), bool)


def stgcn_predict(tag, bundle, context, d, n_nodes, n_routes, threads):
    import torch
    from aim2 import stgcn as S
    torch.set_num_threads(threads)
    cfg = bundle["metadata"]["config"]; meta = bundle["metadata"]
    if cfg.get("standardise"):
        raise NotImplementedError("standardised checkpoints are not supported here")
    adj = {k[len("graph_"):]: v for k, v in context.items() if k.startswith("graph_")}
    rel_names, adjs = S.build_adjacencies(n_nodes, adj, cfg["no_graph"], cfg.get("k_hops", 2))
    masked = [n != "self" for n in rel_names]
    adaptive = (not cfg["no_graph"]) and bool(cfg.get("adaptive", True))
    P = cfg["P"]
    g = D.load_history(d["days"], n_nodes, n_routes)
    X = torch.from_numpy(S.input_grid(d, g, context["node_static"])).half()      # [day, T, N, C]
    tf = D.load_tripfeat(d, n_nodes, n_routes)
    if tf is None:
        raise RuntimeError("tripfeat cache missing for holdout days")
    kf = K.load_kinfeat(d) if meta.get("kinfeat") else None
    wx = W.load_weather(d) if meta.get("weather") else None
    feats = torch.from_numpy(S.sample_feats(d, tf, kf, wx))
    if feats.shape[1] != meta["sample_dim"] or X.shape[-1] != meta["c_in"]:
        raise ValueError(f"{tag}: holdout feature schema differs from the frozen checkpoint")
    pn, pf = S.path_tensors(d, tf)
    order, wins = S.windows(d, g["T"], P)
    node_t = torch.from_numpy(d["node"].astype(np.int64)); route_t = torch.from_numpy(d["route"].astype(np.int64))
    model = S.STGCN(meta["c_in"], cfg["channels"], adjs, meta["sample_dim"], n_routes, masked=masked,
                    adaptive=adaptive, n_nodes=n_nodes, bottleneck=cfg.get("bottleneck", 0),
                    path=bool(cfg.get("path", False)), path_k=D.PATH_K, path_dim=int(cfg.get("path_dim", 32)))
    model.load_state_dict(torch.load(RESULTS / f"{tag}.pt", map_location="cpu"))
    model.eval(); model.requires_grad_(False)
    pred = np.zeros((len(d["y"]), 3), np.float32); covered = np.zeros(len(d["y"]), bool)
    B = cfg.get("batch", 8)
    with torch.no_grad():
        for i in range(0, len(wins), B):
            ws = wins[i:i + B]
            xs, wos, nos, idxs = [], [], [], []
            for j, (dd, t, a, b) in enumerate(ws):
                xs.append(X[dd, t - P:t]); idx = torch.from_numpy(order[a:b]); idxs.append(idx)
                wos.append(torch.full((len(idx),), j, dtype=torch.long)); nos.append(node_t[idx])
            idx = torch.cat(idxs)
            x = torch.stack(xs).permute(0, 3, 1, 2).float()
            out = model(x, torch.cat(wos), torch.cat(nos), feats[idx], route_t[idx], pn[idx].long(), pf[idx].float())
            pred[idx.numpy()] = out.numpy(); covered[idx.numpy()] = True
    pred *= Y_SCALE
    q10 = pred[:, 0]; q50 = np.maximum(pred[:, 1], q10)
    return q10, q50, np.maximum(pred[:, 2], q50), covered


# -------------------------------------------------------------------- main

def _ids():
    node_ids = [n["stop_id"] for n in json.loads((OUT_DIR / "nodes.json").read_text())]
    route_ids = json.loads((OUT_DIR / "routes.json").read_text())
    return node_ids, route_ids


def _check_days(days, hold):
    if min(hold) <= max(days["test"]):
        raise ValueError("Holdout days must all be after the frozen test block")
    for dday in hold:
        for pat in ("residuals", "history", "tripfeat"):
            if not (OUT_DIR / f"{pat}_{dday}.npz").exists():
                raise FileNotFoundError(f"{pat}_{dday}.npz missing; build the holdout inputs first")


def pred_path(tag, dday):
    return RESULTS / f"holdout_pred_{tag}_{dday}.npz"


def predict(args):
    """Per model, per day: predict and save. Run LightGBM and STGCN tags in SEPARATE
    processes (the two OpenMP runtimes cannot share one process on this machine)."""
    t0 = time.time(); days = D.experiment_days(); hold = list(args.days); _check_days(days, hold)
    node_ids, route_ids = _ids(); N, n_routes = len(node_ids), len(route_ids)
    kinds = set()
    for tag in args.tags:
        bundle, context = A.load_bundle(RESULTS, tag, days, node_ids, route_ids)
        kinds.add(bundle["kind"])
        if len(kinds) > 1:
            raise ValueError("Predict LightGBM and STGCN tags in separate processes (libomp conflict)")
        for dday in hold:
            if pred_path(tag, dday).exists() and not args.force:
                print(f"  {dday} {tag}: cached", flush=True); continue
            d = D.load_days([dday])
            fn = lgbm_predict if bundle["kind"] == "lgbm" else (lambda *a: stgcn_predict(tag, *a))
            q10, q50, q90, cov = fn(bundle, context, d, N, n_routes, args.threads)
            np.savez_compressed(pred_path(tag, dday), q10=q10, q50=q50, q90=q90, covered=cov,
                                run_id=bundle["run_id"], day=dday, n=len(d["y"]))
            print(f"  {dday} {tag}: {int(cov.sum()):,}/{len(cov):,} rows predicted  ({time.time()-t0:.0f}s)", flush=True)


def score(args):
    """Shifts from CAL only; then load the holdout labels and the saved predictions."""
    t0 = time.time(); days = D.experiment_days(); hold = list(args.days); _check_days(days, hold)
    node_ids, route_ids = _ids(); N, n_routes = len(node_ids), len(route_ids)
    bundles, shifts, strata = {}, {}, None
    cal = D.load_days(days["cal"])
    for tag in args.tags:
        bundle, context = A.load_bundle(RESULTS, tag, days, node_ids, route_ids)
        cal_raw, ccov = A.load_predictions(RESULTS, bundle, "cal", cal)
        st = context["strata"]
        if strata is None:
            strata = st
        elif not np.array_equal(strata, st):
            raise ValueError("Density strata differ between bundles")
        shifts[tag] = fit_shifts(cal, cal_raw, ccov, st); bundles[tag] = (bundle, context)
        print(f"{tag}: shifts fixed from cal ({int(ccov.sum()):,} rows)  ({time.time()-t0:.0f}s)", flush=True)
    del cal
    parts = [D.load_days([dday]) for dday in hold]
    d = {k: np.concatenate([p[k] for p in parts]) for k in ("node", "route", "obs_ts", "h", "y", "seq", "delay",
                                                            "sched_dev", "sod", "bin", "dow", "hband")}
    d["day"] = np.concatenate([np.full(len(p["y"]), i, np.int16) for i, p in enumerate(parts)]); d["days"] = hold
    sizes = [len(p["y"]) for p in parts]; del parts
    y = d["y"].astype(np.float64); st = strata[d["node"]]; w_pair = pair_weights(d)
    print(f"holdout rows {len(y):,}; unique pairs {int(round(w_pair.sum())):,}  ({time.time()-t0:.0f}s)", flush=True)
    out = {"holdout_days": hold, "frozen_split": days, "results_dir": str(RESULTS), "n_rows": int(len(y)),
           "n_pairs": int(round(w_pair.sum())), "schemes": list(SCHEMES),
           "note": "shifts fitted on the cal block only; holdout never used for fitting, selection or calibration",
           "models": {}}
    zero = np.zeros(len(y), np.float32)
    out["official"] = {"revision_weighted": report("official point prediction (residual 0; no interval)", y, (zero, zero, zero), d, st),
                       "pair_weighted": report("official point prediction (pair-weighted)", y, (zero, zero, zero), d, st, w_pair)}
    tr = D.load_days(days["train"]); b = L.lookup_baseline(tr, d, n_routes); del tr
    out["lookup"] = {"revision_weighted": report("lookup baseline (route x daytype x band x horizon; train-fitted)", y, b, d, st),
                     "pair_weighted": report("lookup baseline (pair-weighted)", y, b, d, st, w_pair)}
    print_report(out["official"]["revision_weighted"], keys=("by_daytype",)); print_report(out["lookup"]["revision_weighted"], keys=("by_daytype",))
    for tag in args.tags:
        qs = [[], [], []]; covs = []
        for dday, n in zip(hold, sizes):
            with np.load(pred_path(tag, dday), allow_pickle=False) as z:
                if str(z["run_id"]) != bundles[tag][0]["run_id"] or int(z["n"]) != n:
                    raise ValueError(f"{tag} {dday}: saved prediction belongs to another run or dataset")
                for i, k in enumerate(("q10", "q50", "q90")):
                    qs[i].append(z[k])
                covs.append(z["covered"])
        q10, q50, q90 = (np.concatenate(v) for v in qs); cov = np.concatenate(covs)
        sub = {k: (v[cov] if isinstance(v, np.ndarray) and len(v) == len(cov) else v) for k, v in d.items()}
        ys, sts, ws = y[cov], st[cov], w_pair[cov]; raw = (q10[cov], q50[cov], q90[cov])
        entry = {"covered": int(cov.sum()), "total": int(len(cov)),
                 "raw": {"revision_weighted": report(f"{tag} raw", ys, raw, sub, sts),
                         "pair_weighted": report(f"{tag} raw (pair-weighted)", ys, raw, sub, sts, ws)},
                 "calibrated": {}}
        print_report(entry["raw"]["revision_weighted"])
        for scheme in SCHEMES:
            cq = apply_shifts(raw, shifts[tag], scheme, sts, sub["hband"], sub["dow"])
            entry["calibrated"][scheme] = {
                "revision_weighted": report(f"{tag} + CQR[{scheme}]", ys, cq, sub, sts),
                "pair_weighted": report(f"{tag} + CQR[{scheme}] (pair-weighted)", ys, cq, sub, sts, ws)}
            print_report(entry["calibrated"][scheme]["revision_weighted"],
                         keys=("by_horizon", "by_daytype") if scheme != "density_horizon_daytype"
                         else ("by_density", "by_horizon", "by_daytype", "by_day"))
        entry["shifts"] = {"global": shifts[tag]["global"], **{s: shifts[tag][s] for s in SCHEMES if s != "global"}}
        out["models"][tag] = entry
    path = RESULTS / f"holdout_{hold[0]}_{hold[-1]}.json"
    path.write_text(json.dumps(out, indent=1, allow_nan=False, default=float))
    print(f"wrote {path}  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--mode", choices=("predict", "score"), required=True)
    ap.add_argument("--days", nargs="+", default=["2026-09-02", "2026-09-03", "2026-09-04", "2026-09-05", "2026-09-06"])
    ap.add_argument("--tags", nargs="+", default=["lgbm", "stgcn_v8_nograph", "stgcn_v8_nograph_path", "stgcn_v8", "stgcn_v8_path"])
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--force", action="store_true", help="re-predict even if a per-day prediction file exists")
    ap.add_argument("--results", default=None, help="bundle directory (default: the current lgbm.RESULTS)")
    a = ap.parse_args()
    if a.results:
        RESULTS = Path(a.results)
    predict(a) if a.mode == "predict" else score(a)

"""
aim2/live_check.py - does the live feature state reproduce the offline caches?

    python aim2/live_check.py --date 2026-09-06 --at 08:00 12:30 17:30 [--n 400]
    python aim2/live_check.py --date 2026-09-08 --at 08:00 --visits stream --fixes committed

Replays the archive into aim2.live.LiveState up to each check time with the offline
release rules (visits from history.confirmed_visits, fixes usable from the next
collector cycle), then, for archived revisions issued in the first collector cycle at
or after that time that are rows of residuals_<date>.npz, builds the live feature
vector and compares it column by column with the cached offline matrix
(lgbm.build_matrix over history / tripfeat / kinfeat / weather caches - the matrix
the boosters were trained and scored on). Reports the exact-match share per column
and the median-quantile gap between the two feature vectors.

With --visits stream --fixes committed the production sources are used instead
(arrivals.db rows published by reconstruct.py --stream; a fix counts once committed);
the difference to the offline rule is then a measurement of source timing, not code.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from aim2 import data as D, lgbm as L, kinfeat as K, weather as W, live as LV   # noqa: E402
from aim2.tripfeat import _pack                                                 # noqa: E402
from reconstruct import _midnight_epoch, SERVICE_DAY_CUTOVER                    # noqa: E402


def offline_matrix(model: LV.LiveModel, date: str):
    d = D.load_days([date])
    n_nodes, n_routes = len(model.node_ids), len(model.route_ids)
    g = D.load_history([date], n_nodes, n_routes)
    lag = L.lag_features(d, g, n_nodes, n_routes)
    tf = D.load_tripfeat(d, n_nodes, n_routes)
    kf = K.load_kinfeat(d) if model.kinfeat else None
    wx = W.load_weather(d) if model.weather else None
    X, names = L.build_matrix(d, lag, model.node_mean, model.node_std, model.density, model.route_mean, tf, kf, wx)
    if names != model.names:
        raise ValueError("offline feature schema differs from the deployed bundle")
    lo = _midnight_epoch(date) + SERVICE_DAY_CUTOVER * 3600
    keys = _pack(d["obs_ts"] - lo, d["node"], d["h"], d["seq"])
    order = np.argsort(keys, kind="stable")
    return d, X, keys[order], order, lo


def main(a) -> None:
    t0 = time.time()
    results, tag = (Path(a.results), a.tag) if a.results else LV.deployed()
    model = LV.LiveModel(results, tag)
    d, X, skeys, order, lo = offline_matrix(model, a.date)
    print(f"{a.date}: offline matrix {X.shape}  ({time.time()-t0:.0f}s)", flush=True)
    state = LV.LiveState(model, visits=a.visits, fixes=a.fixes, warm_h=48)
    nodes = {s: i for i, s in enumerate(model.node_ids)}
    mid = _midnight_epoch(a.date)
    report = {"date": a.date, "visits": a.visits, "fixes": a.fixes, "checks": []}
    agg = {n: [0, 0] for n in model.names}          # matches, compared
    gaps = []
    for hhmm in a.at:
        hh, mm = map(int, hhmm.split(":"))
        t = mid + hh * 3600 + mm * 60
        cyc = state.cx.execute("SELECT MIN(obs_ts) FROM stu_rev INDEXED BY ix_stu_ts WHERE obs_ts >= ? AND obs_ts < ?",
                               (t, t + 600)).fetchone()[0]
        if cyc is None:
            print(f"  {hhmm}: no archived cycle"); continue
        state.refresh(cyc, stu_until=cyc - 1)
        rows = state.cx.execute("""
            SELECT trip_id, route_id, stop_id, stop_seq, pred_arrival, delay FROM stu_rev INDEXED BY ix_stu_ts
            WHERE obs_ts = ? ORDER BY rowid""", (cyc,)).fetchall()
        n_done = n_missing = 0
        per = {n: [0, 0] for n in model.names}
        worst = {}
        q_off, q_live = [], []
        for trip, rid, sid, seq, pred, delay in rows:
            rk = rid.split("-", 1)[0].upper(); node = nodes.get(sid)
            if node is None or seq is None or seq <= 1:
                continue
            h = pred - cyc
            if not (30 <= h <= 3600):
                continue
            key = ((int(cyc - lo) << 34) | (node << 20) | (int(h) << 8)) | min(int(seq), 255)
            pos = int(np.searchsorted(skeys, key))
            if pos >= len(skeys) or skeys[pos] != key:
                continue                                  # not a labelled sample (no observed arrival)
            i = order[pos]
            x, meta = state.features({"trip_id": trip, "route_key": rk, "stop_id": sid, "stop_seq": seq,
                                      "pred_arrival": pred, "delay_s": delay}, float(cyc))
            if x is None:
                n_missing += 1; continue
            off = X[i]
            for j, name in enumerate(model.names):
                same = (np.isnan(off[j]) and np.isnan(x[j])) or abs(float(off[j]) - float(x[j])) <= 1e-3 * max(1.0, abs(float(off[j])))
                per[name][1] += 1; per[name][0] += int(same)
                if not same and name not in worst:
                    worst[name] = (float(off[j]), float(x[j]), trip, seq)
            q_off.append(off); q_live.append(x)
            n_done += 1
            if n_done >= a.n:
                break
        if q_off:
            qo = model.predict(np.asarray(q_off, np.float32))[1]; ql = model.predict(np.asarray(q_live, np.float32))[1]
            gap = np.abs(qo - ql); gaps.append(gap)
        else:
            gap = np.zeros(0)
        bad = sorted(((per[n][0] / per[n][1] if per[n][1] else 1.0, n) for n in per))[:8]
        print(f"  {hhmm} (cycle {time.strftime('%H:%M:%S', time.localtime(cyc))}): {n_done} rows compared, "
              f"{n_missing} refused; median |q50 gap| {np.median(gap) if len(gap) else float('nan'):.1f}s, "
              f"p95 {np.percentile(gap, 95) if len(gap) else float('nan'):.1f}s  ({time.time()-t0:.0f}s)", flush=True)
        for share, n in bad:
            if share < 1.0:
                o, l_, trip, seq = worst[n]
                print(f"      {n:24s} match {share:.3f}   e.g. offline {o:.3f} live {l_:.3f} ({trip} seq {seq})")
        for n in per:
            agg[n][0] += per[n][0]; agg[n][1] += per[n][1]
        report["checks"].append({"at": hhmm, "cycle": cyc, "rows": n_done, "refused": n_missing,
                                 "q50_gap_median_s": float(np.median(gap)) if len(gap) else None,
                                 "q50_gap_p95_s": float(np.percentile(gap, 95)) if len(gap) else None,
                                 "match": {n: (per[n][0] / per[n][1] if per[n][1] else None) for n in per}})
    total = sum(v[1] for v in agg.values()); ok = sum(v[0] for v in agg.values())
    allgap = np.concatenate(gaps) if gaps else np.zeros(0)
    print(f"overall: {ok}/{total} feature values match ({ok/max(total,1):.4f}); columns below 0.99: "
          + ", ".join(f"{n}={agg[n][0]/agg[n][1]:.3f}" for n in agg if agg[n][1] and agg[n][0] / agg[n][1] < 0.99)
          + f"; median |q50 gap| {np.median(allgap) if len(allgap) else float('nan'):.1f}s")
    report["overall_match"] = ok / max(total, 1)
    report["q50_gap_median_s"] = float(np.median(allgap)) if len(allgap) else None
    out = LV.LIVE_DIR / f"check_{a.date}_{a.visits}_{a.fixes}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--date", required=True)
    ap.add_argument("--at", nargs="+", default=["08:00", "12:30", "17:30"])
    ap.add_argument("--n", type=int, default=400, help="rows compared per check time")
    ap.add_argument("--visits", choices=("replay", "stream"), default="replay")
    ap.add_argument("--fixes", choices=("next_cycle", "committed"), default="next_cycle")
    ap.add_argument("--results", default=None); ap.add_argument("--tag", default="lgbm")
    main(ap.parse_args())

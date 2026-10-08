"""
aim2/tripfeat.py - three causal, per-sample trip features for BOTH Aim 2 models.

    python aim2/tripfeat.py --all
    python aim2/tripfeat.py --date 2026-08-30

Delay travels with the vehicle, not the stop. For every prediction revision
in residuals_<date>.npz (matched by stop node, issue time, horizon and
sequence), using only what was available at the revision's issue time:

  up_dev / up_minus_delay / up_age / up_gap
      the trip's latest GPS-confirmed schedule deviation at an UPSTREAM stop
      (confirmed_visits(): the same first-confirmation replay as history v4
      and reconstruct.py --stream; available <= issue time), and how far it
      disagrees with the operator's delay published in this revision
  rev_n / rev_drift / rev_maxstep / rev_age
      how this very (trip, stop) prediction has been revised in the previous
      15 minutes - Aim 1's instability, fed to Aim 2 - and how long it has
      been tracked
  hw_actual / hw_sched / hw_ratio
      this stop's headway state: time from the last confirmed arrival of the
      same route (known by issue time) to this trip's scheduled arrival,
      against the scheduled gap; a ratio well below one is a bunching signal
  up_op_err / up_op_err_last                                  (v2)
      at the trip's latest confirmed upstream visit, how wrong the OPERATOR's
      own prediction turned out to be: for the prediction issued at a horizon
      matching this revision's (5 / 15 / 30 min buckets), and for its final
      pre-arrival prediction. The residual's own autoregressive signal.
  gap_behind / gap_ahead                                      (v2)
      published predicted gap from this trip to the next and previous bus of
      the same route at this stop, as the feed stood at issue time (bunching
      from public data alone)
  route_pos / n_routes_stop / stop_is_station                 (v2)
      static context: fraction of the trip's stops already covered, number of
      bus routes serving the stop, and whether it is a station/platform
  path_node1..4 / path_dev2..4 / path_age2..4 / path_gap2..4  (v3)
      the trip's PATH_K most recent confirmed upstream visits, closest first
      (the first one is up_*): the stop's node index (STGCN path head only),
      the deviation confirmed there, how long ago it became known and the
      number of stops between - the bus's own trail, delivered per trip

Output: data/aim2/tripfeat_<date>.npz, row-aligned with residuals_<date>.npz
(NaN where a feature is unknown). The archive scan is throttled and aborts
if the live collector goes stale.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from aim2.dataset import OUT_DIR, H_MIN, H_MAX, CHUNK, STALE_S, bus_route_keys   # noqa: E402
from aim2.data import TRIPFEAT_VERSION, TRIPFEAT_FIELDS, PATH_NODE_FIELDS, PATH_K   # noqa: E402
from aim2 import history as H                                                      # noqa: E402
from reconstruct import _midnight_epoch, _trip_stops, GTFS_DB, SERVICE_DAY_CUTOVER  # noqa: E402
from rtdata import COLLECTOR_DB                                                    # noqa: E402

REV_WINDOW_S = 900
ERR_HORIZONS = (300, 900, 1800)     # operator-error buckets evaluated at each confirmed visit
GAP_FRESH_S = 900                   # a neighbour bus's published prediction counts if issued within 15 min


def node_static(gx, node_ids: list[str]) -> dict:
    """Per node: number of bus routes serving the stop (GTFS index) and a
    station/platform flag from the stop name. Cached in nodes_static.json."""
    p = OUT_DIR / "nodes_static.json"
    if p.exists():
        d = json.loads(p.read_text())
        if d.get("node_ids") == node_ids:
            return {"n_routes": np.asarray(d["n_routes"], np.float32),
                    "is_station": np.asarray(d["is_station"], np.float32)}
    bus = bus_route_keys()
    trips_bus = {t for t, rid in gx.execute("SELECT trip_id, route_id FROM trips")
                 if rid.split("-", 1)[0].upper() in bus}
    route_of = {t: rid.split("-", 1)[0].upper() for t, rid in gx.execute("SELECT trip_id, route_id FROM trips")}
    per_stop: dict[str, set] = {}
    for t, s in gx.execute("SELECT DISTINCT trip_id, stop_id FROM stop_times"):
        if t in trips_bus:
            per_stop.setdefault(s, set()).add(route_of[t])
    names = dict(gx.execute("SELECT stop_id, name FROM stops"))
    n_routes = [len(per_stop.get(s, ())) for s in node_ids]
    is_station = [1 if any(k in (names.get(s, "") or "").lower() for k in ("station", "platform", "busway", "interchange"))
                  else 0 for s in node_ids]
    p.write_text(json.dumps({"node_ids": node_ids, "n_routes": n_routes, "is_station": is_station}))
    return {"n_routes": np.asarray(n_routes, np.float32), "is_station": np.asarray(is_station, np.float32)}


def upstream_path(visits, seq: int, k: int = PATH_K) -> list:
    """The trip's k most recent confirmed visits strictly upstream of `seq`,
    closest first; one entry per stop sequence (the first confirmation wins).
    `visits` are (seq, dev, known, err_last, err_at, node) in availability order."""
    best = {}
    for v in visits:
        if v[0] < seq and v[0] not in best:
            best[v[0]] = v
    return [best[q] for q in sorted(best, reverse=True)[:k]]


def _pack(ots_off, node, h, seq):
    return (((ots_off.astype(np.int64) << 34) | (node.astype(np.int64) << 20))
            | (h.astype(np.int64) << 8)) | np.minimum(seq.astype(np.int64), 255)


def build(date: str) -> Path:
    t0 = time.time()
    node_ids = [n["stop_id"] for n in json.loads((OUT_DIR / "nodes.json").read_text())]
    route_ids = json.loads((OUT_DIR / "routes.json").read_text())
    nodes = {s: i for i, s in enumerate(node_ids)}
    routes = {r: i for i, r in enumerate(route_ids)}
    mid = _midnight_epoch(date)
    lo = mid + SERVICE_DAY_CUTOVER * 3600
    hi = lo + 86400

    # target rows to align with
    with np.load(OUT_DIR / f"residuals_{date}.npz") as z:
        keys = _pack(z["obs_ts"] - lo, z["node"], z["h"], z["seq"])
        n_rows = len(keys)
    order = np.argsort(keys, kind="stable")
    skeys = keys[order]
    out = {k: np.full(n_rows, np.nan, np.float32) for k in TRIPFEAT_FIELDS + PATH_NODE_FIELDS}

    # confirmed visits, in availability order (previous day included by the replay)
    visits = sorted(H.confirmed_visits(date, lo - 3 * 3600, hi), key=lambda v: v[0])
    print(f"{date}: {len(visits):,} confirmed visits replayed ({time.time()-t0:.0f}s)", flush=True)

    gx = sqlite3.connect(f"file:{GTFS_DB}?mode=ro", uri=True)
    sched_cache: dict[str, dict] = {}
    n_stops_cache: dict[str, int] = {}

    def sched_arr(trip, seq):
        if trip not in sched_cache:
            stops = _trip_stops(gx, trip) or []
            sched_cache[trip] = {s[0]: mid + s[4] for s in stops}
            n_stops_cache[trip] = len(stops)
        return sched_cache[trip].get(seq)

    static = node_static(gx, node_ids)          # per node: n bus routes, is-station flag

    def op_errors(trip, seq, arr):
        """The operator's realised errors at a confirmed visit, from that
        visit's own revision history: final pre-arrival prediction, and the
        prediction that stood at each horizon bucket before the arrival."""
        h = hist.get((trip, seq))
        if not h:
            return None, {}
        last = None
        at = {}
        for ots_, pred_ in h:                   # issue order
            if ots_ < arr:
                last = pred_
            for hb in ERR_HORIZONS:
                if ots_ <= arr - hb:
                    at[hb] = pred_
        return (arr - last) if last is not None else None, {hb: arr - p for hb, p in at.items()}

    trip_vis: dict[str, list] = {}           # trip -> [(seq, dev, known, err_last, err_at, node)]
    last_arr: dict[tuple, tuple] = {}        # (stop, route) -> (t_arr, sched_arr_abs)
    revs: dict[tuple, deque] = {}            # (trip, seq) -> deque of (obs_ts, pred) within REV_WINDOW_S
    hist: dict[tuple, list] = {}             # (trip, seq) -> every revision of the day (for op_errors)
    stop_preds: dict[tuple, dict] = {}       # (stop, route) -> {trip: (obs_ts, pred)} as the feed stood
    first_seen: dict[tuple, int] = {}
    vi = 0
    cx = sqlite3.connect(f"file:{COLLECTOR_DB}?mode=ro", uri=True, timeout=30)
    latest = cx.execute("SELECT MAX(obs_ts) FROM poll_log").fetchone()[0] or 0
    monitor_live = time.time() - latest < STALE_S
    scanned = matched = 0
    cursor_ts, cursor_id = lo, 0
    while True:
        rows = cx.execute("""
            SELECT rowid, obs_ts, trip_id, route_id, stop_id, stop_seq, pred_arrival, delay
            FROM stu_rev INDEXED BY ix_stu_ts
            WHERE obs_ts >= ? AND obs_ts < ?
              AND (obs_ts > ? OR (obs_ts = ? AND rowid > ?))
            ORDER BY obs_ts, rowid LIMIT ?""", (lo, hi, cursor_ts, cursor_ts, cursor_id, CHUNK)).fetchall()
        if not rows:
            break
        cursor_id, cursor_ts = rows[-1][:2]
        scanned += len(rows)
        for _, ots, trip, rid, sid, seq, pred, delay in rows:
            # release every visit that had become known by this issue time
            while vi < len(visits) and visits[vi][0] <= ots:
                known, vtrip, vseq, vsid, vrk, arr, dep, sa, sd = visits[vi]; vi += 1
                dev = (dep - sd) if vseq == 1 else (arr - sa)
                err_last, err_at = op_errors(vtrip, vseq, arr)
                trip_vis.setdefault(vtrip, []).append((vseq, dev, known, err_last, err_at, nodes.get(vsid)))
                prev = last_arr.get((vsid, vrk))
                if vseq > 1 and (prev is None or arr > prev[0]):
                    last_arr[(vsid, vrk)] = (arr, sa)
            rk = rid.split("-", 1)[0].upper()
            node, route = nodes.get(sid), routes.get(rk)
            h = pred - ots
            if node is None or route is None or seq <= 1 or not (H_MIN <= h <= H_MAX):
                continue
            key = ((int(ots - lo) << 34) | (node << 20) | (int(h) << 8)) | min(int(seq), 255)
            pos = int(np.searchsorted(skeys, key))
            rk_key = (trip, seq)
            hist.setdefault(rk_key, []).append((ots, pred))
            # revision dynamics of this very prediction, before recording it
            dq = revs.get(rk_key)
            if dq is None:
                dq = revs[rk_key] = deque()
                first_seen[rk_key] = ots
            while dq and dq[0][0] < ots - REV_WINDOW_S:
                dq.popleft()
            hit = pos < len(skeys) and skeys[pos] == key
            if hit:
                i = order[pos]; matched += 1
                if dq:
                    preds = [p for _, p in dq] + [pred]
                    out["rev_n"][i] = len(dq)
                    out["rev_drift"][i] = pred - dq[0][1]
                    out["rev_maxstep"][i] = max(abs(b - a) for a, b in zip(preds, preds[1:]))
                else:
                    out["rev_n"][i] = 0; out["rev_drift"][i] = 0.0; out["rev_maxstep"][i] = 0.0
                out["rev_age"][i] = ots - first_seen[rk_key]
                # upstream confirmed deviations of the same trip, closest first (v3: PATH_K of them)
                path = upstream_path(trip_vis.get(trip, ()), seq)
                for k, (vseq, dev, known, _, _, vnode) in enumerate(path, 1):
                    if vnode is not None:
                        out[f"path_node{k}"][i] = vnode
                    if k >= 2:
                        out[f"path_dev{k}"][i] = dev
                        out[f"path_age{k}"][i] = ots - known
                        out[f"path_gap{k}"][i] = seq - vseq
                if path:
                    vseq, dev, known, err_last, err_at, _ = path[0]
                    out["up_dev"][i] = dev
                    out["up_age"][i] = ots - known
                    out["up_gap"][i] = seq - vseq
                    if delay is not None:
                        out["up_minus_delay"][i] = dev - delay
                    if err_last is not None:
                        out["up_op_err_last"][i] = err_last
                    if err_at:
                        hb = min(ERR_HORIZONS, key=lambda H_: abs(H_ - h))   # nearest horizon bucket
                        if hb in err_at:
                            out["up_op_err"][i] = err_at[hb]
                # published gaps to the buses behind / ahead at this stop (feed as of now)
                sp = stop_preds.get((sid, rk))
                if sp:
                    behind = ahead = None
                    for other, (o_ts, o_pred) in sp.items():
                        if other == trip or o_ts < ots - GAP_FRESH_S or o_pred < ots - 60:
                            continue
                        if o_pred > pred and (behind is None or o_pred < behind):
                            behind = o_pred
                        if o_pred < pred and (ahead is None or o_pred > ahead):
                            ahead = o_pred
                    if behind is not None:
                        out["gap_behind"][i] = behind - pred
                    if ahead is not None:
                        out["gap_ahead"][i] = pred - ahead
                # static context
                sched_arr(trip, seq)
                n_st = n_stops_cache.get(trip, 0)
                if n_st:
                    out["route_pos"][i] = seq / n_st
                out["n_routes_stop"][i] = static["n_routes"][node]
                out["stop_is_station"][i] = static["is_station"][node]
                # headway state at this stop for this route
                sa_this = sched_arr(trip, seq)
                prev = last_arr.get((sid, rk))
                if sa_this is not None and prev is not None and prev[0] < sa_this and prev[1] < sa_this:
                    out["hw_actual"][i] = sa_this - prev[0]
                    out["hw_sched"][i] = sa_this - prev[1]
                    if sa_this - prev[1] > 60:
                        out["hw_ratio"][i] = (sa_this - prev[0]) / (sa_this - prev[1])
            dq.append((ots, pred))
            sp = stop_preds.setdefault((sid, rk), {})
            sp[trip] = (ots, pred)
            if len(sp) > 40:                    # forget stale neighbours
                for other in [t for t, (o_ts, _) in sp.items() if o_ts < ots - 1800]:
                    del sp[other]
        if monitor_live:
            last = cx.execute("SELECT MAX(obs_ts) FROM poll_log").fetchone()[0] or 0
            if time.time() - last >= STALE_S:
                raise RuntimeError("Collector is stale; stopping tripfeat build to avoid contention.")
        time.sleep(0.05)
    cx.close(); gx.close()
    path = OUT_DIR / f"tripfeat_{date}.npz"
    tmp = path.with_suffix(".part.npz")
    np.savez_compressed(tmp, **out, feature_version=TRIPFEAT_VERSION, date=date,
                        node_ids=node_ids, route_ids=route_ids, n_rows=n_rows,
                        n_scanned=scanned, n_matched=matched)
    tmp.replace(path)
    cov = {k: float(np.isfinite(out[k]).mean()) for k in ("up_dev", "rev_n", "hw_ratio", "path_dev2", f"path_dev{PATH_K}")}
    print(f"{path.name}: {matched:,}/{n_rows:,} rows matched; coverage up {cov['up_dev']:.2f} "
          f"rev {cov['rev_n']:.2f} hw {cov['hw_ratio']:.2f} path2 {cov['path_dev2']:.2f} "
          f"path{PATH_K} {cov[f'path_dev{PATH_K}']:.2f}  ({time.time()-t0:.0f}s)", flush=True)
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--date", action="append")
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    dates = (sorted(p.stem.split("_")[1] for p in OUT_DIR.glob("residuals_*.npz"))
             if args.all else args.date or [])
    if not dates:
        ap.error("choose --date YYYY-MM-DD or --all")
    for d in dates:
        cached = OUT_DIR / f"tripfeat_{d}.npz"
        if args.all and cached.exists():
            with np.load(cached, allow_pickle=False) as z:
                if str(z["feature_version"]) == TRIPFEAT_VERSION:
                    continue                    # only rebuild caches of an older feature version
        build(d)

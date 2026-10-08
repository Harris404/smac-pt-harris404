"""Point-in-time feature history, independent of realised-arrival labels.

    python aim2/history.py --all
    python aim2/history.py --date 2026-08-30

Read raw prediction revisions, including visits without a reconstructed arrival.
Aggregate feed counts, published delay and prediction horizon. Never join
retrospective arrival labels or filter history on realised prediction error.
Consumers use completed bins strictly before the query's bin, not its own bin.
The cache is separate from residuals_*.npz, which remain supervised labels.

v4 replays raw GPS chronologically using the SAME first-confirmation matcher
as reconstruct.py --stream. Schedule deviations become history only once a
later outside segment confirms the visit. Never read observed.t_known: v3's
batch-generated timestamps and even its chosen pass depended on future GPS.
The archive records poll START, not commit time. We conservatively release
each poll's fixes at the NEXT recorded collector-cycle start (the single
collector commits before starting another cycle). No successor => unavailable.
This is a counterfactual continuously running replay, not a measurement of
the real stream process's historical latency/uptime. Static GTFS is held fixed.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from aim2.dataset import OUT_DIR, H_MIN, H_MAX, CHUNK, STALE_S
from reconstruct import (CausalTripReplay, _midnight_epoch, _service_date,
                         _trip_stops, GTFS_DB, SERVICE_DAY_CUTOVER)
from rtdata import COLLECTOR_DB

FEATURE_VERSION = "raw-feed-history-v5-causal-gps-revisions"
AVAILABILITY_POLICY = "next recorded collector cycle; first confirmed GPS visit"
BIN_S = 300
T = 30 * 3600 // BIN_S  # preserve the existing 04:00 service-day convention
OBS_CAP_S = 3600
FIELDS = ("count", "delay_count", "delay_mean", "hmean",
          "route_count", "route_delay_count", "route_delay_mean",
          "obs_count", "obs_delay_mean", "route_obs_count", "route_obs_delay_mean",
          # v5: how predictions issued in this bin at this stop are being REVISED
          # (step = new prediction - previous prediction of the same trip/stop):
          # Aim 1's instability as a node signal the graph can propagate
          "rev_count", "rev_step_mean", "rev_abs_mean")


def empty_grid(n_nodes: int, n_routes: int) -> dict:
    return {key: np.zeros((T, n), np.float64) for key, n in (
        ("count", n_nodes), ("delay_count", n_nodes), ("delay_sum", n_nodes),
        ("h_sum", n_nodes), ("route_count", n_routes),
        ("route_delay_count", n_routes), ("route_delay_sum", n_routes),
        ("obs_count", n_nodes), ("obs_delay_sum", n_nodes),
        ("route_obs_count", n_routes), ("route_obs_delay_sum", n_routes),
        ("rev_count", n_nodes), ("rev_step_sum", n_nodes), ("rev_abs_sum", n_nodes))}


def add_observed(g: dict, rows, nodes: dict, routes: dict, midnight: int) -> int:
    """Rows: t_known, stop_id, route_key, observed_delay (t_arr - sched_arr).
    Binned by t_known - the moment the outcome became available - never by
    the arrival time. Origin stops and |delay| > OBS_CAP_S are excluded."""
    kept = []
    for t_known, sid, rk, dev in rows:
        node, route = nodes.get(sid), routes.get(rk)
        if node is None or route is None or t_known is None or dev is None:
            continue
        b = int((t_known - midnight) // BIN_S)
        if abs(dev) <= OBS_CAP_S and 0 <= b < T:
            kept.append((b, node, route, dev))
    if not kept:
        return 0
    a = np.asarray(kept, np.float64)
    b, node, route = a[:, :3].astype(np.int64).T
    np.add.at(g["obs_count"], (b, node), 1)
    np.add.at(g["obs_delay_sum"], (b, node), a[:, 3])
    np.add.at(g["route_obs_count"], (b, route), 1)
    np.add.at(g["route_obs_delay_sum"], (b, route), a[:, 3])
    return len(kept)


def observed_rows(date: str, lo: int, hi: int):
    """(known, stop_id, route_key, schedule deviation) for non-origin visits
    confirmed inside [lo, hi) - the grid channel. Thin wrapper over
    confirmed_visits(), which tripfeat.py also consumes per trip."""
    return [(known, sid, rk, arr - sched_arr)
            for known, trip, seq, sid, rk, arr, dep, sched_arr, sched_dep in confirmed_visits(date, lo, hi)
            if seq > 1]


def confirmed_visits(date: str, lo: int, hi: int):
    """Replay features, independent of retrospective observed/label tables.
    Yields (known, trip_id, seq, stop_id, route_key, t_arr, t_dep,
    sched_arr_abs, sched_dep_abs) for every visit confirmed inside [lo, hi).

    Include the previous service day: its final GPS fix may not become
    available until this day's first collector cycle. Release times are
    strictly before hi, so appending future cycles cannot change past bins.
    Short reads release the archive WAL between chunks, as in build().
    """
    start_day = lo - 86400
    cx = sqlite3.connect(f"file:{COLLECTOR_DB}?mode=ro", uri=True, timeout=30)
    gx = sqlite3.connect(f"file:{GTFS_DB}?mode=ro", uri=True)
    try:
        cycles = np.array([t for t, in cx.execute("""
            SELECT DISTINCT obs_ts FROM poll_log WHERE obs_ts >= ? AND obs_ts < ?
            ORDER BY obs_ts""", (start_day, hi))], dtype=np.int64)
        latest = cx.execute("SELECT MAX(obs_ts) FROM poll_log").fetchone()[0] or 0
        monitor_live = time.time() - latest < STALE_S
        states, stops_cache, route_cache, result = {}, {}, {}, []
        current_day = None
        for start in range(start_day, hi, 900):
            cursor_ts, cursor_id = start, 0
            while True:
                rows = cx.execute("""
                    SELECT rowid, obs_ts, trip_id, lat, lon
                    FROM vpos INDEXED BY ix_vpos_ts
                    WHERE obs_ts >= ? AND obs_ts < ?
                      AND (obs_ts > ? OR (obs_ts = ? AND rowid > ?))
                      AND trip_id != '' AND lat IS NOT NULL AND lon IS NOT NULL
                    ORDER BY obs_ts, rowid LIMIT ?""",
                    (start, min(start + 900, hi), cursor_ts, cursor_ts, cursor_id, CHUNK)).fetchall()
                if not rows:
                    break
                cursor_id, cursor_ts = rows[-1][:2]
                for _, ots, trip, lat, lon in rows:
                    i = int(np.searchsorted(cycles, ots, side="right"))
                    if i == len(cycles):
                        continue  # unknown commit time: do not guess ots + 60
                    available = int(cycles[i])
                    day = _service_date(ots)
                    if day != current_day:
                        states.clear(); stops_cache.clear(); route_cache.clear()
                        current_day = day
                    if trip not in stops_cache:
                        stops_cache[trip] = _trip_stops(gx, trip)
                        r = gx.execute("SELECT route_id FROM trips WHERE trip_id=?", (trip,)).fetchone()
                        route_cache[trip] = r[0].split("-", 1)[0].upper() if r else ""
                    stops = stops_cache[trip]
                    if not stops:
                        continue
                    if trip not in states:
                        states[trip] = CausalTripReplay(stops)
                    for seq, sid, arr, dep, _, sched, sched_dep, known, _ in states[trip].push(
                            ots, lat, lon, available):
                        if lo <= known < hi:
                            mid_ = _midnight_epoch(day)
                            result.append((known, trip, seq, sid, route_cache[trip],
                                           arr, dep, mid_ + sched, mid_ + sched_dep))
                if monitor_live:
                    last = cx.execute("SELECT MAX(obs_ts) FROM poll_log").fetchone()[0] or 0
                    if time.time() - last >= STALE_S:
                        raise RuntimeError("Collector is stale; stopping GPS replay to avoid contention.")
                time.sleep(0.05)
        return result
    finally:
        cx.close(); gx.close()


def add_rows(g: dict, rows, nodes: dict, routes: dict, midnight: int, state: dict | None = None) -> int:
    """Rows: obs_ts, route_id, stop_id, stop_seq, pred_arrival, delay[, trip_id].

    Missing delay contributes to activity/horizon but not to the delay mean.
    All inclusion rules use fields already known at obs_ts. With a trip_id and
    a `state` dict (previous prediction per trip/stop, carried across chunks
    in issue order) the revision step of each row is aggregated too - the
    archive stores a row only when a prediction changes, so every row with a
    predecessor is one revision.
    """
    kept = []
    for row in rows:
        ots, rid, sid, seq, pred, delay = row[:6]
        trip = row[6] if len(row) > 6 else None
        step = None
        if state is not None and trip is not None and pred is not None:
            prev = state.get((trip, seq))
            if prev is not None:
                step = pred - prev
            state[(trip, seq)] = pred
        node, route = nodes.get(sid), routes.get(rid.split("-", 1)[0].upper())
        if node is None or route is None or seq <= 1 or pred is None:
            continue
        h = pred - ots
        b = (ots - midnight) // BIN_S
        if H_MIN <= h <= H_MAX and 0 <= b < T:
            kept.append((b, node, route, h, delay is not None, delay or 0,
                         step is not None, step or 0))
    if not kept:
        return 0
    a = np.asarray(kept, np.float64)
    b, node, route = a[:, :3].astype(np.int64).T
    valid = a[:, 4].astype(bool)
    has_step = a[:, 6].astype(bool)
    np.add.at(g["rev_count"], (b[has_step], node[has_step]), 1)
    np.add.at(g["rev_step_sum"], (b[has_step], node[has_step]), a[has_step, 7])
    np.add.at(g["rev_abs_sum"], (b[has_step], node[has_step]), np.abs(a[has_step, 7]))
    np.add.at(g["count"], (b, node), 1)
    np.add.at(g["h_sum"], (b, node), a[:, 3])
    np.add.at(g["route_count"], (b, route), 1)
    np.add.at(g["delay_count"], (b[valid], node[valid]), 1)
    np.add.at(g["delay_sum"], (b[valid], node[valid]), a[valid, 5])
    np.add.at(g["route_delay_count"], (b[valid], route[valid]), 1)
    np.add.at(g["route_delay_sum"], (b[valid], route[valid]), a[valid, 5])
    return len(kept)


def finish_grid(g: dict) -> dict:
    return {"count": g["count"].astype(np.float32),
            "delay_count": g["delay_count"].astype(np.float32),
            "delay_mean": (g["delay_sum"] / np.maximum(g["delay_count"], 1)).astype(np.float32),
            "hmean": (g["h_sum"] / np.maximum(g["count"], 1)).astype(np.float32),
            "route_count": g["route_count"].astype(np.float32),
            "route_delay_count": g["route_delay_count"].astype(np.float32),
            "route_delay_mean": (g["route_delay_sum"] /
                                 np.maximum(g["route_delay_count"], 1)).astype(np.float32),
            "obs_count": g["obs_count"].astype(np.float32),
            "obs_delay_mean": (g["obs_delay_sum"] / np.maximum(g["obs_count"], 1)).astype(np.float32),
            "route_obs_count": g["route_obs_count"].astype(np.float32),
            "route_obs_delay_mean": (g["route_obs_delay_sum"] /
                                     np.maximum(g["route_obs_count"], 1)).astype(np.float32),
            "rev_count": g["rev_count"].astype(np.float32),
            "rev_step_mean": (g["rev_step_sum"] / np.maximum(g["rev_count"], 1)).astype(np.float32),
            "rev_abs_mean": (g["rev_abs_sum"] / np.maximum(g["rev_count"], 1)).astype(np.float32)}


def _ids() -> tuple[list, list]:
    return ([n["stop_id"] for n in json.loads((OUT_DIR / "nodes.json").read_text())],
            json.loads((OUT_DIR / "routes.json").read_text()))


def build(date: str) -> Path:
    node_ids, route_ids = _ids()
    nodes = {s: i for i, s in enumerate(node_ids)}
    routes = {r: i for i, r in enumerate(route_ids)}
    g = empty_grid(len(nodes), len(routes))
    rev_state: dict = {}                     # (trip, seq) -> last prediction, in issue order
    trip_col = "trip_id"                     # synthetic test archives may lack it
    mid = _midnight_epoch(date)
    lo = mid + SERVICE_DAY_CUTOVER * 3600
    hi = lo + 86400
    started = time.time()
    scanned = kept = 0
    # Short SELECTs release the read transaction between chunks, so a long
    # build cannot pin the collector's WAL. (obs_ts, rowid) is the cursor.
    cx = sqlite3.connect(f"file:{COLLECTOR_DB}?mode=ro", uri=True, timeout=30)
    if "trip_id" not in {c[1] for c in cx.execute("PRAGMA table_info(stu_rev)")}:
        trip_col = "NULL AS trip_id"
    try:
        latest = cx.execute("SELECT MAX(obs_ts) FROM poll_log").fetchone()[0] or 0
        monitor_live = time.time() - latest < STALE_S
        for start in range(lo, hi, 15 * 60):
            cursor_ts, cursor_id = start, 0
            while True:
                rows = cx.execute(f"""
                    SELECT rowid, obs_ts, route_id, stop_id, stop_seq, pred_arrival, delay, {trip_col}
                    FROM stu_rev INDEXED BY ix_stu_ts
                    WHERE obs_ts >= ? AND obs_ts < ?
                      AND (obs_ts > ? OR (obs_ts = ? AND rowid > ?))
                    ORDER BY obs_ts, rowid LIMIT ?""",
                    (start, min(start + 900, hi), cursor_ts, cursor_ts, cursor_id, CHUNK)).fetchall()
                if not rows:
                    break
                cursor_id, cursor_ts = rows[-1][:2]
                kept += add_rows(g, (r[1:] for r in rows), nodes, routes, mid, rev_state)
                scanned += len(rows)
                if monitor_live:
                    last = cx.execute("SELECT MAX(obs_ts) FROM poll_log").fetchone()[0] or 0
                    if time.time() - last >= STALE_S:
                        raise RuntimeError("Collector is stale; stopping history build to avoid contention.")
                time.sleep(0.05)
            if (start - lo) % 3600 == 0:
                print(f"{date}: {scanned:,} revisions read, {kept:,} history rows", flush=True)
    finally:
        cx.close()
    n_obs = add_observed(g, observed_rows(date, lo, hi), nodes, routes, mid)
    out = OUT_DIR / f"history_{date}.npz"
    tmp = out.with_suffix(".part.npz")
    np.savez_compressed(tmp, **finish_grid(g), feature_version=FEATURE_VERSION,
                        node_ids=node_ids, route_ids=route_ids, date=date,
                        n_raw_rows=scanned, n_history_rows=kept, n_observed_rows=n_obs,
                        availability_policy=AVAILABILITY_POLICY)
    tmp.replace(out)
    print(f"{out.name}: {kept:,} feed rows, {n_obs:,} observed rows, {time.time()-started:.0f}s", flush=True)
    return out


def load(days: list[str], n_nodes: int, n_routes: int) -> dict:
    """Fail closed: never fall back to outcome-selected residual samples."""
    node_ids, route_ids = _ids()
    if (len(node_ids), len(route_ids)) != (n_nodes, n_routes):
        raise ValueError("History node/route dimensions do not match the model.")
    parts = {k: [] for k in FIELDS}
    for date in days:
        path = OUT_DIR / f"history_{date}.npz"
        if not path.exists():
            raise FileNotFoundError(f"Missing {path.name}; run python aim2/history.py --all first.")
        with np.load(path, allow_pickle=False) as z:
            if (str(z["feature_version"]) != FEATURE_VERSION or str(z["date"]) != date
                    or not np.array_equal(z["node_ids"], node_ids)
                    or not np.array_equal(z["route_ids"], route_ids)):
                raise ValueError(f"Stale/incompatible history cache: {path}; rebuild it.")
            for k in FIELDS:
                arr = z[k]
                expected = (T, n_routes if k.startswith("route_") else n_nodes)
                if arr.shape != expected:
                    raise ValueError(f"Invalid {k} shape in {path}: {arr.shape} != {expected}")
                parts[k].append(arr)
    return {**{k: np.stack(v) for k, v in parts.items()}, "T": T}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--date", action="append")
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    dates = (sorted(p.stem.split("_")[1] for p in OUT_DIR.glob("residuals_*.npz"))
             if args.all else args.date or [])
    if not dates:
        ap.error("choose --date YYYY-MM-DD or --all")
    for date in dates:
        build(date)

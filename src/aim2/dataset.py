"""
aim2/dataset.py - the per-sample residual dataset behind Aim 2.

    python aim2/dataset.py --date 2026-08-19            # one service day
    python aim2/dataset.py --all                        # every reconstructed day

One sample per prediction revision whose stop visit was geofence-observed:

    y = t_arr - pred_arrival        residual of the operator's prediction (s)
    h = pred_arrival - obs_ts       horizon the prediction was issued at (s)

with the stop node, route, issue time, stop sequence, the operator's own delay
field and the predicted deviation from the timetable. Bus routes only (GTFS
route_type 3), origin stops excluded (the departure process is different -
see rtdata.origin_departure_stats), |y| capped at one hour.

The archive is read one service day at a time in obs_ts order (ix_stu_ts, so
the scan is sequential) and joined to arrivals.db in memory. The scan is
throttled and pauses whenever the collector's poll_log goes stale: a full
archive scan in the daytime starved the collector twice on 2 Sep 2026.

Output: data/aim2/residuals_<date>.npz, data/aim2/nodes.json, routes.json.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import sqlite3
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rtdata import ARRIVALS_DB, COLLECTOR_DB, AIM2_DIR  # noqa: E402
from router import GTFS_DB                            # noqa: E402
from reconstruct import _midnight_epoch, SERVICE_DAY_CUTOVER, PKG_DIR  # noqa: E402

# data/aim2 beside the archive (SMAC_AIM2_DIR overrides); on a machine without the archive
# the tier-2 bundle's copy under src/.cache/tier1/aim2, so live.py finds the served model.
OUT_DIR = AIM2_DIR
H_MIN, H_MAX = 30, 3600
Y_CAP = 3600
CHUNK = 200_000
STALE_S = 150            # pause when the collector has not logged a poll for this long


def bus_route_keys() -> set[str]:
    """Route short-name keys that are buses (route_type 3) in the newest package."""
    keys = set()
    for zpath in sorted(PKG_DIR.glob("SEQ_GTFS_*.zip"), reverse=True)[:1]:
        with zipfile.ZipFile(zpath).open("routes.txt") as f:
            for r in csv.DictReader(io.TextIOWrapper(f, "utf-8-sig")):
                if r["route_type"].strip() == "3":
                    keys.add(r["route_id"].strip().split("-", 1)[0].upper())
    return keys


def node_index() -> tuple[dict[str, int], list]:
    """Every stop served by a bus trip in the index, ordered by stop_id."""
    p = OUT_DIR / "nodes.json"
    if p.exists():
        nodes = json.loads(p.read_text())
        return {n["stop_id"]: i for i, n in enumerate(nodes)}, nodes
    bus = bus_route_keys()
    gx = sqlite3.connect(f"file:{GTFS_DB}?mode=ro", uri=True)
    bus_trips = {t for t, rid in gx.execute("SELECT trip_id, route_id FROM trips")
                 if rid.split("-", 1)[0].upper() in bus}
    stop_ids = set()
    for t, s in gx.execute("SELECT DISTINCT trip_id, stop_id FROM stop_times"):
        if t in bus_trips:
            stop_ids.add(s)
    coords = dict(((sid, (name, lat, lon)) for sid, name, lat, lon in
                   gx.execute("SELECT stop_id, name, lat, lon FROM stops")))
    gx.close()
    nodes = [{"stop_id": s, "name": coords[s][0], "lat": coords[s][1], "lon": coords[s][2]}
             for s in sorted(stop_ids, key=lambda x: (len(x), x)) if s in coords]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(nodes))
    return {n["stop_id"]: i for i, n in enumerate(nodes)}, nodes


def route_index(bus: set[str]) -> dict[str, int]:
    p = OUT_DIR / "routes.json"
    if p.exists():
        return {r: i for i, r in enumerate(json.loads(p.read_text()))}
    routes = sorted(bus)
    p.write_text(json.dumps(routes))
    return {r: i for i, r in enumerate(routes)}


def _collector_fresh(cx_poll) -> bool:
    last = cx_poll.execute("SELECT MAX(obs_ts) FROM poll_log").fetchone()[0] or 0
    return time.time() - last < STALE_S


def _observed_for(ob, dates: list[str]) -> dict:
    d = {}
    for date in dates:
        for trip, seq, t_arr, sched in ob.execute(
                "SELECT trip_id, seq, t_arr, sched_arr FROM observed WHERE service_date = ? AND seq > 1",
                (date,)):
            d[(date.replace("-", ""), trip, seq)] = (t_arr, sched)
    return d


def _shift(date: str, days: int) -> str:
    import datetime as dt
    d = dt.date.fromisoformat(date) + dt.timedelta(days=days)
    return d.isoformat()


def extract(date: str, nodes: dict[str, int], routes: dict[str, int], bus: set[str]) -> Path:
    t0 = time.time()
    out = OUT_DIR / f"residuals_{date}.npz"
    mid = _midnight_epoch(date)
    lo = mid + SERVICE_DAY_CUTOVER * 3600
    hi = lo + 24 * 3600
    ob = sqlite3.connect(f"file:{ARRIVALS_DB}?mode=ro", uri=True, timeout=30)
    observed = _observed_for(ob, [_shift(date, -1), date, _shift(date, 1)])
    ob.close()
    if not observed:
        print(f"{date}: no observed arrivals - reconstruct first"); return out
    arc = sqlite3.connect(f"file:{COLLECTOR_DB}?mode=ro", uri=True, timeout=30)
    poll = sqlite3.connect(f"file:{COLLECTOR_DB}?mode=ro", uri=True, timeout=30)
    cur = arc.execute("""
        SELECT obs_ts, trip_id, route_id, start_date, stop_id, stop_seq, pred_arrival, delay
        FROM stu_rev INDEXED BY ix_stu_ts
        WHERE obs_ts >= ? AND obs_ts < ?""", (lo, hi))
    cols = {k: [] for k in ("node", "route", "obs_ts", "h", "y", "seq", "delay", "sched_dev")}
    n_rows = n_chunks = 0
    while True:
        chunk = cur.fetchmany(CHUNK)
        if not chunk:
            break
        n_rows += len(chunk); n_chunks += 1
        for ots, trip, rid, sd, sid, seq, pred, delay in chunk:
            rk = rid.split("-", 1)[0].upper()
            if rk not in bus or seq <= 1:
                continue
            hit = observed.get((sd, trip, seq))
            if hit is None:
                continue
            node = nodes.get(sid)
            if node is None:
                continue
            h = pred - ots
            if not (H_MIN <= h <= H_MAX):
                continue
            y = hit[0] - pred
            if abs(y) > Y_CAP:
                continue
            cols["node"].append(node); cols["route"].append(routes[rk])
            cols["obs_ts"].append(ots); cols["h"].append(h); cols["y"].append(y)
            cols["seq"].append(seq); cols["delay"].append(-99999 if delay is None else delay)
            cols["sched_dev"].append(pred - hit[1])
        # be a polite neighbour to the live collector
        time.sleep(0.15)
        if n_chunks % 5 == 0:
            while not _collector_fresh(poll):
                print(f"  collector stale - pausing ({date}, {n_rows/1e6:.1f}M rows in)", flush=True)
                time.sleep(20)
    arc.close(); poll.close()
    n = len(cols["y"])
    np.savez_compressed(out,
                        node=np.asarray(cols["node"], np.int32), route=np.asarray(cols["route"], np.int16),
                        obs_ts=np.asarray(cols["obs_ts"], np.int64), h=np.asarray(cols["h"], np.int32),
                        y=np.asarray(cols["y"], np.float32), seq=np.asarray(cols["seq"], np.int16),
                        delay=np.asarray(cols["delay"], np.int32), sched_dev=np.asarray(cols["sched_dev"], np.int32))
    print(f"{date}: {n_rows:,} revisions scanned -> {n:,} bus residual samples "
          f"({time.time()-t0:.0f}s) -> {out.name}", flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--date", action="append")
    ap.add_argument("--all", action="store_true", help="every day present in arrivals.db")
    args = ap.parse_args()
    bus = bus_route_keys()
    nodes, _ = node_index()
    routes = route_index(bus)
    print(f"bus routes {len(bus)}, bus stop nodes {len(nodes)}")
    dates = args.date or []
    if args.all:
        ob = sqlite3.connect(f"file:{ARRIVALS_DB}?mode=ro", uri=True)
        dates = [d for d, in ob.execute("SELECT DISTINCT service_date FROM observed ORDER BY 1")]
    for d in dates:
        if (OUT_DIR / f"residuals_{d}.npz").exists() and args.all:
            continue
        extract(d, nodes, routes, bus)

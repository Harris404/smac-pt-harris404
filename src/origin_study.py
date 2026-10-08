"""
origin_study.py - two questions about a route's first stop, answered from the archive.

    python origin_study.py --date 2026-09-01 [--date ...]

1. PUBLICATION LEAD. How long before its scheduled origin departure does a
   trip first appear in the feed? Measured three ways per trip: first
   departure-only StopTimeUpdate (stu_dep, collected since 2 Sep 2026 - the
   true first appearance), first arrival-time StopTimeUpdate (stu_rev, what
   the archive saw before that), and first VehiclePosition carrying the trip
   (vehicle assigned). Before 2 Sep the stu_rev number is biased late.

2. DOES THE ORIGIN PREDICTION MOVE BEFORE DEPARTURE? Per trip with
   departure-only rows: revisions before scheduled departure, the share whose
   first prediction equals the timetable to the second (echo), and the error
   of the last pre-departure prediction against the geofence-observed
   departure. The working hypothesis - it is the timetable restated - either
   survives or not.
"""
from __future__ import annotations

import argparse
import sqlite3
import time
from datetime import datetime

import numpy as np

from rtdata import ARRIVALS_DB, COLLECTOR_DB
from router import GTFS_DB
from smac import BRISBANE_TZ


def _midnight(date: str) -> int:
    return int(datetime(int(date[:4]), int(date[5:7]), int(date[8:]), tzinfo=BRISBANE_TZ).timestamp())


def _first_seen(cx, table, ts_col, lo, hi, date_compact) -> dict[str, int]:
    """trip_id -> first obs_ts, streamed (a GROUP BY over a day dies on this archive)."""
    out: dict[str, int] = {}
    idx = {"stu_rev": "ix_stu_ts", "stu_dep": "ix_dep_ts", "vpos": "ix_vpos_ts"}[table]
    where = "AND start_date = ?" if table != "vpos" else ""
    args = (lo, hi, date_compact) if where else (lo, hi)
    cur = cx.execute(f"SELECT trip_id, {ts_col} FROM {table} INDEXED BY {idx} "
                     f"WHERE {ts_col} BETWEEN ? AND ? {where}", args)
    while True:
        chunk = cur.fetchmany(500_000)
        if not chunk:
            break
        for tid, ts in chunk:
            if tid and (tid not in out or ts < out[tid]):
                out[tid] = ts
    return out


def _q(vals, p):
    return float(np.percentile(vals, p)) if len(vals) else float("nan")


def study(date: str, route: str = "") -> None:
    t0 = time.time()
    mid = _midnight(date)
    lo, hi = mid - 3 * 3600, mid + 28 * 3600
    compact = date.replace("-", "")
    gx = sqlite3.connect(f"file:{GTFS_DB}?mode=ro", uri=True)
    origin_dep = {t: d for t, d in gx.execute("SELECT trip_id, dep_s FROM stop_times WHERE seq = 1")}
    gx.close()
    cx = sqlite3.connect(f"file:{COLLECTOR_DB}?mode=ro", uri=True, timeout=30)
    print(f"\n=== {date} ===")
    seen = {}
    for table, col in (("stu_dep", "obs_ts"), ("stu_rev", "obs_ts"), ("vpos", "obs_ts")):
        try:
            seen[table] = _first_seen(cx, table, col, lo, hi, compact)
        except sqlite3.OperationalError as exc:
            seen[table] = {}
            print(f"  {table}: unavailable ({exc})")
    print(f"  trips first seen - stu_dep {len(seen['stu_dep']):,}, stu_rev {len(seen['stu_rev']):,}, "
          f"vpos {len(seen['vpos']):,}  ({time.time()-t0:.0f}s)")

    print("[1] publication lead = scheduled origin departure - first appearance (minutes)")
    for table in ("stu_dep", "stu_rev", "vpos"):
        leads = [(mid + origin_dep[t] - ts) / 60 for t, ts in seen[table].items()
                 if t in origin_dep and -30 <= (mid + origin_dep[t] - ts) / 60 <= 600]
        if not leads:
            continue
        a = np.asarray(leads)
        print(f"  {table:8} n={len(a):6,}  p10={_q(a,10):6.1f}  p50={_q(a,50):6.1f}  p90={_q(a,90):6.1f}"
              f"   published before departure: {100*(a>0).mean():.1f}%   >=10 min before: {100*(a>=10).mean():.1f}%")
        if table in ("stu_dep", "stu_rev"):        # by operator (trip_id suffix), the collector's 60-min horizon caps the lead
            by_op: dict[str, list] = {}
            for t, ts in seen[table].items():
                if t in origin_dep:
                    lead = (mid + origin_dep[t] - ts) / 60
                    if -30 <= lead <= 600:
                        op = t.split("-", 1)[1].split(" ")[0] if "-" in t else "UNPLANNED"
                        by_op.setdefault(op, []).append(lead)
            for op, ls in sorted(by_op.items(), key=lambda kv: -len(kv[1]))[:9]:
                a2 = np.asarray(ls)
                print(f"      {op:10} n={len(a2):6,}  p10={_q(a2,10):6.1f}  p50={_q(a2,50):6.1f}  "
                      f"before departure: {100*(a2>0).mean():5.1f}%   >=10 min: {100*(a2>=10).mean():5.1f}%")

    if route:   # one route, by origin stop: tight turnarounds publish late
        gx = sqlite3.connect(f"file:{GTFS_DB}?mode=ro", uri=True)
        origin_stop = {t: (sid, nm) for t, sid, nm in gx.execute(
            """SELECT st.trip_id, st.stop_id, s.name FROM stop_times st
               JOIN trips t ON t.trip_id = st.trip_id JOIN stops s ON s.stop_id = st.stop_id
               WHERE st.seq = 1 AND upper(substr(t.route_id, 1, instr(t.route_id||'-', '-')-1)) = ?""", (route.upper(),))}
        gx.close()
        by_stop: dict[tuple, list] = {}
        for t, ts in seen["stu_rev"].items():
            if t in origin_stop and t in origin_dep:
                lead = (mid + origin_dep[t] - ts) / 60
                if -30 <= lead <= 600:
                    by_stop.setdefault(origin_stop[t], []).append(lead)
        print(f"[1b] route {route.upper()} publication lead by origin stop")
        for (sid, nm), ls in sorted(by_stop.items(), key=lambda kv: -len(kv[1])):
            a2 = np.asarray(ls)
            print(f"      {sid:8} {nm:32} n={len(a2):4}  p10={_q(a2,10):6.1f}  p50={_q(a2,50):6.1f}  "
                  f"p90={_q(a2,90):6.1f}   >=10 min: {100*(a2>=10).mean():5.1f}%")
    print("[2] origin prediction before departure (departure-only rows, stu_dep)")
    try:
        rows = cx.execute("""SELECT trip_id, obs_ts, pred_departure FROM stu_dep INDEXED BY ix_dep_ts
                             WHERE obs_ts BETWEEN ? AND ? AND start_date = ? AND stop_seq = 1
                             ORDER BY trip_id, obs_ts""", (lo, hi, compact)).fetchall()
    except sqlite3.OperationalError:
        rows = []
    cx.close()
    if not rows:
        print("  no departure-only rows for this date (collected since 2 Sep 2026)")
        return
    ob = sqlite3.connect(f"file:{ARRIVALS_DB}?mode=ro", uri=True)
    observed = {t: td for t, td in ob.execute(
        "SELECT trip_id, t_dep FROM observed WHERE service_date = ? AND seq = 1 AND t_dep IS NOT NULL", (date,))}
    ob.close()
    per: dict[str, list] = {}
    for t, ts, pred in rows:
        per.setdefault(t, []).append((ts, pred))
    revs, echo, last_err, moved = [], 0, [], 0
    n = 0
    for t, series in per.items():
        if t not in origin_dep:
            continue
        sched = mid + origin_dep[t]
        pre = [(ts, p) for ts, p in series if ts <= sched]
        if not pre:
            continue
        n += 1
        revs.append(len(pre) - 1)
        echo += pre[0][1] == sched
        moved += any(p != pre[0][1] for _, p in pre)
        if t in observed:
            last_err.append(observed[t] - pre[-1][1])
    if not n:
        print("  no trips with pre-departure rows")
        return
    r = np.asarray(revs)
    print(f"  trips with pre-departure origin rows: {n:,}")
    print(f"  first prediction equals timetable to the second (echo): {100*echo/n:.1f}%")
    print(f"  prediction changed at least once before departure: {100*moved/n:.1f}%   "
          f"revisions per trip p50={_q(r,50):.0f} p90={_q(r,90):.0f} mean={r.mean():.2f}")
    if last_err:
        e = np.asarray(last_err)
        print(f"  observed departure - last pre-departure prediction (s): n={len(e):,} "
              f"p10={_q(e,10):.0f} p50={_q(e,50):.0f} p90={_q(e,90):.0f}  |err|<=60s: {100*(np.abs(e)<=60).mean():.1f}%")
    print(f"  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--date", action="append", required=True, help="service date YYYY-MM-DD")
    ap.add_argument("--route", default="", help="also break the lead down by this route's origin stops")
    args = ap.parse_args()
    for d in args.date:
        study(d, args.route)

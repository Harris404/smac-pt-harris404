#!/usr/bin/env python3
"""
ghost_study.py - the ghost-bus base rate: how often a live prediction is never
followed by an observed arrival, and what the agent should quote as ghost_risk.

    python ghost_study.py --build [--days 14]     # writes the ghost tables into rt_stats.db
    python ghost_study.py --report

Definition (per prediction revision in the archive, bus routes, non-origin stops,
regular trips only - schedule_relationship SCHEDULED, so ADDED/REPLACEMENT trips
that the GTFS cannot match are not counted as ghosts):
  ghost      = the (service date, trip, stop) pair the prediction referred to never
               produced a geofence-confirmed arrival (arrivals.db, +-1 day)
  tracked    = at the moment the prediction was issued, the collector had already
               seen a vehicle position for that trip (VehiclePositions)
  strata     = route x day type x time band x horizon band x tracked, with the same
               fallback levels as the residual quantiles (route+hband+tracked,
               route+tracked, network+tracked)
Routes whose predictions are unobserved more than half the time are marked
unverifiable (reconstruction blind spot: their positions do not map onto the
stop geofences) and are excluded from the strata rather than quoted as ghosts.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rtdata import COLLECTOR_DB, STATS_DB, ARRIVALS_DB, band_for, _horizon_band, MIN_STRATUM_N   # noqa: E402
from reconstruct import _midnight_epoch, SERVICE_DAY_CUTOVER                                     # noqa: E402
from aim2.dataset import bus_route_keys, CHUNK                                                   # noqa: E402

UNVERIFIABLE_SHARE = 0.5
H_MIN, H_MAX = 30, 3600
SCHEMA = """
CREATE TABLE IF NOT EXISTS ghost(level INT, rk TEXT, dow TEXT, band TEXT, hband TEXT, tracked INT,
                                 n INT, ghosts INT, PRIMARY KEY(level, rk, dow, band, hband, tracked));
CREATE TABLE IF NOT EXISTS ghost_routes(rk TEXT PRIMARY KEY, n INT, unobserved INT, share REAL, verifiable INT);
"""


def _day_range(days: int) -> list[str]:
    end = date.today() - timedelta(days=2)                      # leave the stream two days to settle
    return [(end - timedelta(days=i)).isoformat() for i in range(days - 1, -1, -1)]


def scan_day(day: str, bus: set, counts: dict, per_route: dict, verbose=True) -> int:
    mid = _midnight_epoch(day); lo = mid + SERVICE_DAY_CUTOVER * 3600; hi = lo + 86400
    ob = sqlite3.connect(f"file:{ARRIVALS_DB}?mode=ro", uri=True, timeout=30)
    observed = set()
    for d in (date.fromisoformat(day) + timedelta(days=k) for k in (-1, 0, 1)):
        observed.update((d.isoformat().replace("-", ""), t, s) for t, s in
                        ob.execute("SELECT trip_id, seq FROM observed WHERE service_date = ? AND seq > 1", (d.isoformat(),)))
    ob.close()
    cx = sqlite3.connect(f"file:{COLLECTOR_DB}?mode=ro", uri=True, timeout=30)
    first_fix = dict(cx.execute("""SELECT trip_id, MIN(obs_ts) FROM vpos INDEXED BY ix_vpos_ts
                                   WHERE obs_ts >= ? AND obs_ts < ? AND trip_id != '' GROUP BY trip_id""", (lo - 3 * 3600, hi)))
    n = 0; cursor_ts, cursor_id = lo, 0; t0 = time.time()
    while True:
        rows = cx.execute("""SELECT rowid, obs_ts, trip_id, route_id, start_date, stop_seq, pred_arrival, sched_rel
                             FROM stu_rev INDEXED BY ix_stu_ts WHERE obs_ts >= ? AND obs_ts < ?
                             AND (obs_ts > ? OR (obs_ts = ? AND rowid > ?)) ORDER BY obs_ts, rowid LIMIT ?""",
                          (lo, hi, cursor_ts, cursor_ts, cursor_id, CHUNK)).fetchall()
        if not rows:
            break
        cursor_id, cursor_ts = rows[-1][0], rows[-1][1]
        for _, ots, trip, rid, sd, seq, pred, rel in rows:
            rk = rid.split("-", 1)[0].upper()
            if rk not in bus or seq is None or seq <= 1 or rel != 0:
                continue
            h = pred - ots
            if not (H_MIN <= h <= H_MAX):
                continue
            ghost = (sd, trip, seq) not in observed
            ff = first_fix.get(trip)
            tracked = 1 if (ff is not None and ff <= ots) else 0
            dow, band = band_for(pred); hb = _horizon_band(h)
            c = counts[(rk, dow, band, hb, tracked)]; c[0] += 1; c[1] += ghost
            r = per_route[rk]; r[0] += 1; r[1] += ghost
            n += 1
        time.sleep(0.02)
    cx.close()
    if verbose:
        print(f"  {day}: {n:,} revisions ({time.time()-t0:.0f}s)", flush=True)
    return n


def build(days: int = 14, verbose: bool = True) -> dict:
    t0 = time.time(); bus = bus_route_keys()
    counts = defaultdict(lambda: [0, 0]); per_route = defaultdict(lambda: [0, 0])
    day_list = _day_range(days); total = 0
    for day in day_list:
        total += scan_day(day, bus, counts, per_route, verbose)
    verifiable = {rk: (n, g, g / n, int(g / n <= UNVERIFIABLE_SHARE)) for rk, (n, g) in per_route.items() if n}
    # aggregate levels from the finest strata, excluding unverifiable routes
    agg = defaultdict(lambda: [0, 0])
    for (rk, dow, band, hb, tr), (n, g) in counts.items():
        if not verifiable.get(rk, (0, 0, 1.0, 0))[3]:
            continue
        for key in ((3, rk, dow, band, hb, tr), (2, rk, "", "", hb, tr), (1, rk, "", "", "", tr), (0, "", "", "", "", tr)):
            a = agg[key]; a[0] += n; a[1] += g
    cx = sqlite3.connect(STATS_DB, timeout=60)
    cx.executescript(SCHEMA)
    cx.execute("DELETE FROM ghost"); cx.execute("DELETE FROM ghost_routes")
    cx.executemany("INSERT INTO ghost VALUES(?,?,?,?,?,?,?,?)", [(*k, v[0], v[1]) for k, v in agg.items()])
    cx.executemany("INSERT INTO ghost_routes VALUES(?,?,?,?,?)", [(rk, n, g, s, ok) for rk, (n, g, s, ok) in verifiable.items()])
    cx.execute("CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT)")
    cx.execute("INSERT OR REPLACE INTO meta VALUES('ghost_built_at', ?)", (time.strftime("%Y-%m-%dT%H:%M:%S"),))
    cx.execute("INSERT OR REPLACE INTO meta VALUES('ghost_days', ?)", (json.dumps(day_list),))
    cx.commit(); cx.close()
    net = {tr: agg[(0, "", "", "", "", tr)] for tr in (0, 1)}
    summary = {"days": day_list, "revisions": total, "routes": len(verifiable),
               "unverifiable_routes": sorted(rk for rk, v in verifiable.items() if not v[3]),
               "network_ghost_share": {("tracked" if tr else "untracked"): (v[1] / v[0] if v[0] else None) for tr, v in net.items()},
               "elapsed_s": round(time.time() - t0)}
    if verbose:
        print(json.dumps(summary, indent=1))
    return summary


def report():
    cx = sqlite3.connect(f"file:{STATS_DB}?mode=ro", uri=True)
    print("built:", cx.execute("SELECT value FROM meta WHERE key='ghost_built_at'").fetchone())
    print("network, by tracked:", cx.execute("SELECT tracked, n, ghosts, ROUND(1.0*ghosts/n, 4) FROM ghost WHERE level=0").fetchall())
    print("network by horizon x tracked (level 2 aggregated):")
    for row in cx.execute("SELECT hband, tracked, SUM(n), ROUND(1.0*SUM(ghosts)/SUM(n), 4) FROM ghost WHERE level=2 GROUP BY hband, tracked ORDER BY hband, tracked"):
        print("  ", row)
    print("worst verifiable routes (level 1, n>=2000):")
    for row in cx.execute("SELECT rk, tracked, n, ROUND(1.0*ghosts/n, 3) s FROM ghost WHERE level=1 AND n >= 2000 ORDER BY s DESC LIMIT 8"):
        print("  ", row)
    print("unverifiable routes:", cx.execute("SELECT COUNT(*) FROM ghost_routes WHERE verifiable=0").fetchone()[0],
          "of", cx.execute("SELECT COUNT(*) FROM ghost_routes").fetchone()[0])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--build", action="store_true"); ap.add_argument("--days", type=int, default=14); ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.build:
        build(a.days)
    if a.report or not a.build:
        report()

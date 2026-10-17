#!/usr/bin/env python3
"""
ghost_study.py - the ghost-bus base rate: what became of the trips behind archived
live predictions, and what the agent should quote as ghost_risk.

    python ghost_study.py --build [--days 14]     # writes the ghost tables into rt_stats.db
    python ghost_study.py --report

Each prediction revision in the archive (bus routes, non-origin stops, regular trips
only - schedule_relationship SCHEDULED, so ADDED/REPLACEMENT trips that the GTFS
cannot match are not counted) is labelled by the outcome of the trip it belonged to,
from seq_rt.db and arrivals.db:
  confirmed   = the trip produced a geofence-confirmed arrival at this stop or any
                later stop (arrivals.db, +-1 day), or any VehiclePositions row at any
                time: the bus ran
  cancelled   = the trip carried schedule_relationship CANCELED in a TripUpdates
                revision (stu_rev / stu_dep; the collector stores the trip-level
                relationship on every stop row, and a cancelled trip usually
                publishes no stop rows at all, so this count is a floor)
  vanished    = the trip's updates stopped more than VANISH_GRACE_S before the time
                this revision predicted for this stop, and no position ever appeared
  unconfirmed = updates persisted to (or past) the predicted time, never a position,
                never a geofence arrival: the archive cannot tell whether it ran
Outcomes are exclusive, decided in that order. Two derived shares are quoted:
  no_show_share     = (cancelled + vanished) / n       the buses that did not come
  unconfirmed_share = unconfirmed / n                   the buses nobody can vouch for
The older `ghosts` column (this exact stop never geofence-confirmed) is kept so an
agent reading an older rt_stats.db keeps its `share`; it overstates no-shows wherever
the vehicle sent no GPS, which is exactly the untracked case.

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
CANCELED = 3                 # GTFS-RT TripDescriptor.ScheduleRelationship
VANISH_GRACE_S = 90          # updates may stop this long before the predicted time and still count as persisting
OUTCOMES = ("confirmed", "cancelled", "vanished", "unconfirmed")
# counts per stratum: [n, ghosts, confirmed, cancelled, vanished, unconfirmed]
N_COUNTS = 2 + len(OUTCOMES)
SCHEMA = """
CREATE TABLE IF NOT EXISTS ghost(level INT, rk TEXT, dow TEXT, band TEXT, hband TEXT, tracked INT,
                                 n INT, ghosts INT, confirmed INT, cancelled INT, vanished INT, unconfirmed INT,
                                 PRIMARY KEY(level, rk, dow, band, hband, tracked));
CREATE TABLE IF NOT EXISTS ghost_routes(rk TEXT PRIMARY KEY, n INT, unobserved INT, share REAL, verifiable INT);
"""


def _day_range(days: int) -> list[str]:
    end = date.today() - timedelta(days=2)                      # leave the stream two days to settle
    return [(end - timedelta(days=i)).isoformat() for i in range(days - 1, -1, -1)]


def _trip_facts(cx: sqlite3.Connection, lo: int, hi: int) -> tuple[dict, set, dict, set]:
    """Per-trip facts for one service day's window: first vehicle fix (tracked split),
    trips with any position at all, last TripUpdates revision per (trip, start_date),
    and trips that carried CANCELED."""
    first_fix = dict(cx.execute("""SELECT trip_id, MIN(obs_ts) FROM vpos INDEXED BY ix_vpos_ts
                                   WHERE obs_ts >= ? AND obs_ts < ? AND trip_id != '' GROUP BY trip_id""", (lo - 3 * 3600, hi)))
    any_fix = {t for (t,) in cx.execute("""SELECT DISTINCT trip_id FROM vpos INDEXED BY ix_vpos_ts
                                           WHERE obs_ts >= ? AND obs_ts < ? AND trip_id != ''""", (lo - 3 * 3600, hi + 3 * 3600))}
    last_upd = {}
    for t, sd, m in cx.execute("""SELECT trip_id, start_date, MAX(obs_ts) FROM stu_rev INDEXED BY ix_stu_ts
                                  WHERE obs_ts >= ? AND obs_ts < ? GROUP BY trip_id, start_date""", (lo, hi + 3 * 3600)):
        last_upd[(t, sd)] = m
    for t, sd, m in cx.execute("""SELECT trip_id, start_date, MAX(obs_ts) FROM stu_dep INDEXED BY ix_dep_ts
                                  WHERE obs_ts >= ? AND obs_ts < ? GROUP BY trip_id, start_date""", (lo, hi + 3 * 3600)):
        if m > last_upd.get((t, sd), 0):
            last_upd[(t, sd)] = m
    cancelled = set()
    for table, ix in (("stu_rev", "ix_stu_ts"), ("stu_dep", "ix_dep_ts")):
        cancelled.update(cx.execute(f"""SELECT DISTINCT trip_id, start_date FROM {table} INDEXED BY {ix}
                                        WHERE obs_ts >= ? AND obs_ts < ? AND sched_rel = ?""",
                                    (lo - 3 * 3600, hi + 3 * 3600, CANCELED)).fetchall())
    return first_fix, any_fix, last_upd, cancelled


def scan_day(day: str, bus: set, counts: dict, per_route: dict, verbose=True) -> int:
    mid = _midnight_epoch(day); lo = mid + SERVICE_DAY_CUTOVER * 3600; hi = lo + 86400
    ob = sqlite3.connect(f"file:{ARRIVALS_DB}?mode=ro", uri=True, timeout=30)
    observed = set(); max_seq = {}
    for d in (date.fromisoformat(day) + timedelta(days=k) for k in (-1, 0, 1)):
        sd = d.isoformat().replace("-", "")
        for t, s in ob.execute("SELECT trip_id, seq FROM observed WHERE service_date = ? AND seq > 1", (d.isoformat(),)):
            observed.add((sd, t, s))
            if s > max_seq.get((sd, t), 0):
                max_seq[(sd, t)] = s
    ob.close()
    cx = sqlite3.connect(f"file:{COLLECTOR_DB}?mode=ro", uri=True, timeout=30)
    t0 = time.time()
    first_fix, any_fix, last_upd, cancelled = _trip_facts(cx, lo, hi)
    if verbose:
        print(f"  {day}: trip facts in {time.time()-t0:.0f}s ({len(last_upd):,} trips with updates, "
              f"{len(any_fix):,} with a position, {len(cancelled):,} cancelled)", flush=True)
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
            if trip in any_fix or max_seq.get((sd, trip), 0) >= seq:
                outcome = 0                                     # confirmed
            elif (trip, sd) in cancelled:
                outcome = 1                                     # cancelled
            elif last_upd.get((trip, sd), ots) < pred - VANISH_GRACE_S:
                outcome = 2                                     # vanished
            else:
                outcome = 3                                     # unconfirmed
            dow, band = band_for(pred); hb = _horizon_band(h)
            c = counts[(rk, dow, band, hb, tracked)]; c[0] += 1; c[1] += ghost; c[2 + outcome] += 1
            r = per_route[rk]; r[0] += 1; r[1] += ghost; r[2 + outcome] += 1
            n += 1
        time.sleep(0.02)
    cx.close()
    if verbose:
        print(f"  {day}: {n:,} revisions ({time.time()-t0:.0f}s)", flush=True)
    return n


def _shares(v: list) -> dict:
    n = v[0]
    return {k: (round(v[2 + i] / n, 4) if n else None) for i, k in enumerate(OUTCOMES)} | {"n": n}


def build(days: int = 14, verbose: bool = True) -> dict:
    t0 = time.time(); bus = bus_route_keys()
    counts = defaultdict(lambda: [0] * N_COUNTS); per_route = defaultdict(lambda: [0] * N_COUNTS)
    day_list = _day_range(days); total = 0
    for day in day_list:
        total += scan_day(day, bus, counts, per_route, verbose)
    verifiable = {rk: (v[0], v[1], v[1] / v[0], int(v[1] / v[0] <= UNVERIFIABLE_SHARE)) for rk, v in per_route.items() if v[0]}
    # aggregate levels from the finest strata, excluding unverifiable routes
    agg = defaultdict(lambda: [0] * N_COUNTS)
    for (rk, dow, band, hb, tr), v in counts.items():
        if not verifiable.get(rk, (0, 0, 1.0, 0))[3]:
            continue
        for key in ((3, rk, dow, band, hb, tr), (2, rk, "", "", hb, tr), (1, rk, "", "", "", tr), (0, "", "", "", "", tr)):
            a = agg[key]
            for i in range(N_COUNTS):
                a[i] += v[i]
    cx = sqlite3.connect(STATS_DB, timeout=60, isolation_level=None)
    cx.execute("BEGIN IMMEDIATE")                                 # one transaction: readers never see a half-built table
    cx.execute("DROP TABLE IF EXISTS ghost")                      # the stats table (rtdata.py --build) is untouched
    for stmt in SCHEMA.strip().split(";\n"):
        if stmt.strip():
            cx.execute(stmt)
    cx.execute("DELETE FROM ghost_routes")
    cx.executemany("INSERT INTO ghost VALUES(?,?,?,?,?,?,?,?,?,?,?,?)", [(*k, *v) for k, v in agg.items()])
    cx.executemany("INSERT INTO ghost_routes VALUES(?,?,?,?,?)", [(rk, n, g, s, ok) for rk, (n, g, s, ok) in verifiable.items()])
    cx.execute("CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT)")
    cx.execute("INSERT OR REPLACE INTO meta VALUES('ghost_built_at', ?)", (time.strftime("%Y-%m-%dT%H:%M:%S"),))
    cx.execute("INSERT OR REPLACE INTO meta VALUES('ghost_days', ?)", (json.dumps(day_list),))
    cx.execute("INSERT OR REPLACE INTO meta VALUES('ghost_outcomes', ?)", (json.dumps(OUTCOMES),))
    cx.commit(); cx.close()
    net = {("tracked" if tr else "untracked"): agg[(0, "", "", "", "", tr)] for tr in (0, 1)}
    summary = {"days": day_list, "revisions": total, "routes": len(verifiable),
               "unverifiable_routes": sorted(rk for rk, v in verifiable.items() if not v[3]),
               "network_ghost_share": {k: (v[1] / v[0] if v[0] else None) for k, v in net.items()},
               "network_outcomes": {k: _shares(v) for k, v in net.items()},
               "elapsed_s": round(time.time() - t0)}
    if verbose:
        print(json.dumps(summary, indent=1))
    return summary


def report():
    cx = sqlite3.connect(f"file:{STATS_DB}?mode=ro", uri=True)
    cols = {r[1] for r in cx.execute("PRAGMA table_info(ghost)")}
    print("built:", cx.execute("SELECT value FROM meta WHERE key='ghost_built_at'").fetchone())
    print("network, by tracked (ghosts = this stop never geofence-confirmed):",
          cx.execute("SELECT tracked, n, ghosts, ROUND(1.0*ghosts/n, 4) FROM ghost WHERE level=0").fetchall())
    if "confirmed" in cols:
        print("network outcome shares by tracked:")
        for tr, n, *v in cx.execute("SELECT tracked, n, confirmed, cancelled, vanished, unconfirmed FROM ghost WHERE level=0 ORDER BY tracked"):
            s = {k: round(x / n, 4) for k, x in zip(OUTCOMES, v)}
            print(f"  {'tracked' if tr else 'untracked'}: n={n:,} {s} no_show={round((v[1]+v[2])/n, 4)}")
        print("network outcomes by horizon x tracked (level 2 aggregated):")
        for hb, tr, n, *v in cx.execute("""SELECT hband, tracked, SUM(n), SUM(confirmed), SUM(cancelled), SUM(vanished), SUM(unconfirmed)
                                           FROM ghost WHERE level=2 GROUP BY hband, tracked ORDER BY hband, tracked"""):
            print(f"   {hb:>6} {'tracked' if tr else 'untracked':>9} n={n:,} " +
                  " ".join(f"{k}={x/n:.3f}" for k, x in zip(OUTCOMES, v)))
        print("worst verifiable routes by no-show share (level 1, n>=2000):")
        for row in cx.execute("""SELECT rk, tracked, n, ROUND(1.0*(cancelled+vanished)/n, 3) s, ROUND(1.0*unconfirmed/n, 3) u
                                 FROM ghost WHERE level=1 AND n >= 2000 ORDER BY s DESC LIMIT 8"""):
            print("  ", row)
    else:
        print("(older build: no outcome columns)")
    print("network by horizon x tracked, ghosts (level 2 aggregated):")
    for row in cx.execute("SELECT hband, tracked, SUM(n), ROUND(1.0*SUM(ghosts)/SUM(n), 4) FROM ghost WHERE level=2 GROUP BY hband, tracked ORDER BY hband, tracked"):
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

"""
aim2/crowding_table.py - Brisbane's own crowding prior per route, stop and time band, from three
Translink sources that never met before: the go-card OD load laid along each route (aim2/demand.py),
the timetable (trips per band), and the Service Capacity Tracker (aim2/capacity.py).

    python aim2/crowding_table.py --build      # data/aim2/crowding_table.npz, with a validation printout

Per (route key, stop id, band):
  n_trips        scheduled trips of the route through the stop on a typical day of that band
  od_load_day    passengers on board when the bus LEAVES the stop, per day in that band: the OD load
                 arriving plus boardings minus alightings there. A passenger boarding shares the bus with
                 exactly these people, which is why departing load is the quantity (arriving load is zero
                 at every route's first stop, which is where many passengers board).
  load_per_bus   od_load_day / n_trips: the typical number of people on board as a bus leaves the stop
  load_per_seat  load_per_bus / 45, a nominal standard-bus seat count; above 1 means standing for some
  tracker_mean   the capacity tracker's mean level over the band's quarter hours (0 space, 1 some, 2 limited)
  tracker_share2 share of those quarter hours at level 2

Bands follow the OD file: weekday 00:00-08:29, 08:30-14:59, 15:00-18:59, 19:00-23:59; weekend all day.
The validation is the rank agreement between load_per_bus and tracker_mean: two independent Translink
products describing the same cells. This table is what the agent's crowding field reads, next to the
Sydney-trained live modifier (occupancy_study.py).
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from aim2.dataset import OUT_DIR            # noqa: E402
from aim2.demand import band_of             # noqa: E402
from reconstruct import GTFS_DB             # noqa: E402

TABLE = OUT_DIR / "crowding_table.npz"
VERSION = "crowding-v1"
SEATS = 45.0
# two dates per day type, and the larger count per cell: the newest GTFS package re-issued the Metro
# services with calendars that only start on 23 Sep 2026, so a single term-time date misses M1 and M2
WEEKDAYS, WEEKENDS = ("2026-09-17", "2026-09-24"), ("2026-09-19", "2026-09-20", "2026-09-26", "2026-09-27")


def active_services(cx, date: str) -> set[str]:
    d8 = date.replace("-", "")
    dow = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")[time.strptime(date, "%Y-%m-%d").tm_wday]
    ids = {r[0] for r in cx.execute(f"SELECT service_id FROM calendar WHERE {dow} = 1 AND start_date <= ? AND end_date >= ?", (d8, d8))}
    for sid, exc in cx.execute("SELECT service_id, exception FROM calendar_dates WHERE date = ?", (d8,)):
        (ids.add if exc == 1 else ids.discard)(sid)
    return ids


def trips_per_cell(cx, date: str) -> dict:
    """(route key, stop id, band) -> scheduled trips through the stop on that date."""
    services = active_services(cx, date)
    dow = time.strptime(date, "%Y-%m-%d").tm_wday
    cx.execute("DROP TABLE IF EXISTS temp.active")
    cx.execute("CREATE TEMP TABLE active(trip_id TEXT PRIMARY KEY, route TEXT)")
    cx.executemany("INSERT OR IGNORE INTO temp.active VALUES(?,?)",
                   [(t, r.split("-", 1)[0].upper()) for t, r, s in cx.execute("SELECT trip_id, route_id, service_id FROM trips") if s in services])
    out: dict = defaultdict(int)
    for route, stop, dep in cx.execute("SELECT a.route, st.stop_id, st.dep_s FROM stop_times st JOIN temp.active a ON a.trip_id = st.trip_id"):
        b = int(band_of(np.array([dep % 86400], float), np.array([dow]))[0])
        out[(route, stop, b)] += 1
    return out


def build() -> None:
    t0 = time.time()
    cx = sqlite3.connect(f"file:{GTFS_DB}?mode=ro", uri=True)
    wk = [trips_per_cell(cx, d) for d in WEEKDAYS]
    we = [trips_per_cell(cx, d) for d in WEEKENDS]
    cx.close()
    trips: dict = {}
    for key in set().union(*wk):
        trips[key] = max(x.get(key, 0) for x in wk)
    for key in set().union(*we):
        trips[key] = max(np.mean([x.get(key, 0) for x in we[:2]]), np.mean([x.get(key, 0) for x in we[2:]]))
    with np.load(OUT_DIR / "demand_table.npz", allow_pickle=False) as z:
        od = {(str(r), str(s), int(b)): float(l) + float(bd) - float(al)
              for r, s, b, l, bd, al in zip(z["route"], z["stop"], z["band"], z["load"], z["board"], z["alight"])}
    with np.load(OUT_DIR / "capacity_table.npz", allow_pickle=False) as z:
        route, stop, dt, q, lv = z["route"], z["stop"], z["day_type"].astype(int), z["quarter"].astype(int), z["level"].astype(int)
    sod = q * 900.0
    dow = np.where(dt >= 5, 5, dt)                                  # weekend day types map to band 4
    band = band_of(sod, dow)
    keys = np.char.add(np.char.add(np.char.add(route.astype(str), "|"), stop.astype(str)), np.char.add("|", band.astype(str)))
    uk, inv = np.unique(keys, return_inverse=True)
    cnt = np.bincount(inv, minlength=len(uk)); s1 = np.bincount(inv, weights=lv, minlength=len(uk))
    s2 = np.bincount(inv, weights=(lv == 2), minlength=len(uk))
    tracker = {}
    for k, n, a, b in zip(uk, cnt, s1, s2):
        r, s, bb = k.split("|"); tracker[(r, s, int(bb))] = (a / n, b / n, int(n))
    cells = sorted(set(trips) | set(od) | set(tracker))
    rows = []
    for key in cells:
        n = trips.get(key, 0.0); load = od.get(key, np.nan)
        per_bus = load / n if n > 0 and np.isfinite(load) else np.nan
        tm, ts2, tn = tracker.get(key, (np.nan, np.nan, 0))
        rows.append((key[0], key[1], key[2], n, load, per_bus, per_bus / SEATS if np.isfinite(per_bus) else np.nan, tm, ts2, tn))
    arr = {name: np.array([r[i] for r in rows], dtype) for i, (name, dtype) in enumerate(
        (("route", str), ("stop", str), ("band", np.int8), ("n_trips", np.float32), ("od_load_day", np.float32),
         ("load_per_bus", np.float32), ("load_per_seat", np.float32), ("tracker_mean", np.float32),
         ("tracker_share2", np.float32), ("tracker_n", np.int32)))}
    # cut points on load_per_seat that reproduce the tracker's band shares over the matched cells, so a level
    # can be read from the go-card load alone where the Sydney model has nothing to say (a route's first stop)
    ok = (arr["n_trips"] >= 3) & np.isfinite(arr["load_per_seat"]) & (arr["tracker_n"] > 0)
    # the tracker's own quarter-hour level shares over these cells: level 2 is stored, level 1 follows
    # from the mean (mean = share1 + 2 * share2)
    share2 = float(np.mean(arr["tracker_share2"][ok]))
    share1 = float(np.mean(arr["tracker_mean"][ok] - 2 * arr["tracker_share2"][ok]))
    cuts = {"seat_cut_crowded": float(np.quantile(arr["load_per_seat"][ok], 1 - share2)),
            "seat_cut_standing": float(np.quantile(arr["load_per_seat"][ok], 1 - share2 - share1))}
    np.savez_compressed(TABLE, version=VERSION, seats=SEATS, weekdays=WEEKDAYS, built_at=int(time.time()), **cuts, **arr)
    print(f"  level cut points on load per seat: standing from {cuts['seat_cut_standing']:.2f}, crowded from {cuts['seat_cut_crowded']:.2f} "
          f"(tracker band shares {100 * share1:.1f}% / {100 * share2:.1f}%)")
    print(f"{TABLE.name}: {len(rows):,} cells; with trips {int((arr['n_trips'] > 0).sum()):,}, with OD load "
          f"{int(np.isfinite(arr['od_load_day']).sum()):,}, with tracker {int((arr['tracker_n'] > 0).sum()):,}  ({time.time() - t0:.0f}s)")
    validate(arr)


def validate(a: dict) -> None:
    from scipy.stats import spearmanr
    ok = (a["n_trips"] >= 3) & np.isfinite(a["load_per_bus"]) & (a["tracker_n"] > 0)
    print(f"cells with 3+ trips, OD load and a tracker level: {int(ok.sum()):,}")
    lp = a["load_per_bus"][ok]
    print(f"  people on board per bus: p50 {np.median(lp):.1f}, p90 {np.quantile(lp, .9):.1f}, p99 {np.quantile(lp, .99):.1f}; "
          f"share above {SEATS:.0f} seats {100 * (lp > SEATS).mean():.1f}%")
    rho = spearmanr(lp, a["tracker_mean"][ok])[0]
    print(f"  Spearman(load per bus, tracker mean level) {rho:+.3f} over all cells")
    for b, name in enumerate(("weekday early", "weekday midday", "weekday pm", "weekday evening", "weekend")):
        m = ok & (a["band"] == b)
        if m.sum() > 50:
            r = spearmanr(a["load_per_bus"][m], a["tracker_mean"][m])[0]
            lvl = a["tracker_mean"][m]
            by = [np.median(a["load_per_bus"][m & (np.round(a["tracker_mean"]) == l)]) if (m & (np.round(a["tracker_mean"]) == l)).sum() > 20 else np.nan for l in (0, 1, 2)]
            print(f"  {name:16s} cells {int(m.sum()):>7,}  Spearman {r:+.3f}  median load per bus at tracker level 0/1/2: "
                  + " / ".join(f"{x:5.1f}" if np.isfinite(x) else "  n/a" for x in by))
    within: dict = defaultdict(lambda: ([], []))
    for r, l, t in zip(a["route"][ok], a["load_per_bus"][ok], a["tracker_mean"][ok]):
        within[r][0].append(l); within[r][1].append(t)
    rhos = [spearmanr(x, y)[0] for x, y in within.values() if len(x) >= 30 and len(set(y)) > 1]
    print(f"  within-route Spearman median {np.nanmedian(rhos):+.3f} over {len(rhos)} routes")
    for stop, label in (("11501", "UQ Lakes stop A"), ("1798", "King George Square")):
        m = (a["stop"] == stop) & (a["n_trips"] >= 1)
        if not m.any():
            continue
        print(f"  {label} (stop {stop}):")
        for i in np.flatnonzero(m)[:12]:
            print(f"    route {a['route'][i]:5s} band {a['band'][i]}  trips/day {a['n_trips'][i]:5.1f}  on board per bus "
                  f"{a['load_per_bus'][i]:5.1f}  per seat {a['load_per_seat'][i]:4.2f}  tracker mean {a['tracker_mean'][i]:4.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--build", action="store_true")
    a = ap.parse_args()
    if a.build:
        build()
    else:
        ap.print_help()

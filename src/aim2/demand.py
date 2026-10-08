"""
aim2/demand.py - static passenger demand per (route, stop, time band) from the
Translink origin-destination open data (go card / EMV / paper, monthly, stop level).

    python aim2/demand.py --build         # data/aim2/demand_table.npz from the OD months below
    (loader) demand.load_demand(d)        # per-sample columns DEMAND_FIELDS

For every OD month the trips of a route/direction/band are laid along the route's
dominant GTFS stop pattern (the one whose stop order matches the most OD pairs), so
that each stop gets boardings, alightings and the load carried past it. Monthly
totals become per-day rates (divided by the number of weekdays or weekend days in
that month) and are averaged over the months, keyed by (route key, stop id, band).
Bands follow the OD file: weekday 00:00-08:29 / 08:30-14:59 / 15:00-18:59 / 19:00-23:59,
weekend all day. The residual rows carry no direction, so a stop's figures sum the
directions that serve it (stops are directional in SEQ, so this rarely mixes).

Columns (per day, on the stop's route): od_board_day, od_alight_day, od_load_day
(passengers on board arriving at the stop), od_route_day (route total boardings,
for scale). NaN when the route/stop/band has no OD record.
"""
from __future__ import annotations

import argparse
import calendar
import csv
import glob
import json
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from aim2.dataset import OUT_DIR, bus_route_keys           # noqa: E402
from reconstruct import GTFS_DB                            # noqa: E402

OD_DIR = OUT_DIR.parent / "qld-open-data"
MONTHS = ("od-aug2025", "od-sep2025", "od-oct2025", "od-may2026", "od-jun2026", "od-jul2026")
TABLE = OUT_DIR / "demand_table.npz"
VERSION = "demand-v1"
DEMAND_FIELDS = ("od_board_day", "od_alight_day", "od_load_day", "od_route_day")
BANDS = {"Weekday (12:00am-8:29:59am)": 0, "Weekday (8:30am-2:59:59pm)": 1, "Weekday (3:00pm-6:59:59pm)": 2,
         "Weekday (7:00pm-11:59:59pm)": 3, "Weekend": 4}


def band_of(sod: np.ndarray, dow: np.ndarray) -> np.ndarray:
    h = sod / 3600.0
    b = np.select([h < 8.5, h < 15.0, h < 19.0], [0, 1, 2], 3).astype(np.int8)
    b[dow >= 5] = 4
    return b


def _days_in_month(tag: str) -> tuple[int, int]:
    """(weekdays, weekend days) of the OD month, from the folder name od-<mon><yyyy>."""
    mon = tag[3:6]; year = int(tag[6:10])
    m = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"].index(mon) + 1
    days = [calendar.weekday(year, m, d) for d in range(1, calendar.monthrange(year, m)[1] + 1)]
    return sum(1 for w in days if w < 5), sum(1 for w in days if w >= 5)


def _patterns(gx, bus) -> dict:
    """route key -> the two most common ordered stop lists (directions)."""
    per_route = defaultdict(Counter)
    trips = gx.execute("SELECT trip_id, route_id FROM trips").fetchall()
    for trip, rid in trips:
        rk = rid.split("-", 1)[0].upper()
        if rk not in bus:
            continue
        seq = tuple(s for (s,) in gx.execute("SELECT stop_id FROM stop_times WHERE trip_id=? ORDER BY seq", (trip,)))
        if len(seq) >= 2:
            per_route[rk][seq] += 1
    return {rk: [p for p, _ in c.most_common(2)] for rk, c in per_route.items()}


def build() -> Path:
    t0 = time.time()
    bus = bus_route_keys()
    gx = sqlite3.connect(f"file:{GTFS_DB}?mode=ro", uri=True)
    patterns = _patterns(gx, bus); gx.close()
    print(f"patterns for {len(patterns)} bus routes ({time.time()-t0:.0f}s)", flush=True)
    acc = defaultdict(lambda: np.zeros(4))          # (route, stop, band) -> [board, alight, load, n_months]
    route_tot = defaultdict(lambda: np.zeros(2))    # (route, band) -> [boardings, n_months]
    for tag in MONTHS:
        files = glob.glob(str(OD_DIR / tag / "*.csv"))
        if not files:
            print(f"  {tag}: missing, skipped"); continue
        wk, we = _days_in_month(tag)
        od = defaultdict(Counter)                    # (route, direction, band) -> Counter{(o, d): q}
        with open(files[0], newline="", encoding="utf-8-sig") as fh:
            rd = csv.reader(fh); header = [h.strip().lower().replace(" ", "_") for h in next(rd)]
            ix = {h: i for i, h in enumerate(header)}
            ix["time"] = next(i for i, h in enumerate(header) if h.startswith("time"))     # 2026 files: TIME_GROUPING
            unknown_bands = Counter()
            for r in rd:
                if len(r) <= ix["quantity"]:
                    continue
                rk = r[ix["route"]].upper()
                if rk not in bus:
                    continue
                if r[ix["time"]] not in BANDS:
                    unknown_bands[r[ix["time"]]] += 1; continue
                qs = r[ix["quantity"]]
                q = int(qs) if qs.isdigit() else int("".join(ch for ch in qs if ch.isdigit()) or 0)
                od[(rk, r[ix["direction"]], BANDS[r[ix["time"]]])][(r[ix["origin_stop"]], r[ix["destination_stop"]])] += q
        month_keys = set(); matched = total = 0
        for (rk, direction, band), pairs in od.items():
            days = we if band == 4 else wk
            pats = patterns.get(rk, [])
            best, best_pos = None, None
            for pat in pats:
                pos = {s: i for i, s in enumerate(pat)}
                score = sum(q for (o, d), q in pairs.items() if o in pos and d in pos and pos[o] < pos[d])
                if best is None or score > best:
                    best, best_pos = score, pos
            load = Counter()
            for (o, d), q in pairs.items():
                total += q
                acc[(rk, o, band)][0] += q / days
                if d and d != "n/a":
                    acc[(rk, d, band)][1] += q / days
                if best_pos and o in best_pos and d in best_pos and best_pos[o] < best_pos[d]:
                    matched += q
                    for s, i in best_pos.items():
                        if best_pos[o] < i <= best_pos[d]:
                            load[s] += q
                route_tot[(rk, band)][0] += q / days
                month_keys.add((rk, band))
            for s, q in load.items():
                acc[(rk, s, band)][2] += q / days
        for k in list(acc):
            if k[0:1] and (k[0], k[2]) in month_keys:
                acc[k][3] += 1
        for k in month_keys:
            route_tot[k][1] += 1
        print(f"  {tag}: {total:,} bus trips, {100*matched/max(total,1):.0f}% laid on a pattern, weekdays {wk} weekend {we}"
              f"{'; unknown bands ' + str(dict(unknown_bands)) if unknown_bands else ''} ({time.time()-t0:.0f}s)", flush=True)
    keys = sorted(acc)
    routes = np.array([k[0] for k in keys]); stops = np.array([k[1] for k in keys]); bands = np.array([k[2] for k in keys], np.int8)
    vals = np.array([acc[k][:3] / max(acc[k][3], 1) for k in keys], np.float32)
    rt = np.array([route_tot[(k[0], k[2])][0] / max(route_tot[(k[0], k[2])][1], 1) for k in keys], np.float32)
    np.savez_compressed(TABLE, route=routes, stop=stops, band=bands, board=vals[:, 0], alight=vals[:, 1], load=vals[:, 2],
                        route_day=rt, version=VERSION, months=np.array(MONTHS))
    print(f"{TABLE.name}: {len(keys):,} (route, stop, band) rows  ({time.time()-t0:.0f}s)")
    return TABLE


def load_demand(d: dict) -> dict | None:
    if not TABLE.exists():
        return None
    with np.load(TABLE, allow_pickle=False) as z:
        if str(z["version"]) != VERSION:
            raise ValueError("Stale demand table; rebuild with python aim2/demand.py --build")
        idx = {(r, s, int(b)): i for i, (r, s, b) in enumerate(zip(z["route"], z["stop"], z["band"]))}
        cols = {"od_board_day": z["board"], "od_alight_day": z["alight"], "od_load_day": z["load"], "od_route_day": z["route_day"]}
    nodes = json.loads((OUT_DIR / "nodes.json").read_text()); stop_of = [n["stop_id"] for n in nodes]
    routes = json.loads((OUT_DIR / "routes.json").read_text())
    band = band_of(d["sod"].astype(np.float64), d["dow"])
    out = {k: np.full(len(band), np.nan, np.float32) for k in DEMAND_FIELDS}
    hit = np.full(len(band), -1, np.int64)
    cache = {}
    for i, (r, n, b) in enumerate(zip(d["route"], d["node"], band)):
        key = (int(r), int(n), int(b))
        if key not in cache:
            cache[key] = idx.get((routes[int(r)], stop_of[int(n)], int(b)), -1)
        hit[i] = cache[key]
    m = hit >= 0
    for k, arr in cols.items():
        out[k][m] = arr[hit[m]]
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--build", action="store_true")
    a = ap.parse_args()
    if a.build:
        build()
    else:
        ap.print_help()

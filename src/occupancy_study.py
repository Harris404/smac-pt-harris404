"""
occupancy_study.py - the crowding blocker, worked around: learn "will there be a seat"
from what Brisbane does publish, using Sydney as the city that publishes the answer.

    python occupancy_study.py --status                  # how much of each city is in hand
    python occupancy_study.py --index                   # once: index the Sydney bus GTFS
    python occupancy_study.py --dwell --city nsw --date 2026-09-11
    python occupancy_study.py --dwell --city seq --date 2026-09-11
    python occupancy_study.py --fit                     # Sydney: P(no seat) from dwell and context
    python occupancy_study.py --transfer                # Brisbane: apply, then rank against Translink

The problem. The SEQ feed leaves occupancy_status empty (two probes, 1,100+ vehicles, all
empty), so crowding cannot be learned or validated in Brisbane. Transport for NSW fills it
on every bus (11 Sep 2026: 1,638 of 1,638). Sydney's crowding levels are a property of
Sydney and do not transfer; the mapping from an observable to crowding might. Dwell time is
that observable - passengers board and alight at a few seconds each, which is standard
transit practice (Pi et al. 2018 pair AVL with automatic passenger counters for exactly
this) - and both cities give the GPS needed to measure it.

The target is a probability, not a class. Both cities publish three ordinal levels and both
put ~95% in the emptiest one (Sydney 94.6 / 4.8 / 0.7, Translink 96.1 / 2.8 / 1.1), so a
three-way classifier scores 95% by always saying "seats available". Collapsed to seated /
not seated the positive rate is 5.5%, it matches the decision a passenger makes, and it is
scored the way this project scores everything else: Brier score, reliability diagram, AUC.

Four steps, each falsifiable:
  1 dwell     the SAME measurement in both cities: time inside a 100 m geofence around each
              scheduled stop, with entry and exit interpolated along the segments that cross
              the boundary. Sydney's positions carry neither stop_id nor STOPPED_AT (checked:
              44,316 of 44,316 rows IN_TRANSIT_TO with a null stop), so the feed's own stop
              state is unusable and the geofence is the only common ground; and since each
              vehicle reports about once a minute in both cities, raw fix timestamps would
              call four visits in five zero-length, which is why the crossings are
              interpolated. Measured this way on 14 Sep 2026: median 27 s in both cities, p90
              91 s in Sydney and 108 s in Brisbane. Brisbane's arrivals.db is NOT this quantity:
              reconstruct.py times the closest approach on the first and last segments inside
              the fence, a label for when the bus arrived rather than how long it stayed; on the
              same 50,026 visits it gives median 9 s, rank correlation 0.46, and 32% of that
              day's visits are exactly zero. So Brisbane is re-measured from positions too.
  2 fit       inside Sydney: P(no seat) ~ dwell, headway ratio, time band, day type, stops
              into the trip, route. Train and test on disjoint days.
  3 transfer  still inside Sydney: fit on one operator, test on another. If the mapping
              cannot cross operators it will not cross cities, and that is worth knowing
              before claiming anything about Brisbane.
  4 check     apply to Brisbane, average the predicted probability per (route, stop, day
              type, quarter hour), and rank-correlate against Translink's Service Capacity
              Tracker for the same cell (10.2M cells, already downloaded). Aggregate against
              aggregate: an instantaneous observation is never compared with a typical-day
              forecast. A flat or negative correlation is a reportable negative result.

First signal check, 22,434 Sydney stop visits from one off-peak hour: P(no seat) rises
monotonically across dwell deciles, 0.044 in the shortest tenth to 0.102 in the ninth, a
2.3x lift, Spearman +0.074. The direction is the one the mechanism predicts and the
magnitude is far too small to claim anything - in that hour 94% of buses were nearly empty,
so there is almost no dynamic range, and the longest decile falls back to 0.079 because very
long stays are layovers rather than crowds. Peak hours decide whether this is a finding.

Weekday check, 14 Sep 2026, the first full weekday: 818,579 stop visits extracted in 18 s,
767,692 usable. The no-seat rate rises from 5.0% in the shortest dwell decile to 12.8% in the
longest, AUC 0.614, and the rise holds in every band: am peak 7.7% to 18.0% (AUC 0.606), pm
peak 10.9% to about 16-17% (0.563), evening 1.0% to 7.1% (0.699). Within route it is still
0.610 over 365 routes, so dwell is not a stand-in for which route a visit is on. Route
identity alone scores 0.828 in-sample but cannot transfer to Brisbane; time band alone 0.652.
Stops into the trip carry little (0.524), and a slower approach goes with fuller buses (0.435
as scored). Eight operators range from 4.7% to 16.7% no seat, enough for step 3.

Results, 23 Sep 2026 (data/aim2/results/occupancy-v1/). Fit on 11-16 Sep, stopped on 17 Sep, scored
on 18, 21 and 22 Sep (2.31M visits, 8.2% no seat): Brier 0.0666 against 0.0755 for the base rate,
rank AUC 0.811, top decile 3.6x the base rate, reliability within 0.02 in every decile. Every band
holds (evening 0.849 down to the pm peak 0.721) and so do the two school-holiday test days. With
operator 2501 held out entirely: AUC 0.801, so the mapping crosses operators (step 3). Gain share:
scheduled headway 28%, hour 28%, position along the route 12%, headway ratio 10%, dwell 8%, the
rest under 5% each. Applied to Brisbane weekdays 14-18 Sep (1.49M visits) and pooled per route,
stop and quarter hour, 60,461 cells with five or more visits match the capacity tracker: mean P
rises with the tracker's level, 0.086 / 0.139 / 0.149, Spearman +0.316 over cells, median +0.256
within a route (229 routes) and +0.367 within a stop (1,154 stops), so the ranking is not carried
by route or stop identity. What the Brisbane check cannot say is whether the probabilities are
right in level; the tracker is ordinal and typical, so only ranks are compared.

What carries the transfer (--ablation, same days). Without every dwell feature: Sydney AUC 0.797
and Brier 0.0677, Brisbane Spearman +0.323, within-stop +0.347. With time of day and route position
alone: AUC 0.733, Brier 0.0715, Brisbane +0.227 and +0.344. So headway, scheduled and observed, is
the transferable signal: it lifts the Sydney AUC by 0.064 and the Brisbane rank correlation by
0.10, while dwell adds 0.014 AUC in Sydney and nothing to the Brisbane ranking. Headways relative
to the route's usual headway (FEATURES_REL) were tried on the expectation that deviations transfer
better than absolute seconds, as with road events; they do not here: Sydney AUC 0.813 against 0.811,
but Brisbane Spearman +0.274 against +0.316 and within-stop +0.329 against +0.367. The absolute
headway carries real information about the service (a 5-minute route and a 30-minute route load
differently everywhere), which the relative form throws away. The served variant is therefore
no_dwell with absolute headways: Brisbane +0.323 over cells, +0.347 within a stop, and nothing in it
needs the bus to have arrived. The Brisbane scale from the full model's transfer: standing from
p 0.138 and crowded from p 0.274 match the tracker's shares of 20.3% and 5.7%; the three bands then
agree with the tracker's on 65.9% of cells against 59.1% by chance, off by two bands on 5.8%. The mechanism this
study set out to test, longer stops as a sign of a fuller bus, is real but small; what a passenger
can be told with confidence is how full a bus of this frequency usually is at this time, refined a
little by how far behind the one ahead it is running.

Status: Sydney collection started 11 Sep 2026. Steps 2-4 are built and run; the confirmatory version
wants a second term-time week after the school holidays end on 6 Oct 2026. This is an Aim 2
extension, behind the still-open promises (name permutation, the Claude tier, multi-seed STGCN).
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import sqlite3
import sys
import time
import zipfile
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
COLLECTOR = ROOT / "data" / "collector"
NSW_DIR = ROOT / "data" / "nsw"
NSW_ZIP = NSW_DIR / "nsw_bus_gtfs.zip"
NSW_GTFS = NSW_DIR / "nsw_gtfs.db"
NSW_RT = COLLECTOR / "nsw_rt.db"
SEQ_RT = COLLECTOR / "seq_rt.db"
SEQ_GTFS = COLLECTOR / "gtfs_index.db"
ARRIVALS = COLLECTOR / "arrivals.db"
OUT = ROOT / "data" / "aim2" / "occupancy"
FENCE_M = 100.0                      # the same radius reconstruct.py uses
TZ = timezone(timedelta(hours=10))
NO_SEAT = {2, 3, 4, 5, 6}            # FEW_SEATS_AVAILABLE and fuller: the positive class
SEATED = {1}                         # MANY_SEATS_AVAILABLE
BANDS = [(0, 6, "night"), (6, 9, "am_peak"), (9, 15, "day"), (15, 18, "pm_peak"), (18, 24, "evening")]


def band_of(hour: int) -> str:
    return next(name for lo, hi, name in BANDS if lo <= hour < hi)


# ------------------------------------------------------------------ Sydney GTFS index

def build_index() -> None:
    """stops and per-trip stop sequences from the Sydney bus GTFS, in the shape reconstruct.py uses."""
    if not NSW_ZIP.exists():
        raise SystemExit(f"{NSW_ZIP} missing: download it with the TfNSW key first")
    t0 = time.time()
    NSW_GTFS.unlink(missing_ok=True)
    cx = sqlite3.connect(NSW_GTFS)
    cx.executescript("""
        PRAGMA journal_mode=OFF; PRAGMA synchronous=OFF;
        CREATE TABLE stops(stop_id TEXT PRIMARY KEY, name TEXT, lat REAL, lon REAL);
        CREATE TABLE trips(trip_id TEXT PRIMARY KEY, route_id TEXT, service_id TEXT);
        CREATE TABLE stop_times(trip_id TEXT, seq INT, stop_id TEXT, arr INT, dep INT);
        CREATE TABLE routes(route_id TEXT PRIMARY KEY, short_name TEXT, agency TEXT);
        CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT);""")
    z = zipfile.ZipFile(NSW_ZIP)

    def rows(name):
        with z.open(name) as f:
            yield from csv.DictReader(io.TextIOWrapper(f, "utf-8-sig"))

    cx.executemany("INSERT OR IGNORE INTO stops VALUES(?,?,?,?)",
                   ((r["stop_id"], r["stop_name"], float(r["stop_lat"]), float(r["stop_lon"]))
                    for r in rows("stops.txt") if r.get("stop_lat")))
    cx.executemany("INSERT OR IGNORE INTO routes VALUES(?,?,?)",
                   ((r["route_id"], r.get("route_short_name") or "", r.get("agency_id") or "") for r in rows("routes.txt")))
    cx.executemany("INSERT OR IGNORE INTO trips VALUES(?,?,?)",
                   ((r["trip_id"], r["route_id"], r["service_id"]) for r in rows("trips.txt")))

    def secs(v):
        if not v:
            return None
        h, m, s = v.split(":")
        return int(h) * 3600 + int(m) * 60 + int(s)

    cx.executemany("INSERT INTO stop_times VALUES(?,?,?,?,?)",
                   ((r["trip_id"], int(r["stop_sequence"]), r["stop_id"],
                     secs(r.get("arrival_time")), secs(r.get("departure_time"))) for r in rows("stop_times.txt")))
    cx.execute("CREATE INDEX ix_st_trip ON stop_times(trip_id, seq)")
    cx.execute("INSERT INTO meta VALUES('built_at', ?)", (str(int(time.time())),))
    cx.execute("INSERT INTO meta VALUES('source', ?)", (NSW_ZIP.name,))
    cx.commit()
    n = {t: cx.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in ("stops", "trips", "stop_times", "routes")}
    cx.close()
    print(f"{NSW_GTFS.name}: " + "  ".join(f"{k} {v:,}" for k, v in n.items()) + f"  ({time.time()-t0:.0f}s)")


# ------------------------------------------------------------------ dwell, the same way in both cities

def _metres(lat0, lon0, lat, lon):
    kx = 111_320.0 * math.cos(math.radians(lat0))
    return np.hypot((lat - lat0) * 110_540.0, (lon - lon0) * kx)


def _cross(t0, d0, t1, d1):
    """Time the straight segment between two fixes crosses the fence, by linear interpolation."""
    if d0 == d1:
        return t0
    f = (d0 - FENCE_M) / (d0 - d1)
    return t0 + max(0.0, min(1.0, f)) * (t1 - t0)


def dwell_from_track(fixes, stops) -> list[dict]:
    """One row per stop the track passed through: time inside the geofence, and the state there.

    fixes: [(ts, lat, lon, occupancy)] in time order. stops: [(seq, stop_id, lat, lon, sched)].
    Positions arrive about once a minute in both cities (the vehicles themselves report at
    that rate, so polling faster would not help), which means a 30-second stop is usually
    caught by a single fix and the raw timestamps would call it zero. Entry and exit are
    therefore interpolated along the segments that cross the fence boundary, exactly as
    reconstruct.py does for Brisbane, so the quantity is continuous and is the same
    quantity in both cities. It is time inside a 200 m circle, not pure door-open time:
    it carries the traverse as well, which is why approach speed is kept as a feature."""
    if len(fixes) < 2:
        return []
    ts = np.array([f[0] for f in fixes], float)
    lat = np.array([f[1] for f in fixes], float)
    lon = np.array([f[2] for f in fixes], float)
    occ = [f[3] for f in fixes]
    out, cursor = [], 0
    for seq, stop_id, slat, slon, sched in stops:
        d = _metres(slat, slon, lat, lon)
        inside = np.flatnonzero((d <= FENCE_M) & (np.arange(len(d)) >= cursor))
        if len(inside) == 0:
            continue
        first, last = int(inside[0]), int(inside[-1])
        if last - first > 20:                      # a parked bus, not a stop visit
            continue
        t_in = _cross(ts[first - 1], d[first - 1], ts[first], d[first]) if first > 0 else float(ts[first])
        t_out = (_cross(ts[last], d[last], ts[last + 1], d[last + 1]) if last + 1 < len(ts)
                 else float(ts[last]))
        span = max(0.0, t_out - t_in)
        # how fast it was moving on the way in: separates a slow approach from a long stop
        approach = None
        if first > 0 and ts[first] > ts[first - 1]:
            approach = float((d[first - 1] - d[first]) / (ts[first] - ts[first - 1]))
        occs = [occ[i] for i in range(first, last + 1) if occ[i] is not None]
        out.append({"seq": int(seq), "stop_id": stop_id, "t_in": t_in, "t_out": t_out,
                    "dwell_s": span, "n_fixes": last - first + 1, "closest_m": float(d[first:last + 1].min()),
                    "approach_mps": approach, "interpolated": first > 0 and last + 1 < len(ts),
                    "occupancy": max(occs) if occs else None,
                    "occupancy_in": occ[first], "occupancy_out": occ[last], "sched": sched})
        cursor = last                              # stops are visited in order
    return out


def dwell_nsw(date: str) -> list[dict]:
    """Sydney: geofence the archived positions against the GTFS stop sequence of each trip."""
    if not NSW_GTFS.exists():
        raise SystemExit("run --index first")
    gx = sqlite3.connect(f"file:{NSW_GTFS}?mode=ro", uri=True)
    cx = sqlite3.connect(f"file:{NSW_RT}?mode=ro", uri=True)
    lo = int(datetime.strptime(date, "%Y-%m-%d").replace(tzinfo=TZ).timestamp())
    hi = lo + 86400
    tracks: dict[str, list] = defaultdict(list)
    for trip, t, la, lo_, occ in cx.execute(
            "SELECT trip_id, obs_ts, lat, lon, occupancy FROM vpos INDEXED BY ix_nvpos_ts "
            "WHERE obs_ts >= ? AND obs_ts < ? AND trip_id != '' AND lat IS NOT NULL ORDER BY obs_ts",
            (lo, hi)):
        tracks[trip].append((t, la, lo_, occ))
    rows = []
    for trip, fixes in tracks.items():
        stops = gx.execute("""SELECT st.seq, st.stop_id, s.lat, s.lon, st.arr FROM stop_times st
                              JOIN stops s ON s.stop_id = st.stop_id WHERE st.trip_id = ? ORDER BY st.seq""",
                           (trip,)).fetchall()
        if not stops:
            continue
        route = gx.execute("SELECT r.short_name, r.agency FROM trips t JOIN routes r ON r.route_id = t.route_id "
                           "WHERE t.trip_id = ?", (trip,)).fetchone() or ("", "")
        for v in dwell_from_track(fixes, stops):
            v.update(trip=trip, route=route[0], agency=route[1], city="nsw", date=date)
            rows.append(v)
    gx.close(); cx.close()
    return rows


def load_visits(city: str, dates: list[str]) -> dict:
    parts = []
    for date in dates:
        path = OUT / f"dwell_{city}_{date}.npz"
        if not path.exists():
            raise SystemExit(f"missing {path.name}: run --dwell --city {city} --date {date}")
        with np.load(path, allow_pickle=False) as z:
            parts.append({k: z[k] for k in z.files if z[k].ndim})
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def dwell_seq(date: str) -> list[dict]:
    """Brisbane: the same geofence as dwell_nsw, on the archived positions and the Brisbane GTFS
    index, not arrivals.db (see step 1 of the module docstring for why)."""
    cx = sqlite3.connect(f"file:{SEQ_RT}?mode=ro", uri=True, timeout=30)
    gx = sqlite3.connect(f"file:{SEQ_GTFS}?mode=ro", uri=True)
    lo = int(datetime.strptime(date, "%Y-%m-%d").replace(tzinfo=TZ).timestamp())
    tracks: dict[str, list] = defaultdict(list)
    for trip, t, la, lo_ in cx.execute(
            "SELECT trip_id, obs_ts, lat, lon FROM vpos INDEXED BY ix_vpos_ts "
            "WHERE obs_ts >= ? AND obs_ts < ? AND trip_id != '' AND lat IS NOT NULL ORDER BY obs_ts, rowid",
            (lo, lo + 86400)):
        fixes = tracks[trip]
        if fixes and fixes[-1][0] == t:             # a second vehicle claiming the trip in the same poll
            continue
        fixes.append((t, la, lo_, None))
    rows = []
    for trip, fixes in tracks.items():
        stops = gx.execute("""SELECT st.seq, st.stop_id, s.lat, s.lon, st.arr_s FROM stop_times st
                              JOIN stops s ON s.stop_id = st.stop_id WHERE st.trip_id = ? ORDER BY st.seq""",
                           (trip,)).fetchall()
        if not stops:
            continue
        route = gx.execute("SELECT route_id FROM trips WHERE trip_id = ?", (trip,)).fetchone()
        route_key = route[0].split("-", 1)[0].upper() if route else ""
        for v in dwell_from_track(fixes, stops):
            v.update(trip=trip, route=route_key, agency="translink", city="seq", date=date)
            rows.append(v)
    gx.close(); cx.close()
    return rows


VISIT_FIELDS = ("t_in", "t_out", "dwell_s", "n_fixes", "closest_m", "approach_mps", "interpolated", "seq",
                "route_pos", "hw_obs_s", "hw_sched_s", "occupancy", "sched")


def add_headways(rows: list[dict]) -> None:
    """Observed and scheduled gaps to the previous visit of the same route at the same stop that day,
    from the visits themselves, so the calendar never enters and both cities are measured alike."""
    by_key: dict[tuple, list] = defaultdict(list)
    for i, r in enumerate(rows):
        by_key[(r["route"], r["stop_id"])].append(i)
    n_stops: dict[str, int] = defaultdict(int)
    for r in rows:
        n_stops[r["trip"]] = max(n_stops[r["trip"]], int(r["seq"]))
    for r in rows:
        r["route_pos"] = r["seq"] / max(n_stops[r["trip"]], 1)
        r["hw_obs_s"] = r["hw_sched_s"] = None
    for idx in by_key.values():
        idx.sort(key=lambda i: rows[i]["t_in"])
        for a, b in zip(idx, idx[1:]):
            rows[b]["hw_obs_s"] = rows[b]["t_in"] - rows[a]["t_in"]
            sa, sb = rows[a].get("sched"), rows[b].get("sched")
            if sa is not None and sb is not None and sb > sa:
                rows[b]["hw_sched_s"] = float(sb - sa)


def save(rows: list[dict], city: str, date: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    add_headways(rows)
    path = OUT / f"dwell_{city}_{date}.npz"
    cols = {k: np.array([np.nan if r.get(k) is None else float(r[k]) for r in rows], np.float32) for k in VISIT_FIELDS}
    cols["t_in"] = cols["t_in"].astype(np.float64); cols["t_out"] = cols["t_out"].astype(np.float64)
    for k in ("trip", "route", "stop_id", "agency"):
        cols[k] = np.array([str(r.get(k) or "") for r in rows])
    np.savez_compressed(path, city=city, date=date, **cols)
    with_occ = sum(1 for r in rows if r.get("occupancy"))
    no_seat = sum(1 for r in rows if r.get("occupancy") in NO_SEAT)
    dw = sorted(r["dwell_s"] for r in rows if r["dwell_s"] > 0)
    print(f"{path.name}: {len(rows):,} stop visits, {with_occ:,} with an occupancy level "
          f"({no_seat:,} with no seat, {100*no_seat/max(with_occ,1):.1f}%)")
    if dw:
        print(f"  dwell seconds: median {dw[len(dw)//2]:.0f}, p90 {dw[int(len(dw)*0.9)]:.0f}, "
              f"zero-length {sum(1 for r in rows if r['dwell_s'] == 0):,}")
    return path


# ------------------------------------------------------------------ what is in hand

def status() -> int:
    print("SYDNEY  (the city that publishes the answer)")
    if not NSW_RT.exists():
        print("  no archive yet: start data/collector/nsw_collect.py")
    else:
        cx = sqlite3.connect(f"file:{NSW_RT}?mode=ro", uri=True)
        n, first, last = cx.execute("SELECT COUNT(*), MIN(obs_ts), MAX(obs_ts) FROM vpos").fetchone()
        fmt = lambda t: datetime.fromtimestamp(t, TZ).strftime("%d %b %H:%M")
        print(f"  positions {n:,}  {fmt(first)} .. {fmt(last)}  ({(last-first)/3600:.1f} h)")
        by_band = defaultdict(lambda: [0, 0])
        for occ, ts in cx.execute("SELECT occupancy, obs_ts FROM vpos WHERE occupancy IS NOT NULL"):
            b = by_band[band_of(datetime.fromtimestamp(ts, TZ).hour)]
            b[0] += 1
            b[1] += occ in NO_SEAT
        print(f"  {'time band':10s} {'observations':>13s} {'no seat':>9s} {'rate':>7s}")
        for _, _, name in BANDS:
            tot, pos = by_band.get(name, [0, 0])
            print(f"  {name:10s} {tot:13,} {pos:9,} {100*pos/max(tot,1):6.1f}%")
        cx.close()
        need = [name for _, _, name in BANDS if by_band.get(name, [0, 0])[1] < 500]
        print(f"  ready to fit when every band has 500+ positives; still thin: {', '.join(need) or 'none'}")
    print("\nBRISBANE  (the city that needs the answer)")
    print(f"  Sydney GTFS index : {'built' if NSW_GTFS.exists() else 'run --index'}")
    if ARRIVALS.exists():
        cx = sqlite3.connect(f"file:{ARRIVALS}?mode=ro", uri=True)
        n = cx.execute("SELECT COUNT(*) FROM observed WHERE t_dep IS NOT NULL").fetchone()[0]
        print(f"  stop visits with a measured dwell : {n:,}")
        cx.close()
    cap = ROOT / "data" / "aim2" / "capacity_table.npz"
    if cap.exists():
        z = np.load(cap)
        lv = z["level"]
        print(f"  Translink capacity tracker cells  : {len(lv):,}  "
              f"(levels: {', '.join(f'{int(v)}={100*c/len(lv):.1f}%' for v, c in zip(*np.unique(lv, return_counts=True)))})")
    print("\nTARGET: P(no seat) = P(occupancy is FEW_SEATS_AVAILABLE or fuller), scored by Brier,")
    print("reliability diagram and AUC; validated in Brisbane by rank correlation per")
    print("(route, stop, day type, quarter hour) cell against the capacity tracker.")
    return 0


# ------------------------------------------------------------------ fit and transfer

FEATURES = ("dwell_s", "dwell_rel", "approach_mps", "n_fixes", "closest_m", "hour", "weekday", "route_pos",
            "hw_obs_s", "hw_sched_s", "hw_ratio")
# the same with headways relative to the route's usual headway, so a 10-minute route in one city and a
# 10-minute route in the other are compared by how far each is from its own norm (absolute seconds
# encode fleet and network policy, which do not transfer; the road-event study taught the same lesson)
FEATURES_REL = ("dwell_s", "dwell_rel", "approach_mps", "n_fixes", "closest_m", "hour", "weekday", "route_pos",
                "hw_obs_rel", "hw_sched_rel", "hw_ratio")


VARIANTS = {"relative": FEATURES_REL,
            "no_dwell": ("hour", "weekday", "route_pos", "hw_obs_s", "hw_sched_s", "hw_ratio"),
            "relative_no_dwell": ("hour", "weekday", "route_pos", "hw_obs_rel", "hw_sched_rel", "hw_ratio"),
            "time_only": ("hour", "weekday", "route_pos")}


def route_medians(v: dict, mask: np.ndarray) -> dict:
    """The route's usual scheduled headway, from the visits themselves."""
    out: dict = defaultdict(list)
    for r, hw in zip(v["route"][mask], v["hw_sched_s"][mask]):
        if np.isfinite(hw):
            out[r].append(hw)
    return {r: float(np.median(x)) for r, x in out.items() if len(x) >= 5}


def features(v: dict, stop_median: dict, cols=None, route_median: dict | None = None) -> np.ndarray:
    """Only quantities Brisbane can also measure: no route, no operator, no city."""
    local = v["t_in"] + 10 * 3600
    hour = (local % 86400) / 3600.0
    weekday = (((local // 86400) + 3) % 7 < 5).astype(np.float32)        # epoch day 0 was a Thursday
    med = np.array([stop_median.get(s, np.nan) for s in v["stop_id"]], np.float32)
    hw_ratio = v["hw_obs_s"] / v["hw_sched_s"]
    rmed = np.array([(route_median or {}).get(r, np.nan) for r in v["route"]], np.float32)
    cols_sel = cols
    cols = {"hw_obs_rel": v["hw_obs_s"] / rmed, "hw_sched_rel": v["hw_sched_s"] / rmed,"dwell_s": v["dwell_s"], "dwell_rel": v["dwell_s"] / med, "approach_mps": v["approach_mps"],
            "n_fixes": v["n_fixes"], "closest_m": v["closest_m"], "hour": hour, "weekday": weekday,
            "route_pos": v["route_pos"], "hw_obs_s": v["hw_obs_s"], "hw_sched_s": v["hw_sched_s"], "hw_ratio": hw_ratio}
    return np.column_stack([np.asarray(cols[k], np.float32) for k in (cols_sel or FEATURES)])


def stop_medians(v: dict, mask: np.ndarray) -> dict:
    out: dict = defaultdict(list)
    for s, dw in zip(v["stop_id"][mask], v["dwell_s"][mask]):
        out[s].append(dw)
    return {s: float(np.median(x)) for s, x in out.items() if len(x) >= 5}


def usable(v: dict) -> np.ndarray:
    return (v["dwell_s"] > 0) & (v["interpolated"] > 0) & np.isfinite(v["occupancy"])


def auc(p: np.ndarray, y: np.ndarray) -> float | None:
    """Rank AUC: the share of (positive, negative) pairs the score orders correctly."""
    from scipy.stats import rankdata
    pos = y > 0.5
    n1, n0 = int(pos.sum()), int((~pos).sum())
    if not n1 or not n0:
        return None
    r = rankdata(p)
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def scores(p: np.ndarray, y: np.ndarray) -> dict:
    order = np.argsort(p); bins = np.array_split(order, 10)
    rel = [(float(p[b].mean()), float(y[b].mean()), int(len(b))) for b in bins if len(b)]
    return {"n": int(len(y)), "rate": float(y.mean()), "brier": float(np.mean((p - y) ** 2)),
            "brier_base": float(np.mean((y.mean() - y) ** 2)), "auc": auc(p, y),
            "reliability": rel, "lift_top_decile": float(rel[-1][1] / max(y.mean(), 1e-9))}


def train_model(X, y, Xv, yv, threads: int = 4, names=None):
    import lightgbm as lgb
    params = dict(objective="binary", learning_rate=0.05, num_leaves=63, min_data_in_leaf=500, feature_fraction=0.9,
                  bagging_fraction=0.8, bagging_freq=1, num_threads=threads, verbose=-1)
    m = lgb.train(params, lgb.Dataset(X, y, feature_name=list(names or FEATURES)), num_boost_round=600,
                  valid_sets=[lgb.Dataset(Xv, yv)], callbacks=[lgb.early_stopping(40, verbose=False)])
    return m


def fit(train_days: list[str], val_day: str, test_days: list[str], holdout_agency: str | None, threads: int,
        cols=None) -> dict:
    """P(no seat) inside Sydney. By day: fit on train_days, stop on val_day, score on test_days.
    With holdout_agency: fit on every other operator, score on that one, same days."""
    days = train_days + [val_day] + test_days
    v = load_visits("nsw", days)
    ok = usable(v)
    day_of = np.array([datetime.fromtimestamp(t, TZ).strftime("%Y-%m-%d") for t in v["t_in"]])
    y = np.isin(v["occupancy"].astype(int), list(NO_SEAT)).astype(np.float32)
    tr = ok & np.isin(day_of, train_days); va = ok & (day_of == val_day); te = ok & np.isin(day_of, test_days)
    if holdout_agency:
        held = v["agency"] == holdout_agency
        tr &= ~held; va &= ~held; te &= held
    med = stop_medians(v, tr)
    names = list(cols or FEATURES)
    X = features(v, med, names, route_medians(v, tr))
    m = train_model(X[tr], y[tr], X[va], y[va], threads, names)
    p = m.predict(X, num_iteration=m.best_iteration)
    out = {"train_days": train_days, "val_day": val_day, "test_days": test_days, "holdout_agency": holdout_agency,
           "features": names, "n_train": int(tr.sum()), "rounds": int(m.best_iteration),
           "gain": {k: float(g) for k, g in zip(names, m.feature_importance("gain"))},
           "test": scores(p[te], y[te]),
           "test_by_day": {d: scores(p[te & (day_of == d)], y[te & (day_of == d)]) for d in test_days if (te & (day_of == d)).sum()},
           "test_by_band": {b: scores(p[te & (v["t_in"] % 86400 // 3600 >= 0) & m_], y[te & m_])
                            for b, m_ in (("am_peak", _band(v, 6, 9)), ("day", _band(v, 9, 15)),
                                          ("pm_peak", _band(v, 15, 18)), ("evening", _band(v, 18, 24))) if (te & m_).sum() > 100}}
    if not holdout_agency:
        out["model"] = m
        out["stop_median_default"] = float(np.median(list(med.values())))
    return out


def _band(v: dict, h0: int, h1: int) -> np.ndarray:
    hour = ((v["t_in"] + 10 * 3600) % 86400) // 3600
    return (hour >= h0) & (hour < h1)


def transfer(model, days: list[str], threads: int, min_visits: int = 5, cols=None) -> dict:
    """Apply the Sydney model to Brisbane visits and rank the cell means against the capacity tracker.

    Cells are (route, stop, quarter hour) pooled over the weekdays given, because a week of data holds
    only a handful of trips per stop and quarter on any single weekday; the tracker's level for the
    same cell is its mean over Monday to Friday. Aggregate against aggregate, never a single visit
    against a typical-day forecast."""
    from scipy.stats import spearmanr
    v = load_visits("seq", days)
    ok = (v["dwell_s"] > 0) & (v["interpolated"] > 0)
    med = stop_medians(v, ok)                                     # Brisbane stops' own medians, as in Sydney
    X = features(v, med, cols, route_medians(v, ok))
    p = np.full(len(ok), np.nan, np.float32)
    p[ok] = model.predict(X[ok], num_iteration=model.best_iteration)
    local = v["t_in"] + 10 * 3600
    dow = ((local // 86400) + 3) % 7                              # 0 = Monday
    quarter = ((local % 86400) // 900).astype(int)
    weekday = ok & (dow < 5)
    cells: dict = defaultdict(list)
    for r, s, q, pp in zip(v["route"][weekday], v["stop_id"][weekday], quarter[weekday], p[weekday]):
        cells[(str(r), str(s), int(q))].append(float(pp))
    cap = np.load(ROOT / "data" / "aim2" / "capacity_table.npz", allow_pickle=False)
    acc: dict = defaultdict(list)
    for r, s, dt, q, l in zip(cap["route"], cap["stop"], cap["day_type"], cap["quarter"], cap["level"]):
        if int(dt) < 5:
            acc[(str(r), str(s), int(q))].append(int(l))
    level = {k: float(np.mean(x)) for k, x in acc.items()}
    keys = [k for k, vals in cells.items() if len(vals) >= min_visits and k in level]
    xs = np.array([np.mean(cells[k]) for k in keys]); ys = np.array([level[k] for k in keys])
    ns = np.array([len(cells[k]) for k in keys])
    band = np.where(ys < 0.5, 0, np.where(ys < 1.5, 1, 2))
    # Brisbane scale: cut the probability so the share of cells in each band equals the tracker's share.
    # An assumption, not a validation: the tracker's levels are typical loadings, ours is one week.
    cuts = {}
    if len(xs) > 100:
        share2 = float((band == 2).mean()); share1 = float((band == 1).mean())
        cuts = {"p_crowded": float(np.quantile(xs, 1 - share2)), "p_standing": float(np.quantile(xs, 1 - share2 - share1)),
                "tracker_share_level2": share2, "tracker_share_level1": share1}
        ours = np.where(xs >= cuts["p_crowded"], 2, np.where(xs >= cuts["p_standing"], 1, 0))
        agree = np.mean(ours == band); off_by_two = np.mean(np.abs(ours - band) == 2)
        cuts.update({"agreement": float(agree), "off_by_two": float(off_by_two),
                     "chance_agreement": float(sum(((band == l).mean()) ** 2 for l in (0, 1, 2)))})
    out = {"days": days, "visits_scored": int(ok.sum()), "weekday_visits": int(weekday.sum()), "cells": len(cells),
           "scale": cuts,
           "cells_matched": int(len(keys)), "visits_in_matched_cells": int(ns.sum()) if len(ns) else 0,
           "mean_p_by_level": {int(l): float(xs[band == l].mean()) for l in np.unique(band)},
           "n_by_level": {int(l): int((band == l).sum()) for l in np.unique(band)}}
    if len(xs) > 10:
        rho, pval = spearmanr(xs, ys)
        out["spearman"] = float(rho); out["p_value"] = float(pval)
        # the same thing with the cells' typical dwell alone, to see whether the model adds to its own input
        by_route: dict = defaultdict(lambda: ([], []))
        for k in keys:
            by_route[k[0]][0].append(np.mean(cells[k])); by_route[k[0]][1].append(level[k])
        rhos = [spearmanr(a, b)[0] for a, b in by_route.values() if len(a) >= 30 and len(set(b)) > 1]
        out["within_route_spearman_median"] = float(np.nanmedian(rhos)) if rhos else None
        out["routes_with_contrast"] = len(rhos)
        by_stop: dict = defaultdict(lambda: ([], []))
        for k in keys:
            by_stop[k[1]][0].append(np.mean(cells[k])); by_stop[k[1]][1].append(level[k])
        rhos_s = [spearmanr(a, b)[0] for a, b in by_stop.values() if len(a) >= 12 and len(set(b)) > 1]
        out["within_stop_spearman_median"] = float(np.nanmedian(rhos_s)) if rhos_s else None
        out["stops_with_contrast"] = len(rhos_s)
    return out


def _print_scores(label: str, s: dict) -> None:
    auc = f"{s['auc']:.3f}" if s.get("auc") is not None else "  n/a"
    print(f"  {label:34s} n {s['n']:>9,}  rate {100 * s['rate']:5.1f}%  Brier {s['brier']:.4f} (base {s['brier_base']:.4f})  "
          f"AUC {auc}  top-decile lift {s['lift_top_decile']:.2f}x")


def run_fit(a) -> int:
    import json as _json
    res_dir = ROOT / "data" / "aim2" / "results" / "occupancy-v1"; res_dir.mkdir(parents=True, exist_ok=True)
    print(f"SYDNEY fit by day: train {a.train_days[0]}..{a.train_days[-1]}, val {a.val_day}, test {a.test_days}")
    r = fit(a.train_days, a.val_day, a.test_days, None, a.threads)
    model = r.pop("model")
    _print_scores("all test days", r["test"])
    for d, s in r["test_by_day"].items():
        _print_scores(f"  {d}", s)
    for b, s in r["test_by_band"].items():
        _print_scores(f"  {b}", s)
    print("  reliability (mean p, observed rate, n) by decile: " + ", ".join(f"{p:.3f}/{o:.3f}" for p, o, _ in r["test"]["reliability"]))
    tot = sum(r["gain"].values()) or 1
    print("  gain share: " + ", ".join(f"{k} {100 * g / tot:.0f}%" for k, g in sorted(r["gain"].items(), key=lambda kv: -kv[1])))
    results = {"by_day": r}
    if a.holdout_agency:
        print(f"\nSYDNEY cross-operator: fit on every operator except {a.holdout_agency}, test on it")
        r2 = fit(a.train_days, a.val_day, a.test_days, a.holdout_agency, a.threads)
        _print_scores(f"operator {a.holdout_agency}", r2["test"])
        results["cross_operator"] = r2
    if a.transfer_days:
        results["transfer"] = run_transfer(model, a.transfer_days, a.threads)
    if a.ablation:
        results["ablation"] = {}
        for name, cols in VARIANTS.items():
            print(f"\nABLATION {name}: features {', '.join(cols)}")
            r3 = fit(a.train_days, a.val_day, a.test_days, None, a.threads, cols=cols)
            m3 = r3.pop("model")
            _print_scores("Sydney test days", r3["test"])
            t3 = transfer(m3, a.transfer_days, a.threads, cols=cols) if a.transfer_days else {}
            if "spearman" in t3:
                print(f"  Brisbane: Spearman over cells {t3['spearman']:+.3f}; within-route median {t3['within_route_spearman_median']:+.3f}; "
                      f"within-stop median {t3['within_stop_spearman_median']:+.3f}; mean P by level " +
                      ", ".join(f"{l} {p:.4f}" for l, p in t3["mean_p_by_level"].items()))
            results["ablation"][name] = {"fit": r3, "transfer": t3}
    model.save_model(str(res_dir / "no_seat_lgbm.txt"))
    (res_dir / "results.json").write_text(_json.dumps(results, indent=1, default=float))
    print(f"wrote {res_dir / 'results.json'}")
    return 0


def run_variant(a) -> int:
    """Fit one named feature set, transfer it, and publish it for the agent: the booster, its feature
    list, the Brisbane scale cuts and the numbers behind them go to results/occupancy-v1/crowding.json."""
    import json as _json
    res_dir = ROOT / "data" / "aim2" / "results" / "occupancy-v1"; res_dir.mkdir(parents=True, exist_ok=True)
    cols = {"full": FEATURES, "relative": FEATURES_REL, **VARIANTS}[a.variant]
    print(f"VARIANT {a.variant}: {', '.join(cols)}")
    r = fit(a.train_days, a.val_day, a.test_days, None, a.threads, cols=cols)
    model = r.pop("model")
    _print_scores("Sydney test days", r["test"])
    t = run_transfer(model, a.transfer_days, a.threads, cols=cols) if a.transfer_days else {}
    name = f"no_seat_lgbm_{a.variant}.txt"
    model.save_model(str(res_dir / name))
    cfg = {"variant": a.variant, "model_file": name, "features": list(cols), "trained_on": a.train_days,
           "sydney_test": {k: r["test"][k] for k in ("n", "rate", "brier", "brier_base", "auc")},
           "brisbane": {k: t.get(k) for k in ("cells_matched", "spearman", "within_route_spearman_median", "within_stop_spearman_median")},
           "scale": t.get("scale", {}), "written": datetime.now(TZ).isoformat(timespec="seconds")}
    (res_dir / "crowding.json").write_text(_json.dumps(cfg, indent=1, default=float))
    path = res_dir / "results.json"
    results = _json.loads(path.read_text()) if path.exists() else {}
    results.setdefault("variants", {})[a.variant] = {"fit": r, "transfer": t}
    path.write_text(_json.dumps(results, indent=1, default=float))
    print(f"wrote {res_dir / name} and crowding.json")
    return 0


def run_transfer(model, days: list[str], threads: int, cols=None) -> dict:
    print(f"\nBRISBANE transfer: {days[0]}..{days[-1]} weekdays against the capacity tracker")
    t = transfer(model, days, threads, cols=cols)
    print(f"  visits scored {t['visits_scored']:,} ({t['weekday_visits']:,} on weekdays); route-stop-quarter cells {t['cells']:,}, "
          f"matched to the tracker with 5+ visits {t['cells_matched']:,} ({t['visits_in_matched_cells']:,} visits)")
    print("  mean P(no seat) by tracker level: " + ", ".join(f"level {l} {p:.4f} (cells {t['n_by_level'][l]:,})"
                                                            for l, p in t["mean_p_by_level"].items()))
    if "spearman" in t:
        print(f"  Spearman over cells {t['spearman']:+.3f} (p {t['p_value']:.2g}); within-route median "
              f"{t['within_route_spearman_median']:+.3f} over {t['routes_with_contrast']} routes; within-stop median "
              f"{(t['within_stop_spearman_median'] if t['within_stop_spearman_median'] is not None else float('nan')):+.3f} "
              f"over {t['stops_with_contrast']} stops")
    if t.get("scale"):
        c = t["scale"]
        print(f"  Brisbane scale by quantile matching: standing from p {c['p_standing']:.3f}, crowded from p {c['p_crowded']:.3f} "
              f"(tracker shares {100 * c['tracker_share_level1']:.1f}% / {100 * c['tracker_share_level2']:.1f}%); "
              f"band agreement {100 * c['agreement']:.1f}% against chance {100 * c['chance_agreement']:.1f}%, off by two {100 * c['off_by_two']:.1f}%")
    return t


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--index", action="store_true", help="build the Sydney GTFS index")
    ap.add_argument("--dwell", action="store_true", help="extract stop visits with dwell")
    ap.add_argument("--city", choices=("nsw", "seq"), default="nsw")
    ap.add_argument("--date", default=datetime.now(TZ).strftime("%Y-%m-%d"))
    ap.add_argument("--dates", nargs="*", help="several days for --dwell")
    ap.add_argument("--fit", action="store_true", help="P(no seat) inside Sydney, then optionally transfer")
    ap.add_argument("--train-days", nargs="*", default=["2026-09-11", "2026-09-12", "2026-09-13", "2026-09-14", "2026-09-15", "2026-09-16"])
    ap.add_argument("--val-day", default="2026-09-17")
    ap.add_argument("--test-days", nargs="*", default=["2026-09-18", "2026-09-21", "2026-09-22"])
    ap.add_argument("--holdout-agency", default="2501", help="operator held out for the cross-operator test; '' to skip")
    ap.add_argument("--transfer-days", nargs="*", default=["2026-09-14", "2026-09-15", "2026-09-16", "2026-09-17", "2026-09-18"])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--transfer-only", action="store_true", help="reuse the saved Sydney model, redo the Brisbane step")
    ap.add_argument("--ablation", action="store_true", help="also fit and transfer without the dwell features, and with time only")
    ap.add_argument("--variant", choices=("full", "relative", "no_dwell", "relative_no_dwell", "time_only"),
                    help="fit this feature set only and publish it for the agent (crowding.json)")
    a = ap.parse_args()
    if a.fit:
        return run_fit(a)
    if a.variant:
        return run_variant(a)
    if a.transfer_only:
        import json as _json, lightgbm as lgb
        res_dir = ROOT / "data" / "aim2" / "results" / "occupancy-v1"
        model = lgb.Booster(model_file=str(res_dir / "no_seat_lgbm.txt"))
        t = run_transfer(model, a.transfer_days, a.threads)
        path = res_dir / "results.json"
        results = _json.loads(path.read_text()) if path.exists() else {}
        results["transfer"] = t
        path.write_text(_json.dumps(results, indent=1, default=float))
        return 0
    if a.index:
        build_index()
        return 0
    if a.dwell:
        for date in (a.dates or [a.date]):
            rows = dwell_nsw(date) if a.city == "nsw" else dwell_seq(date)
            save(rows, a.city, date)
        return 0
    return status()


if __name__ == "__main__":
    sys.exit(main())

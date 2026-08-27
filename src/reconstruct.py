"""
reconstruct.py - geofence arrival reconstruction (proposal Week 4 milestone).

Turns the collected VehiclePositions archive into OBSERVED arrival and
departure events, independent of any prediction:

    python reconstruct.py --build-gtfs      # once: index stop_times + stops
    python reconstruct.py --run --date 2026-08-26
    python reconstruct.py --run --all       # every service day in the archive
    python reconstruct.py --validate

Method follows Boudabbous et al.: a 100 m geofence around each scheduled stop,
ordered observation sequences along the trip, rule-based quality checks. GPS
fixes arrive every ~60 s, so a bus can cross the fence entirely between fixes;
crossing times are therefore interpolated along the segment between consecutive
fixes rather than read from the fixes themselves.

Arrival = interpolated time the trajectory ENTERS the fence.
Departure = interpolated time it LEAVES. At origin stops the vehicle sits
inside the fence through its layover, so the departure (exit) time is the
meaningful event there - this is what replaces the schedule-echo proxy that
made origin-stop punctuality unmeasurable from predictions alone.

Outputs land next to the archive (machine-local, never committed):
    gtfs_index.db   trip -> ordered stops with coords and scheduled times
    arrivals.db     observed(service_date, trip_id, stop_seq, ...)
"""

from __future__ import annotations

import argparse
import calendar
import csv
import io
import math
import sqlite3
import time
import zipfile
from pathlib import Path

import httpx
import numpy as np

from rtdata import COLLECTOR_DB

GTFS_URL = "https://gtfsrt.api.translink.com.au/GTFS/SEQ_GTFS.zip"
GTFS_DB = COLLECTOR_DB.parent / "gtfs_index.db"
ARRIVALS_DB = COLLECTOR_DB.parent / "arrivals.db"

FENCE_M = 100.0          # geofence radius (Boudabbous et al.)
SERVICE_DAY_CUTOVER = 4  # local hour; trips past midnight belong to the prior day
TZ_S = 10 * 3600         # Brisbane, no DST


# ------------------------------------------------------------------ gtfs index

def _hms_to_s(text: str) -> int:
    h, m, s = text.strip().split(":")
    return int(h) * 3600 + int(m) * 60 + int(s)   # h may exceed 23 in GTFS


def build_gtfs_index() -> None:
    """Download a fresh GTFS archive and index what reconstruction (and later
    plan_journey) needs: per-trip ordered stops with coords and scheduled
    times. stop_times.txt is 164 MB - this is the one-off startup indexing the
    kit tells you to do instead of parsing it inside a tool call."""
    t0 = time.time()
    zpath = GTFS_DB.parent / "SEQ_GTFS.zip"
    print("downloading GTFS ...", flush=True)
    with httpx.stream("GET", GTFS_URL, timeout=180.0, follow_redirects=True) as r:
        r.raise_for_status()
        with zpath.open("wb") as fh:
            for chunk in r.iter_bytes():
                fh.write(chunk)

    GTFS_DB.unlink(missing_ok=True)
    cx = sqlite3.connect(GTFS_DB)
    cx.executescript("""
        CREATE TABLE stops(stop_id TEXT PRIMARY KEY, name TEXT, lat REAL, lon REAL);
        CREATE TABLE trips(trip_id TEXT PRIMARY KEY, route_id TEXT, service_id TEXT);
        CREATE TABLE stop_times(trip_id TEXT, seq INT, stop_id TEXT,
                                arr_s INT, dep_s INT);
        CREATE TABLE calendar(service_id TEXT PRIMARY KEY, mon INT, tue INT, wed INT,
                              thu INT, fri INT, sat INT, sun INT,
                              start_date TEXT, end_date TEXT);
        CREATE TABLE calendar_dates(service_id TEXT, date TEXT, exception INT);
    """)
    z = zipfile.ZipFile(zpath)
    with z.open("stops.txt") as f:
        rows = [(r["stop_id"].strip(), r["stop_name"].strip(),
                 float(r["stop_lat"]), float(r["stop_lon"]))
                for r in csv.DictReader(io.TextIOWrapper(f, "utf-8-sig"))
                if r.get("stop_lat", "").strip()]
    cx.executemany("INSERT OR REPLACE INTO stops VALUES(?,?,?,?)", rows)
    with z.open("trips.txt") as f:
        cx.executemany("INSERT OR REPLACE INTO trips VALUES(?,?,?)",
                       ((r["trip_id"].strip(), r["route_id"].strip(), r["service_id"].strip())
                        for r in csv.DictReader(io.TextIOWrapper(f, "utf-8-sig"))))
    with z.open("calendar.txt") as f:
        cx.executemany("INSERT OR REPLACE INTO calendar VALUES(?,?,?,?,?,?,?,?,?,?)",
                       ((r["service_id"].strip(), *(int(r[d]) for d in
                         ("monday","tuesday","wednesday","thursday","friday","saturday","sunday")),
                         r["start_date"].strip(), r["end_date"].strip())
                        for r in csv.DictReader(io.TextIOWrapper(f, "utf-8-sig"))))
    with z.open("calendar_dates.txt") as f:
        cx.executemany("INSERT INTO calendar_dates VALUES(?,?,?)",
                       ((r["service_id"].strip(), r["date"].strip(), int(r["exception_type"]))
                        for r in csv.DictReader(io.TextIOWrapper(f, "utf-8-sig"))))
    with z.open("stop_times.txt") as f:
        batch = []
        for r in csv.DictReader(io.TextIOWrapper(f, "utf-8-sig")):
            batch.append((r["trip_id"].strip(), int(r["stop_sequence"]),
                          r["stop_id"].strip(),
                          _hms_to_s(r["arrival_time"]), _hms_to_s(r["departure_time"])))
            if len(batch) >= 100_000:
                cx.executemany("INSERT INTO stop_times VALUES(?,?,?,?,?)", batch)
                batch.clear()
        cx.executemany("INSERT INTO stop_times VALUES(?,?,?,?,?)", batch)
    cx.executescript("""
        CREATE INDEX st_trip ON stop_times(trip_id, seq);
        CREATE INDEX cd_svc ON calendar_dates(service_id, date);
        CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT);
    """)
    cx.execute("INSERT INTO meta VALUES('built_at', ?)", (str(int(time.time())),))
    cx.commit()
    n, = cx.execute("SELECT COUNT(*) FROM stop_times").fetchone()
    print(f"indexed {n:,} stop_times rows -> {GTFS_DB}  ({time.time()-t0:.0f}s)")
    cx.close()


# --------------------------------------------------------------- reconstruction

def _trip_stops(gx: sqlite3.Connection, trip_id: str):
    rows = gx.execute("""
        SELECT st.seq, st.stop_id, s.lat, s.lon, st.arr_s, st.dep_s
        FROM stop_times st JOIN stops s ON s.stop_id = st.stop_id
        WHERE st.trip_id = ? ORDER BY st.seq""", (trip_id,)).fetchall()
    return rows or None


def _service_date(obs_ts: int) -> str:
    t = time.gmtime(obs_ts + TZ_S - SERVICE_DAY_CUTOVER * 3600)
    return f"{t.tm_year:04d}-{t.tm_mon:02d}-{t.tm_mday:02d}"


def _midnight_epoch(service_date: str) -> int:
    y, m, d = map(int, service_date.split("-"))
    return calendar.timegm((y, m, d, 0, 0, 0)) - TZ_S


def _reconstruct_trip(ts, lat, lon, stops):
    """Match one trip-day's GPS trace against its scheduled stops.

    Returns (seq, stop_id, t_arr, t_dep, min_dist, sched_arr_s, sched_dep_s)
    per matched stop, monotone in time along the stop sequence.
    """
    if len(ts) < 2:
        return []
    lat0 = float(np.mean(lat))
    kx = 111_320.0 * math.cos(math.radians(lat0))
    ky = 110_540.0
    px = (lon - lon[0]) * kx
    py = (lat - lat[0]) * ky

    out = []
    for seq, stop_id, slat, slon, arr_s, dep_s in stops:
        sx = (slon - lon[0]) * kx
        sy = (slat - lat[0]) * ky
        # closest approach of each inter-fix segment to the stop
        ax, ay = px[:-1], py[:-1]
        dx, dy = np.diff(px), np.diff(py)
        seg2 = dx * dx + dy * dy
        u = np.clip(((sx - ax) * dx + (sy - ay) * dy) / np.where(seg2 > 0, seg2, 1), 0, 1)
        cx_ = ax + u * dx
        cy_ = ay + u * dy
        d = np.hypot(cx_ - sx, cy_ - sy)
        i = int(np.argmin(d))
        dist = float(d[i])
        if dist > FENCE_M:
            continue
        # fence entry: walk back while segments stay within the fence
        j0, j1 = i, i
        while j0 > 0 and d[j0 - 1] <= FENCE_M:
            j0 -= 1
        while j1 < len(d) - 1 and d[j1 + 1] <= FENCE_M:
            j1 += 1
        t_arr = ts[j0] + float(u[j0]) * (ts[j0 + 1] - ts[j0])
        t_dep = ts[j1] + float(u[j1]) * (ts[j1 + 1] - ts[j1])
        out.append((seq, stop_id, t_arr, max(t_dep, t_arr), int(dist), arr_s, dep_s))

    # ordered-observation rule: arrival times must advance with stop_seq
    out.sort(key=lambda r: r[0])
    kept, last_t = [], -1.0
    for row in out:
        if row[2] >= last_t - 1:
            kept.append(row)
            last_t = row[2]
    return kept


def run(dates: list[str] | None, all_days: bool) -> None:
    src = sqlite3.connect(f"file:{COLLECTOR_DB}?mode=ro", uri=True, timeout=30)
    gx = sqlite3.connect(f"file:{GTFS_DB}?mode=ro", uri=True)
    out = sqlite3.connect(ARRIVALS_DB)
    out.executescript("""
        CREATE TABLE IF NOT EXISTS observed(
            service_date TEXT, trip_id TEXT, route_key TEXT, seq INT, stop_id TEXT,
            t_arr REAL, t_dep REAL, min_dist_m INT, sched_arr INT, sched_dep INT,
            PRIMARY KEY(service_date, trip_id, seq));
        CREATE INDEX IF NOT EXISTS ob_stop ON observed(stop_id);
    """)

    if all_days:
        lo, hi = src.execute("SELECT MIN(obs_ts), MAX(obs_ts) FROM vpos").fetchone()
        dates = sorted({_service_date(t) for t in range(lo, hi, 6 * 3600)})
    total_trips = total_rows = no_sched = 0
    route_cache: dict[str, str] = {}

    def route_key_of(trip_id: str) -> str:
        if trip_id not in route_cache:
            row = gx.execute("SELECT route_id FROM trips WHERE trip_id=?", (trip_id,)).fetchone()
            route_cache[trip_id] = row[0].split("-", 1)[0].upper() if row else ""
        return route_cache[trip_id]

    for date in dates:
        t0 = time.time()
        mid = _midnight_epoch(date)
        lo = mid + SERVICE_DAY_CUTOVER * 3600
        hi = lo + 24 * 3600
        cur = src.execute("""
            SELECT trip_id, obs_ts, lat, lon FROM vpos INDEXED BY ix_vpos_ts
            WHERE obs_ts >= ? AND obs_ts < ? AND trip_id != ''
              AND lat IS NOT NULL ORDER BY trip_id, obs_ts""", (lo, hi))
        rows_out, trips, cur_trip, buf = [], 0, None, []

        def flush():
            nonlocal trips, no_sched
            if cur_trip is None or len(buf) < 2:
                return
            stops = _trip_stops(gx, cur_trip)
            if not stops:
                no_sched += 1
                return
            trips += 1
            a = np.asarray(buf, dtype=np.float64)
            rk = route_key_of(cur_trip)
            for seq, stop_id, t_arr, t_dep, dist, arr_s, dep_s in _reconstruct_trip(
                    a[:, 0], a[:, 1], a[:, 2], stops):
                rows_out.append((date, cur_trip, rk, seq, stop_id,
                                 round(t_arr, 1), round(t_dep, 1), dist,
                                 mid + arr_s, mid + dep_s))

        for trip_id, ots, la, lo_ in cur:
            if trip_id != cur_trip:
                flush()
                cur_trip, buf = trip_id, []
            buf.append((ots, la, lo_))
        flush()

        out.executemany("INSERT OR REPLACE INTO observed VALUES(?,?,?,?,?,?,?,?,?,?)",
                        rows_out)
        out.commit()
        total_trips += trips
        total_rows += len(rows_out)
        print(f"{date}: {trips:,} trips -> {len(rows_out):,} observed stop events"
              f"  ({time.time()-t0:.0f}s)", flush=True)

    print(f"\ntotal: {total_trips:,} trips, {total_rows:,} events; "
          f"{no_sched:,} RT trips had no static schedule match -> {ARRIVALS_DB}")
    src.close(); gx.close(); out.close()


# ------------------------------------------------------------------ validation

def validate() -> None:
    cx = sqlite3.connect(ARRIVALS_DB)
    cx.execute("ATTACH DATABASE ? AS arc", (str(COLLECTOR_DB),))
    n, = cx.execute("SELECT COUNT(*) FROM observed").fetchone()
    print(f"observed events: {n:,}")

    print("\n[1] punctuality from OBSERVED arrivals (delay = t_arr - sched_arr)")
    for label, where in [
        ("all stops", "seq > 1"),
        ("origin departures (t_dep - sched_dep)", "seq = 1"),
    ]:
        col = "t_dep - sched_dep" if "origin" in label else "t_arr - sched_arr"
        row = cx.execute(f"""
            SELECT COUNT(*),
                   SUM(({col}) BETWEEN -120 AND 300),
                   SUM(({col}) BETWEEN -60 AND 300)
            FROM observed WHERE {where} AND ABS({col}) < 3600""").fetchone()
        if row[0]:
            print(f"  {label:38} n={row[0]:>9,}  "
                  f"on-time(-2/+5)={100*row[1]/row[0]:.1f}%  (-1/+5)={100*row[2]/row[0]:.1f}%")

    print("\n[2] proxy audit: final-prediction vs observed arrival, mid-route")
    row = cx.execute("""
        WITH f AS (SELECT trip_id, stop_seq, MAX(obs_ts) t_last
                   FROM arc.stu_rev WHERE obs_ts >= (SELECT MIN(t_arr)-3600 FROM observed)
                   GROUP BY trip_id, stop_seq),
        j AS (SELECT o.t_arr - fp.pred_arrival AS gap
              FROM observed o
              JOIN f ON f.trip_id = o.trip_id AND f.stop_seq = o.seq
              JOIN arc.stu_rev fp ON fp.trip_id = f.trip_id AND fp.stop_seq = f.stop_seq
                                 AND fp.obs_ts = f.t_last
              WHERE o.seq > 1 AND ABS(o.t_arr - fp.pred_arrival) < 1800)
        SELECT COUNT(*), AVG(gap), AVG(ABS(gap)) FROM j""").fetchone()
    if row[0]:
        print(f"  matched visits={row[0]:,}  mean gap={row[1]:+.0f}s  mean |gap|={row[2]:.0f}s")
        print("  (small |gap| validates the v0 proxy mid-route; origin rows excluded)")
    cx.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--build-gtfs", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--date", action="append", help="service date YYYY-MM-DD")
    ap.add_argument("--all", action="store_true", help="every day in the archive")
    ap.add_argument("--validate", action="store_true")
    args = ap.parse_args()
    if args.build_gtfs:
        build_gtfs_index()
    if args.run:
        run(args.date, args.all)
    if args.validate:
        validate()
    if not (args.build_gtfs or args.run or args.validate):
        ap.print_help()

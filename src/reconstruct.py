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
import os
import sqlite3
import time
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import numpy as np

from rtdata import COLLECTOR_DB, GTFS_DB

GTFS_URL = "https://gtfsrt.api.translink.com.au/GTFS/SEQ_GTFS.zip"
ARRIVALS_DB = COLLECTOR_DB.parent / "arrivals.db"

FENCE_M = 100.0          # geofence radius (Boudabbous et al.)
SERVICE_DAY_CUTOVER = 4  # local hour; trips past midnight belong to the prior day
TZ_S = 10 * 3600         # Brisbane, no DST


# ------------------------------------------------------------------ gtfs index

def _hms_to_s(text: str) -> int:
    h, m, s = text.strip().split(":")
    return int(h) * 3600 + int(m) * 60 + int(s)   # h may exceed 23 in GTFS


PKG_DIR = GTFS_DB.parent / "gtfs_packages"      # created on first build when missing
MAX_PACKAGES = 6


def _packages() -> list[Path]:
    """Kept GTFS archives, newest first (SEQ_GTFS_<upstream stamp>.zip)."""
    PKG_DIR.mkdir(parents=True, exist_ok=True)
    return sorted(PKG_DIR.glob("SEQ_GTFS_*.zip"), reverse=True)[:MAX_PACKAGES]


def _stamp_local_date(zpath: Path) -> str:
    """Package stamp (UTC) -> Brisbane calendar date YYYYMMDD it took effect."""
    stamp = zpath.stem.split("_")[-1]             # 20260901T1933
    dt = datetime.strptime(stamp, "%Y%m%dT%H%M").replace(tzinfo=timezone.utc)
    return (dt + timedelta(hours=10)).strftime("%Y%m%d")


def _ingest(cx: sqlite3.Connection, zpath: Path, valid_until: str | None) -> tuple[int, int]:
    """Load one package. Rows already present from a newer package are kept;
    an older package only fills in the trips the newer one dropped, and its
    calendars are clamped to the day before the newer package took effect so
    superseded services never look active."""
    known_trips = {t for t, in cx.execute("SELECT trip_id FROM trips")}
    known_svc = {sid for sid, in cx.execute("SELECT service_id FROM calendar")}
    z = zipfile.ZipFile(zpath)

    def rd(name):
        return csv.DictReader(io.TextIOWrapper(z.open(name), "utf-8-sig"))

    cx.executemany("INSERT OR IGNORE INTO stops VALUES(?,?,?,?)",
                   ((r["stop_id"].strip(), r["stop_name"].strip(),
                     float(r["stop_lat"]), float(r["stop_lon"]))
                    for r in rd("stops.txt") if r.get("stop_lat", "").strip()))
    new_trips = [(r["trip_id"].strip(), r["route_id"].strip(), r["service_id"].strip())
                 for r in rd("trips.txt") if r["trip_id"].strip() not in known_trips]
    cx.executemany("INSERT OR IGNORE INTO trips VALUES(?,?,?)", new_trips)
    added = {t for t, _, _ in new_trips}
    cal = []
    for r in rd("calendar.txt"):
        sid = r["service_id"].strip()
        if sid in known_svc:
            continue
        end = r["end_date"].strip()
        if valid_until and end > valid_until:
            end = valid_until
        cal.append((sid, *(int(r[d]) for d in
                    ("monday","tuesday","wednesday","thursday","friday","saturday","sunday")),
                    r["start_date"].strip(), end))
    cx.executemany("INSERT OR IGNORE INTO calendar VALUES(?,?,?,?,?,?,?,?,?,?)", cal)
    cx.executemany("INSERT INTO calendar_dates VALUES(?,?,?)",
                   ((r["service_id"].strip(), r["date"].strip(), int(r["exception_type"]))
                    for r in rd("calendar_dates.txt")
                    if r["service_id"].strip() not in known_svc
                    and not (valid_until and r["date"].strip() > valid_until)))
    n_st, batch = 0, []
    for r in rd("stop_times.txt"):
        if r["trip_id"].strip() not in added:
            continue
        batch.append((r["trip_id"].strip(), int(r["stop_sequence"]), r["stop_id"].strip(),
                      _hms_to_s(r["arrival_time"]), _hms_to_s(r["departure_time"])))
        if len(batch) >= 100_000:
            cx.executemany("INSERT INTO stop_times VALUES(?,?,?,?,?)", batch)
            n_st += len(batch); batch.clear()
    cx.executemany("INSERT INTO stop_times VALUES(?,?,?,?,?)", batch)
    return len(added), n_st + len(batch)


def build_gtfs_index(download: bool = True, out: Path | None = None) -> None:
    """Index the union of the kept GTFS packages (newest wins) for
    reconstruction and plan_journey. Translink republishes every few days and
    drops superseded service ids, so a single current package cannot
    reconstruct last week: 13-30% of trips on 27-30 Aug 2026 were only in the
    18 Aug package. stop_times.txt is 164 MB - this is the one-off startup
    indexing the kit tells you to do instead of parsing it inside a tool call.

    `out` writes the finished index to another path instead of GTFS_DB (the
    agent's in-process refresh builds beside the live index and swaps it in
    itself, see router.reload_index); the packages folder is the same."""
    t0 = time.time()
    target = Path(out) if out else GTFS_DB
    PKG_DIR.mkdir(parents=True, exist_ok=True)
    if download:
        print("downloading GTFS ...", flush=True)
        ztmp = PKG_DIR / "SEQ_GTFS.part"
        with httpx.stream("GET", GTFS_URL, timeout=180.0, follow_redirects=True) as r:
            r.raise_for_status()
            lm = r.headers.get("last-modified", "")
            with ztmp.open("wb") as fh:
                for chunk in r.iter_bytes():
                    fh.write(chunk)
        from email.utils import parsedate_to_datetime
        try:
            up = parsedate_to_datetime(lm).astimezone(timezone.utc)
        except (TypeError, ValueError):
            up = datetime.now(timezone.utc)
        zpath = PKG_DIR / f"SEQ_GTFS_{up.strftime('%Y%m%dT%H%M')}.zip"
        os.replace(ztmp, zpath)
        os.utime(zpath, (up.timestamp(), up.timestamp()))
    zips = _packages()
    if not zips:
        raise SystemExit(f"no GTFS packages in {PKG_DIR}")

    # Build beside the live index and swap it in atomically: the agent
    # container reads gtfs_index.db through a read-only bind mount and must
    # never see a half-written file.
    tmp_db = target.with_name(target.name + ".tmp")
    tmp_db.unlink(missing_ok=True)
    cx = sqlite3.connect(tmp_db)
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
    used = []
    valid_until = None
    for zpath in zips:                          # newest first
        n_trips, n_st = _ingest(cx, zpath, valid_until)
        used.append(zpath.name)
        print(f"  {zpath.name}: +{n_trips:,} trips, +{n_st:,} stop_times"
              + (f" (valid to {valid_until})" if valid_until else " (current)"), flush=True)
        eff = _stamp_local_date(zpath)          # older packages stop the day before this one
        valid_until = (datetime.strptime(eff, "%Y%m%d") - timedelta(days=1)).strftime("%Y%m%d")
    cx.executescript("""
        CREATE INDEX st_trip ON stop_times(trip_id, seq);
        CREATE INDEX cd_svc ON calendar_dates(service_id, date);
        CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT);
    """)
    cx.execute("INSERT INTO meta VALUES('built_at', ?)", (str(int(time.time())),))
    cx.execute("INSERT INTO meta VALUES('packages', ?)", (",".join(used),))
    cx.commit()
    n, = cx.execute("SELECT COUNT(*) FROM stop_times").fetchone()
    cx.close()
    os.replace(tmp_db, target)
    print(f"indexed {n:,} stop_times rows from {len(used)} package(s) -> {target}  "
          f"({time.time()-t0:.0f}s)", flush=True)


def package_last_modified() -> float:
    """Epoch seconds of Translink's current GTFS package (HTTP HEAD, Last-Modified).
    Raises on network failure or a missing header; the caller decides what a failed
    check means (refresh_gtfs_index keeps the index, the agent logs and retries later)."""
    from email.utils import parsedate_to_datetime
    head = httpx.head(GTFS_URL, timeout=30.0, follow_redirects=True)
    head.raise_for_status()
    return parsedate_to_datetime(head.headers["last-modified"]).timestamp()


def refresh_gtfs_index() -> bool:
    """Rebuild only when Translink has republished GTFS since the local copy
    was fetched. Translink reissues the archive every few days (new service
    ids appear in the live feed within hours), so a stale index quietly turns
    'scheduled_next' and plan_journey into fiction. Returns True if rebuilt."""
    from email.utils import parsedate_to_datetime
    newest = _packages()[:1]
    try:
        head = httpx.head(GTFS_URL, timeout=30.0, follow_redirects=True)
        upstream = parsedate_to_datetime(head.headers["last-modified"]).timestamp()
    except Exception as exc:                      # no network: keep what we have
        print(f"upstream check failed ({exc}); keeping current index")
        return False
    local = newest[0].stat().st_mtime if newest else 0.0
    if GTFS_DB.exists() and upstream <= local:
        print(f"GTFS index up to date (upstream {time.strftime('%Y-%m-%d %H:%M', time.localtime(upstream))})")
        return False
    build_gtfs_index(download=True)
    return True


# --------------------------------------------------------------- reconstruction

class CausalTripReplay:
    """First confirmed visits, consuming GPS fixes in availability order.

    Unlike the retrospective closest-pass matcher below, a later/better pass
    cannot replace an emitted visit. Coordinates depend only on static stops,
    never the mean latitude of a trace that can grow in the future. A visit
    settles only when a subsequent segment lies wholly outside its fence;
    its availability is that segment's END fix availability, not the preceding
    near-fence fix. An unfinished visit is never emitted.

    Interpolated times retain the existing closest-approach proxy; this repairs
    information timing, not the separate accuracy of GPS ground-truth labels.
    """
    def __init__(self, stops):
        self.stops = sorted(stops)
        self.lat0, self.lon0 = self.stops[0][2:4]
        self.kx = 111_320.0 * math.cos(math.radians(self.lat0))
        self.sx = np.array([(s[3] - self.lon0) * self.kx for s in self.stops])
        self.sy = np.array([(s[2] - self.lat0) * 110_540.0 for s in self.stops])
        self.seq = np.array([s[0] for s in self.stops])
        n = len(self.stops)
        self.active = np.zeros(n, bool)
        self.done = np.zeros(n, bool)
        self.arr = np.zeros(n)
        self.dep = np.zeros(n)
        self.dist = np.full(n, np.inf)
        self.prev = None
        self.last_available = -np.inf
        self.last_seq, self.last_arr = -np.inf, -np.inf

    def push(self, ts, lat, lon, available_at):
        if not np.isfinite([ts, lat, lon, available_at]).all() or available_at < ts:
            raise ValueError("GPS fix needs finite coordinates and availability >= observation time")
        if available_at < self.last_available or (self.prev is not None and ts < self.prev[0]):
            raise ValueError("GPS replay must be in chronological availability order")
        # Multiple vehicles may claim a trip in one poll. Keep its first fix,
        # with archive rowid providing the same deterministic tie-break live/offline.
        if self.prev is not None and ts == self.prev[0]:
            return []
        x, y = (lon - self.lon0) * self.kx, (lat - self.lat0) * 110_540.0
        prev = self.prev
        self.prev = (ts, x, y)
        self.last_available = available_at
        if prev is None:
            return []
        pt, px, py = prev
        dx, dy = x - px, y - py
        seg2 = dx * dx + dy * dy
        u = np.clip(((self.sx - px) * dx + (self.sy - py) * dy) / (seg2 or 1), 0, 1)
        dist = np.hypot(px + u * dx - self.sx, py + u * dy - self.sy)
        near = (dist <= FENCE_M) & ~self.done
        closed = self.active & ~near
        emitted = []
        for i in np.flatnonzero(closed):
            seq, sid, _, _, arr_s, dep_s = self.stops[i]
            if seq > self.last_seq and self.arr[i] >= self.last_arr - 1:
                emitted.append((seq, sid, float(self.arr[i]), float(self.dep[i]),
                                int(self.dist[i]), arr_s, dep_s, float(available_at), True))
                self.last_seq, self.last_arr = seq, self.arr[i]
        self.done |= closed | (self.seq <= self.last_seq)
        self.active[self.done] = False
        near &= ~self.done
        first = near & ~self.active
        at = pt + u * (ts - pt)
        self.arr[first] = at[first]
        self.dep[near] = at[near]
        self.dist[near] = np.minimum(self.dist[near], dist[near])
        self.active |= near
        return emitted


def stream(interval: int = 60) -> None:
    """Live counterpart of Aim 2's chronological GPS replay.

    Replay today's prefix on startup, then process only new fixes. First
    confirmed events are immutable; t_known is this process's publication
    time, never a backdated GPS timestamp. Offline feature replay uses the
    same matcher with conservative archive-availability times (see history.py),
    not a claim to reproduce this process's actual historical uptime/latency.
    """
    gx = sqlite3.connect(f"file:{GTFS_DB}?mode=ro", uri=True)
    out = _open_arrivals()
    src = sqlite3.connect(f"file:{COLLECTOR_DB}?mode=ro", uri=True, timeout=30)
    states: dict[tuple, CausalTripReplay] = {}
    stops_cache: dict[str, list | None] = {}
    route_cache: dict[str, str] = {}
    today = _service_date(int(time.time()))
    last_ts = _midnight_epoch(today) + SERVICE_DAY_CUTOVER * 3600 - 1
    print(f"stream: warming up from {time.strftime('%H:%M:%S', time.localtime(last_ts))}", flush=True)
    while True:
        t0 = time.time(); now = int(t0)
        rows = src.execute("""
            SELECT obs_ts, trip_id, lat, lon FROM vpos INDEXED BY ix_vpos_ts
            WHERE obs_ts > ? AND obs_ts <= ? AND trip_id != '' AND lat IS NOT NULL
              AND lon IS NOT NULL
            ORDER BY obs_ts, rowid""", (last_ts, now)).fetchall()
        touched = set()
        new_rows = []
        for ots, trip, la, lo in rows:
            touched.add(trip)
            last_ts = max(last_ts, ots)
            if trip not in stops_cache:
                stops_cache[trip] = _trip_stops(gx, trip)
                row = gx.execute("SELECT route_id FROM trips WHERE trip_id=?", (trip,)).fetchone()
                route_cache[trip] = row[0].split("-", 1)[0].upper() if row else ""
            stops = stops_cache[trip]
            if not stops:
                continue
            date = _service_date(ots)
            key = (date, trip)
            if key not in states:
                states[key] = CausalTripReplay(stops)
            for seq, stop_id, t_arr, t_dep, dist, arr_s, dep_s, _, _ in states[key].push(
                    ots, la, lo, time.time()):
                mid = _midnight_epoch(date)
                new_rows.append((date, trip, route_cache[trip], seq, stop_id,
                                 round(t_arr, 1), round(t_dep, 1), dist,
                                 mid + arr_s, mid + dep_s))
        if new_rows:
            published_at = time.time()
            out.executemany("INSERT OR IGNORE INTO observed VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                            [(*row, published_at) for row in new_rows])
            out.commit()
        # Do not reset a trip after a GPS gap: that would allow a later pass
        # to replace its first visit. State is scoped to a service day.
        # Use the last consumed fix's day, not wall time: a collector backlog
        # can still deliver the previous day's remaining fixes after 04:00.
        processed_day = _service_date(last_ts)
        states = {k: v for k, v in states.items() if k[0] >= processed_day}
        active_trips = {trip for _, trip in states}
        stops_cache = {k: v for k, v in stops_cache.items() if k in active_trips}
        route_cache = {k: v for k, v in route_cache.items() if k in active_trips}
        print(f"{time.strftime('%H:%M:%S')} fixes {len(rows):,}  trips {len(touched):,}  "
              f"new events {len(new_rows):,}  active {len(states):,}  ({time.time()-t0:.1f}s)", flush=True)
        time.sleep(max(0.0, interval - (time.time() - t0)))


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

    Returns (seq, stop_id, t_arr, t_dep, min_dist, sched_arr_s, sched_dep_s,
    known_ts, settled) per matched stop, monotone in time along the stop
    sequence. This is a RETROSPECTIVE label matcher, not a feature generator:
    the closest pass can change with future GPS. The final two values describe
    the matched segment end and whether a later outside segment exists; they
    are NOT point-in-time availability. Use CausalTripReplay for live/history.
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
        out.append((seq, stop_id, t_arr, max(t_dep, t_arr), int(dist), arr_s, dep_s,
                    float(ts[j1 + 1]), j1 < len(d) - 1))

    # ordered-observation rule: arrival times must advance with stop_seq
    out.sort(key=lambda r: r[0])
    kept, last_t = [], -1.0
    for row in out:
        if row[2] >= last_t - 1:
            kept.append(row)
            last_t = row[2]
    return kept


def _open_arrivals() -> sqlite3.Connection:
    """arrivals.db with the current schema; adds t_known to older files."""
    out = sqlite3.connect(ARRIVALS_DB, timeout=60)
    out.execute("PRAGMA journal_mode=WAL")
    out.executescript("""
        CREATE TABLE IF NOT EXISTS observed(
            service_date TEXT, trip_id TEXT, route_key TEXT, seq INT, stop_id TEXT,
            t_arr REAL, t_dep REAL, min_dist_m INT, sched_arr INT, sched_dep INT,
            t_known REAL,
            PRIMARY KEY(service_date, trip_id, seq));
        CREATE INDEX IF NOT EXISTS ob_stop ON observed(stop_id);
        CREATE INDEX IF NOT EXISTS ob_route_stop ON observed(route_key, stop_id);
    """)
    if "t_known" not in {c[1] for c in out.execute("PRAGMA table_info(observed)")}:
        out.execute("ALTER TABLE observed ADD COLUMN t_known REAL")
    out.execute("CREATE INDEX IF NOT EXISTS ob_known ON observed(t_known)")
    out.commit()
    return out


def run(dates: list[str] | None, all_days: bool) -> None:
    src = sqlite3.connect(f"file:{COLLECTOR_DB}?mode=ro", uri=True, timeout=30)
    gx = sqlite3.connect(f"file:{GTFS_DB}?mode=ro", uri=True)
    out = _open_arrivals()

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
            for seq, stop_id, t_arr, t_dep, dist, arr_s, dep_s, _, _ in _reconstruct_trip(
                    a[:, 0], a[:, 1], a[:, 2], stops):
                rows_out.append((date, cur_trip, rk, seq, stop_id,
                                 round(t_arr, 1), round(t_dep, 1), dist,
                                 mid + arr_s, mid + dep_s, None))

        for trip_id, ots, la, lo_ in cur:
            if trip_id != cur_trip:
                flush()
                cur_trip, buf = trip_id, []
            buf.append((ots, la, lo_))
        flush()

        # Batch labels have no observed publication timestamp. In particular,
        # never overwrite a first live publication with a hindsight estimate.
        out.executemany("""INSERT INTO observed VALUES(?,?,?,?,?,?,?,?,?,?,?)
            ON CONFLICT(service_date, trip_id, seq) DO UPDATE SET
                route_key=excluded.route_key, stop_id=excluded.stop_id,
                t_arr=excluded.t_arr, t_dep=excluded.t_dep, min_dist_m=excluded.min_dist_m,
                sched_arr=excluded.sched_arr, sched_dep=excluded.sched_dep
            WHERE observed.t_known IS NULL""", rows_out)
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
    ap.add_argument("--refresh", action="store_true",
                    help="rebuild the GTFS index only if Translink republished it")
    ap.add_argument("--offline", action="store_true",
                    help="with --build-gtfs: index the kept packages without downloading")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--date", action="append", help="service date YYYY-MM-DD")
    ap.add_argument("--all", action="store_true", help="every day in the archive")
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--stream", action="store_true",
                    help="run continuously: near-real-time reconstruction with t_known stamps")
    ap.add_argument("--interval", type=int, default=60)
    args = ap.parse_args()
    if args.build_gtfs:
        build_gtfs_index(download=not args.offline)
    if args.refresh:
        refresh_gtfs_index()
    if args.run:
        run(args.date, args.all)
    if args.validate:
        validate()
    if args.stream:
        stream(args.interval)
    if not (args.build_gtfs or args.refresh or args.run or args.validate or args.stream):
        ap.print_help()

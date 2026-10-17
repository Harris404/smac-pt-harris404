"""
router.py - RAPTOR journey planning over the indexed GTFS timetable.

Round-based public transit routing (Delling, Pajor and Werneck): round k finds
the fastest way to every stop using at most k-1 transfers, scanning each route
pattern at most once per round - no Dijkstra, no priority queue. The natural
output is the Pareto set over (arrival time, number of transfers), which is
exactly what plan_journey returns.

The timetable for one service day is assembled from gtfs_index.db (built by
reconstruct.py --build-gtfs) on first use and cached in memory - this is the
startup indexing the kit mandates instead of parsing the 164 MB stop_times.txt
inside a tool call. Assembly takes a few seconds; queries after that are
milliseconds.

Assumptions, stated rather than hidden: trips within a pattern are assumed
FIFO (no overtaking within an identical stop sequence); footpaths connect
stops within WALK_RADIUS_M at WALK_SPEED_MS plus a fixed buffer; queries
before the 4 am service-day cutover are answered against the previous
service day, matching how GTFS times past 24:00 work.
"""

from __future__ import annotations

import datetime as _dt
import math
import os
import re
import sqlite3
import threading
import time
from pathlib import Path

import numpy as np

from rtdata import COLLECTOR_DB, GTFS_DB


TZ_S = 10 * 3600
SERVICE_DAY_CUTOVER = 4          # hours; matches reconstruct.py
MAX_ROUNDS = 4                   # at most 3 transfers
WALK_RADIUS_M = 250.0            # footpath range between stops
WALK_SPEED_MS = 1.3              # conservative walking speed
WALK_BUFFER_S = 30               # crossing roads, finding the platform
INF = float("inf")

_WEEKDAY_COLS = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]


def _local(ts: float) -> time.struct_time:
    return time.gmtime(ts + TZ_S)


def service_context(when_ts: float) -> tuple[str, int]:
    """(service_date YYYYMMDD, seconds since that service day's midnight).

    Before the 4 am cutover the query belongs to the previous service day,
    where the timetable expresses these times as 24:00+.
    """
    t = _local(when_ts)
    secs = t.tm_hour * 3600 + t.tm_min * 60 + t.tm_sec
    if t.tm_hour < SERVICE_DAY_CUTOVER:
        prev = _local(when_ts - 86400)
        return f"{prev.tm_year:04d}{prev.tm_mon:02d}{prev.tm_mday:02d}", secs + 86400
    return f"{t.tm_year:04d}{t.tm_mon:02d}{t.tm_mday:02d}", secs


# ------------------------------------------------------------------ timetable

class Timetable:
    """One service day, arranged the way RAPTOR wants it."""

    def __init__(self, service_date: str, db: Path | None = None):
        self.service_date = service_date
        gx = sqlite3.connect(f"file:{db or GTFS_DB}?mode=ro", uri=True)

        # Which services run on this date: calendar bitmap plus exceptions.
        y, m, d = int(service_date[:4]), int(service_date[4:6]), int(service_date[6:])
        weekday = _WEEKDAY_COLS[_dt.date(y, m, d).weekday()]
        active = {sid for sid, in gx.execute(
            f"SELECT service_id FROM calendar WHERE {weekday}=1 AND start_date<=? AND end_date>=?",
            (service_date, service_date))}
        for sid, exc in gx.execute(
                "SELECT service_id, exception FROM calendar_dates WHERE date=?", (service_date,)):
            (active.add if exc == 1 else active.discard)(sid)

        trip_route = {}
        for trip_id, route_id, service_id in gx.execute(
                "SELECT trip_id, route_id, service_id FROM trips"):
            if service_id in active:
                trip_route[trip_id] = route_id.split("-", 1)[0].upper()
        self.trip_ids: set[str] = set(trip_route)      # trips running this day
        self.built_at = int((gx.execute(
            "SELECT value FROM meta WHERE key='built_at'").fetchone() or (0,))[0])

        # Stops universe (index everything; unused stops cost nothing).
        self.stop_ids: list[str] = []
        self.stop_names: list[str] = []
        lats: list[float] = []
        lons: list[float] = []
        self.idx: dict[str, int] = {}
        for stop_id, name, lat, lon in gx.execute("SELECT stop_id, name, lat, lon FROM stops"):
            self.idx[stop_id] = len(self.stop_ids)
            self.stop_ids.append(stop_id)
            self.stop_names.append(name)
            lats.append(lat)
            lons.append(lon)
        self.lat = np.asarray(lats)
        self.lon = np.asarray(lons)

        # Group this day's trips into patterns (identical stop sequences).
        by_trip: dict[str, list] = {}
        for trip_id, seq, stop_id, arr_s, dep_s in gx.execute(
                "SELECT trip_id, seq, stop_id, arr_s, dep_s FROM stop_times ORDER BY trip_id, seq"):
            if trip_id in trip_route:
                by_trip.setdefault(trip_id, []).append((self.idx[stop_id], arr_s, dep_s))
        gx.close()

        raw: dict[tuple, list] = {}
        for trip_id, rows in by_trip.items():
            key = tuple(r[0] for r in rows)
            raw.setdefault(key, []).append(
                (rows[0][2], trip_id, [r[1] for r in rows], [r[2] for r in rows]))

        self.pat_stops: list[np.ndarray] = []      # pattern -> stop indices
        self.pat_arr: list[np.ndarray] = []        # pattern -> trips x stops arrivals
        self.pat_dep: list[np.ndarray] = []
        self.pat_trip_ids: list[list[str]] = []
        self.pat_route: list[str] = []
        self.stop_pats: dict[int, list] = {}       # stop -> [(pattern, position)]
        for key, trips in raw.items():
            trips.sort()                           # by first departure: FIFO assumption
            p = len(self.pat_stops)
            self.pat_stops.append(np.asarray(key, dtype=np.int32))
            self.pat_arr.append(np.asarray([t[2] for t in trips], dtype=np.int32))
            self.pat_dep.append(np.asarray([t[3] for t in trips], dtype=np.int32))
            self.pat_trip_ids.append([t[1] for t in trips])
            self.pat_route.append(trip_route[trips[0][1]])
            for pos, s in enumerate(key):
                self.stop_pats.setdefault(s, []).append((p, pos))

        # Footpaths: stops within WALK_RADIUS_M, via a coarse grid.
        cell = WALK_RADIUS_M / 111_320.0
        grid: dict[tuple, list] = {}
        for i in range(len(self.stop_ids)):
            grid.setdefault((int(self.lat[i] / cell), int(self.lon[i] / cell)), []).append(i)
        kx = 111_320.0 * math.cos(math.radians(-27.5))
        self.transfers: dict[int, list] = {}
        for (gy, gx_), members in grid.items():
            near = []
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    near += grid.get((gy + dy, gx_ + dx), [])
            for i in members:
                for j in near:
                    if j <= i:
                        continue
                    dist = math.hypot((self.lat[i] - self.lat[j]) * 110_540.0,
                                      (self.lon[i] - self.lon[j]) * kx)
                    if dist <= WALK_RADIUS_M:
                        w = int(dist / WALK_SPEED_MS) + WALK_BUFFER_S
                        self.transfers.setdefault(i, []).append((j, w))
                        self.transfers.setdefault(j, []).append((i, w))

        self.n_trips = sum(len(t) for t in self.pat_trip_ids)

    def stop_context(self, stop_ids: list[str], route_key: str, trip_id: str) -> dict | None:
        """Where a trip's visit to one of these stops sits in the day's timetable: its scheduled
        departure, the gap to the route's previous departure at that stop, the route's usual gap there
        over the day, and how far along the pattern the stop is. None when the timetable does not know
        the trip at these stops. Feeds the crowding field (crowding.py)."""
        for stop_id in stop_ids:
            i = self.idx.get(stop_id)
            if i is None:
                continue
            deps, hit = [], None
            for p, pos in self.stop_pats.get(i, []):
                if self.pat_route[p] != route_key:
                    continue
                col = self.pat_dep[p][:, pos]
                deps.extend(int(x) for x in col)
                if hit is None:
                    rows = [k for k, t in enumerate(self.pat_trip_ids[p]) if t == trip_id]
                    if rows:
                        hit = (int(col[rows[0]]), int(pos), int(self.pat_dep[p].shape[1]))
            if hit is None:
                continue
            dep, pos, n = hit
            deps = sorted(set(deps))
            k = deps.index(dep)
            gaps = np.diff(deps)
            return {"stop_id": stop_id, "dep_s": dep, "hw_sched_s": (dep - deps[k - 1]) if k > 0 else None,
                    "hw_usual_s": float(np.median(gaps)) if len(gaps) else None,
                    "route_pos": pos / max(n - 1, 1), "n_stops": n}
        return None

    def next_departures(self, stop_ids: list[str], route_key: str, from_s: int,
                        horizon_s: int = 3600, limit: int = 6) -> list[dict]:
        """Timetabled departures of a route at the given stop(s) within a
        horizon - what the passenger *should* see, to compare with the feed."""
        out = []
        for stop_id in stop_ids:
            i = self.idx.get(stop_id)
            if i is None:
                continue
            for p, pos in self.stop_pats.get(i, []):
                if self.pat_route[p] != route_key:
                    continue
                col = self.pat_dep[p][:, pos]
                r = int(np.searchsorted(col, from_s))
                while r < len(col) and col[r] <= from_s + horizon_s:
                    out.append({"trip_id": self.pat_trip_ids[p][r], "stop_id": stop_id,
                                "dep_s": int(col[r]),
                                "sched_arr_s": int(self.pat_arr[p][r, pos]),
                                "origin_dep_s": int(self.pat_dep[p][r, 0]),
                                "is_origin": pos == 0})
                    r += 1
        out.sort(key=lambda d: d["dep_s"])
        return out[:limit]


_tt_lock = threading.Lock()
_tt_cache: dict[str, tuple[float, Timetable]] = {}   # date -> (index mtime, tt)


def timetable(service_date: str) -> Timetable:
    """Per-day timetable, rebuilt when gtfs_index.db changes on disk (the
    index is refreshed out-of-process whenever Translink republishes GTFS,
    or in-process by reload_index)."""
    mtime = GTFS_DB.stat().st_mtime if GTFS_DB.exists() else 0.0
    with _tt_lock:
        hit = _tt_cache.get(service_date)
        if hit is None or hit[0] != mtime:
            _tt_cache.pop(service_date, None)
            while len(_tt_cache) >= 2:             # keep at most two days in memory
                _tt_cache.pop(next(iter(_tt_cache)))
            _tt_cache[service_date] = (mtime, Timetable(service_date))
        return _tt_cache[service_date][1]


def index_built_at(db: Path | None = None) -> int:
    """Epoch seconds the index at `db` (default GTFS_DB) was built; 0 when absent."""
    path = db or GTFS_DB
    if not path.exists():
        return 0
    gx = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        row = gx.execute("SELECT value FROM meta WHERE key='built_at'").fetchone()
    finally:
        gx.close()
    return int(row[0]) if row else 0


def reload_index(new_db: Path) -> None:
    """Swap a freshly built index (a sibling file of GTFS_DB) in under the
    cache lock. The days currently in memory are rebuilt from `new_db` first,
    outside the lock, so the swap itself is a rename plus a dict update: calls
    already holding a Timetable finish on the old tables, calls that arrive
    after the swap see the new ones and never wait for a per-day build."""
    with _tt_lock:
        dates = list(_tt_cache)
    fresh = {d: Timetable(d, db=new_db) for d in dates}
    with _tt_lock:
        os.replace(new_db, GTFS_DB)
        mtime = GTFS_DB.stat().st_mtime
        _tt_cache.clear()
        for d, tt in fresh.items():
            _tt_cache[d] = (mtime, tt)


_NAME_SUFFIX = re.compile(
    r"(,?\s*(platform|stop)\s+[\w-]+|,\s*\d+[a-z]?|\s+(busway\s+)?station|\s+interchange)\s*$", re.I)
# ', 2a' is the bare platform code Translink uses at the city bus stations
# ('King George Square, 2a' .. '1c'): without it the six platforms never formed
# one interchange and a query at 10780 saw only the M1/M2 platform.


def _base_name(name: str) -> str:
    """'Broadbeach North station, platform 2' -> 'broadbeach north';
    'UQ Lakes stop A' / 'UQ Lakes station' -> 'uq lakes'."""
    prev = None
    while prev != name:
        prev, name = name, _NAME_SUFFIX.sub("", name)
    return name.strip().lower()


def stop_cluster(tt: Timetable, stop_id: str, radius_m: float = 150.0) -> list[str]:
    """The queried stop plus the platforms of the same station within
    radius_m that share its base name. A station-level id (300012 'Broadbeach
    North station') otherwise sees none of the departures published against
    its platforms; the queried id always comes first."""
    i = tt.idx.get(stop_id)
    if i is None:
        return [stop_id]
    base = _base_name(tt.stop_names[i])
    kx = 111_320.0 * math.cos(math.radians(float(tt.lat[i])))
    d = np.hypot((tt.lat - tt.lat[i]) * 110_540.0, (tt.lon - tt.lon[i]) * kx)
    out = [stop_id] + [tt.stop_ids[j] for j in np.nonzero(d <= radius_m)[0]
                       if j != i and not tt.stop_ids[j].startswith("place_")
                       and _base_name(tt.stop_names[j]) == base]
    return out


# --------------------------------------------------------------------- raptor

def raptor(tt: Timetable, sources: dict[int, int], targets: set[int],
           dep_s: int, max_rounds: int = MAX_ROUNDS,
           exclude_routes: set[str] | frozenset = frozenset()) -> list[dict]:
    """Earliest-arrival RAPTOR from source stops to target stops.

    `sources` maps stop index -> access penalty seconds. Routes in
    `exclude_routes` (short names) are not boarded - used to plan around a
    route under a NO_SERVICE alert. Returns the Pareto set over (arrival,
    transfers) as journeys with reconstructed legs.
    """
    n = len(tt.stop_ids)
    best = np.full(n, INF)
    tau = np.full(n, INF)
    parent: list[dict] = [dict() for _ in range(max_rounds + 1)]
    marked = set()
    for s, pen in sources.items():
        tau[s] = dep_s + pen
        best[s] = tau[s]
        marked.add(s)
    tau_round = [tau.copy()]
    results = []
    target_best = INF

    for k in range(1, max_rounds + 1):
        prev = tau_round[k - 1]
        cur = tau_round[k - 1].copy()
        queue: dict[int, int] = {}
        for s in marked:
            for p, pos in tt.stop_pats.get(s, []):
                if exclude_routes and tt.pat_route[p] in exclude_routes:
                    continue
                queue[p] = min(queue.get(p, pos), pos)
        marked = set()

        for p, pos0 in queue.items():
            stops = tt.pat_stops[p]
            dep = tt.pat_dep[p]
            arr = tt.pat_arr[p]
            row = -1
            board_pos = -1
            for pos in range(pos0, len(stops)):
                s = int(stops[pos])
                if row >= 0:
                    a = int(arr[row, pos])
                    if a < best[s] and a < target_best:
                        cur[s] = a
                        best[s] = a
                        parent[k][s] = ("ride", p, row, board_pos, pos)
                        marked.add(s)
                        if s in targets:
                            target_best = min(target_best, a)
                # can we catch an earlier (or first) trip at this stop?
                t_here = prev[s]
                if t_here < INF and (row < 0 or t_here <= int(dep[row, pos])):
                    col = dep[:, pos]
                    r2 = int(np.searchsorted(col, t_here))
                    if r2 < len(col) and (row < 0 or r2 < row):
                        row = r2
                        board_pos = pos

        # footpath relaxation
        for s in list(marked):
            for o, w in tt.transfers.get(s, []):
                t2 = cur[s] + w
                if t2 < best[o] and t2 < target_best:
                    cur[o] = t2
                    best[o] = t2
                    parent[k][o] = ("walk", s, w)
                    marked.add(o)

        tau_round.append(cur)
        arr_here = min((cur[t] for t in targets), default=INF)
        if arr_here < INF and (not results or arr_here < results[-1]["arrival_s"]):
            t_stop = min(targets, key=lambda t: cur[t])
            legs = _reconstruct(tt, parent, tau_round, k, t_stop)
            if legs:
                results.append({"arrival_s": int(arr_here), "transfers": k - 1,
                                "legs": legs, "dest_idx": t_stop})
        if not marked:
            break
    return results


def _reconstruct(tt: Timetable, parent, tau_round, k: int, stop: int):
    legs = []
    while k > 0:
        step = parent[k].get(stop)
        if step is None:
            k -= 1
            continue
        if step[0] == "walk":
            _, frm, w = step
            legs.append({"mode": "walk", "from": frm, "to": stop, "walk_s": w})
            stop = frm
            continue                               # same round
        _, p, row, b_pos, a_pos = step
        legs.append({
            "mode": "ride", "pattern": p, "row": row,
            "route": tt.pat_route[p],
            "trip_id": tt.pat_trip_ids[p][row],
            "from": int(tt.pat_stops[p][b_pos]), "to": int(tt.pat_stops[p][a_pos]),
            "board_s": int(tt.pat_dep[p][row, b_pos]),
            "alight_s": int(tt.pat_arr[p][row, a_pos]),
            "board_pos": b_pos,
        })
        stop = int(tt.pat_stops[p][b_pos])
        k -= 1
    legs.reverse()
    return legs


# ------------------------------------------------------------ stop resolution

def resolve_stop(tt: Timetable, query: str) -> tuple[list[int], str | None, list[str]]:
    """Turn a stop_id or a human stop name into stop indices.

    Returns (indices, resolved_name, candidate_names). An exact stop_id wins;
    otherwise a case-insensitive name search, where every platform sharing the
    winning name is included (so 'Roma Street station' seeds all platforms).
    Ambiguity is reported through `candidates` instead of being guessed away.
    """
    q = query.strip()
    if q in tt.idx:
        i = tt.idx[q]
        return _interchange(tt, [i]), tt.stop_names[i], []
    ql = q.lower()
    scored: dict[str, list[int]] = {}
    for i, name in enumerate(tt.stop_names):
        nl = name.lower()
        if ql in nl:
            scored.setdefault(name, []).append(i)
    if not scored:
        # 'King George Square station', 'Cultural Centre busway station': people add a
        # station word GTFS does not use. Retry on the base name before giving up.
        base = _base_name(q)
        if base and base != ql:
            return resolve_stop(tt, base)
        return [], None, []
    names = sorted(scored, key=lambda nm: (not nm.lower().startswith(ql), len(nm)))
    top = names[0]
    # Matches within walking range of the winner are the same interchange -
    # 'UQ Lakes stop A' and 'UQ Lakes station' seed together. Only matches that
    # are genuinely somewhere else count as ambiguity.
    kx = 111_320.0 * math.cos(math.radians(-27.5))
    ci = scored[top][0]
    idxs, others = list(scored[top]), []
    for nm in names[1:8]:
        js = scored[nm]
        d = min(math.hypot((tt.lat[j] - tt.lat[ci]) * 110_540.0,
                           (tt.lon[j] - tt.lon[ci]) * kx) for j in js)
        if d <= 300.0:
            idxs += js
        elif len(others) < 4:
            others.append(nm)
    return _interchange(tt, idxs), top, others


def _interchange(tt: Timetable, idxs: list[int], radius_m: float = 150.0) -> list[int]:
    """Seed the whole interchange, not just the stops whose name matched.

    Since the GTFS package of 7 Sep 2026 every station name also matches a
    'place_' parent entry that carries no trips, and a station-level stop
    ('UQ Lakes station', 1882) sees none of the departures published against
    its platforms ('UQ Lakes stop A'..'F', 27-62 m away) - RAPTOR does not walk
    from a source before its first ride, so a query naming the station found
    no journeys. Add every stop within radius_m that shares the base name (the
    rule stop_cluster applies for arrivals) and drop the place_ entries when
    real stops remain."""
    out = list(dict.fromkeys(int(i) for i in idxs))
    for i in list(out):
        base = _base_name(tt.stop_names[i])
        kx = 111_320.0 * math.cos(math.radians(float(tt.lat[i])))
        d = np.hypot((tt.lat - tt.lat[i]) * 110_540.0, (tt.lon - tt.lon[i]) * kx)
        for j in np.nonzero(d <= radius_m)[0]:
            j = int(j)
            if j not in out and _base_name(tt.stop_names[j]) == base:
                out.append(j)
    real = [i for i in out if not tt.stop_ids[i].startswith("place_")]
    return real or out

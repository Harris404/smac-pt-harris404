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
import sqlite3
import threading
import time
from pathlib import Path

import numpy as np

from rtdata import COLLECTOR_DB

GTFS_DB = COLLECTOR_DB.parent / "gtfs_index.db"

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

    def __init__(self, service_date: str):
        self.service_date = service_date
        gx = sqlite3.connect(f"file:{GTFS_DB}?mode=ro", uri=True)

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


_tt_lock = threading.Lock()
_tt_cache: dict[str, Timetable] = {}


def timetable(service_date: str) -> Timetable:
    with _tt_lock:
        if service_date not in _tt_cache:
            while len(_tt_cache) >= 2:             # keep at most two days in memory
                _tt_cache.pop(next(iter(_tt_cache)))
            _tt_cache[service_date] = Timetable(service_date)
        return _tt_cache[service_date]


# --------------------------------------------------------------------- raptor

def raptor(tt: Timetable, sources: dict[int, int], targets: set[int],
           dep_s: int, max_rounds: int = MAX_ROUNDS) -> list[dict]:
    """Earliest-arrival RAPTOR from source stops to target stops.

    `sources` maps stop index -> access penalty seconds. Returns the Pareto
    set over (arrival, transfers) as journeys with reconstructed legs.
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
        return [i], tt.stop_names[i], []
    ql = q.lower()
    scored: dict[str, list[int]] = {}
    for i, name in enumerate(tt.stop_names):
        nl = name.lower()
        if ql in nl:
            scored.setdefault(name, []).append(i)
    if not scored:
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
    return idxs, top, others

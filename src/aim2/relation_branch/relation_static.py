"""Point-in-time GTFS semantics for the relation-signal experiment.

Never read the live, newest-wins GTFS index. Each sidecar is bound to one
archived zip. The conservative archive eligibility timestamp is the later of
the filename's UTC release stamp and its preserved local mtime. This is an
archive-availability proxy, NOT proof of the historical download commit.
Unknown trips/shapes remain missing; there is no future-package fallback.
"""
from __future__ import annotations

import csv
import bisect
import hashlib
import io
import json
import math
import sqlite3
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from aim2.artifacts import file_digest
from reconstruct import _hms_to_s

VERSION = "directed-segment-static-v1"
PROJECT_MAX_M = 120.0
ALIGN_MAX_M = 30.0
LENGTH_REL_TOL = 0.10


def archive_available(path):
    stamp = datetime.strptime(path.stem.split("_")[-1], "%Y%m%dT%H%M").replace(tzinfo=timezone.utc)
    return max(stamp.timestamp(), path.stat().st_mtime)


def xy(latlon):
    """Fixed local metre coordinates, shared by all SEQ shapes (approximate)."""
    a = np.asarray(latlon, dtype=float).reshape(-1, 2)
    return np.column_stack(((a[:, 1] - 153) * 111320 * math.cos(math.radians(-27.5)),
                            (a[:, 0] + 27.5) * 110540))


def shape_sections(stop_points, shape_points):
    """Monotone stop projection, then 17 ordered samples of each section.

    Missing/badly projected shapes are NOT replaced by a straight-line edge.
    Loops with ambiguous projection can lose coverage; no routing guarantee.
    """
    p, s = xy(shape_points), xy(stop_points)
    if len(p) < 2:
        return [None] * max(0, len(s) - 1)
    delta = np.diff(p, axis=0)
    lengths = np.linalg.norm(delta, axis=1)
    arc = np.r_[0., np.cumsum(lengths)]
    projected, previous = [], -1.
    for point in s:
        u = np.clip(np.sum((point - p[:-1]) * delta, axis=1) / np.maximum(lengths ** 2, 1e-12), 0, 1)
        at = arc[:-1] + u * lengths
        distance = np.linalg.norm(p[:-1] + u[:, None] * delta - point, axis=1)
        distance[(at < previous) | (lengths == 0)] = np.inf
        j = int(np.argmin(distance))
        if distance[j] > PROJECT_MAX_M:
            projected.append(None)
        else:
            previous = float(at[j]); projected.append(previous)
    result = []
    for start, end in zip(projected, projected[1:]):
        if start is None or end is None or end - start < 20:
            result.append(None)
        else:
            positions = np.linspace(start, end, 17)
            sample = np.column_stack([np.interp(positions, arc, p[:, k]) for k in (0, 1)])
            result.append((float(end - start), sample))
    return result


class SegmentRegistry:
    """Conservative common-section equivalence, not a geographic-radius graph.

    Require identical ordered stop endpoints, similar lengths, AND similar
    ordered shape geometry. Express services skipping a stop and partial
    overlaps are deliberately not merged in this first experiment.
    """
    def __init__(self):
        self.by_endpoints = {}
        self.lengths = []

    def add(self, source, target, section):
        if source == target or section is None:
            return None
        length, points = section
        candidates = self.by_endpoints.setdefault((source, target), [])
        for idx, old_length, old_points in candidates:
            if (abs(length - old_length) <= LENGTH_REL_TOL * max(length, old_length)
                    and np.max(np.linalg.norm(points - old_points, axis=1)) <= ALIGN_MAX_M):
                return idx
        idx = len(self.lengths)
        self.lengths.append(length)
        candidates.append((idx, length, points))
        return idx


@dataclass
class Trip:
    route: str
    direction: int | None
    shape: str
    pattern: str
    stops: list
    segments: list


class Snapshot:
    def __init__(self, path, cache_root):
        self.path = Path(path)
        self.available = archive_available(self.path)
        self.digest = file_digest(self.path)
        code = file_digest(Path(__file__))[:12]
        cache_root.mkdir(parents=True, exist_ok=True)
        self.db = cache_root / f"static_{self.digest[:16]}_{code}.db"
        if not self.db.exists():
            self._build()
        self.cx = sqlite3.connect(f"file:{self.db}?mode=ro", uri=True)
        self.trips = {r[0]: r[1:] for r in self.cx.execute("SELECT * FROM trips")}
        self.coords = {sid: (lat, lon) for sid, lat, lon in self.cx.execute("SELECT id,lat,lon FROM stops")}
        self.shapes, self.trip_cache, self.pattern_cache = {}, {}, {}
        self.registry = SegmentRegistry()

    def _build(self):
        # This is a new, experiment-local file, not the collector/live index.
        temp = self.db.with_suffix(".part.db")
        if temp.exists():
            raise FileExistsError(f"Incomplete static sidecar exists: {temp}")
        cx = sqlite3.connect(temp)
        with zipfile.ZipFile(self.path) as z:
            def rows(name):
                return csv.DictReader(io.TextIOWrapper(z.open(name), encoding="utf-8-sig"))
            cx.executescript("""
                CREATE TABLE trips(id TEXT PRIMARY KEY, route TEXT, direction INT, shape TEXT);
                CREATE TABLE stops(id TEXT PRIMARY KEY, lat REAL, lon REAL);
                CREATE TABLE times(trip TEXT, seq INT, stop TEXT, arr INT, dep INT);
                CREATE TABLE shapes(id TEXT, seq INT, lat REAL, lon REAL);
            """)
            bus = {r['route_id'] for r in rows('routes.txt') if r['route_type'] == '3'}
            trips = [(r['trip_id'], r['route_id'], int(r['direction_id']) if r.get('direction_id') else None,
                      r.get('shape_id', '')) for r in rows('trips.txt') if r['route_id'] in bus]
            allowed = {r[0] for r in trips}
            shapes = {r[3] for r in trips if r[3]}
            cx.executemany("INSERT INTO trips VALUES(?,?,?,?)", trips)
            cx.executemany("INSERT INTO stops VALUES(?,?,?)",
                           ((r['stop_id'], float(r['stop_lat']), float(r['stop_lon'])) for r in rows('stops.txt')))
            cx.executemany("INSERT INTO times VALUES(?,?,?,?,?)",
                           ((r['trip_id'], int(r['stop_sequence']), r['stop_id'], _hms_to_s(r['arrival_time']),
                             _hms_to_s(r['departure_time'])) for r in rows('stop_times.txt') if r['trip_id'] in allowed))
            if 'shapes.txt' in z.namelist():
                cx.executemany("INSERT INTO shapes VALUES(?,?,?,?)",
                               ((r['shape_id'], int(r['shape_pt_sequence']), float(r['shape_pt_lat']),
                                 float(r['shape_pt_lon'])) for r in rows('shapes.txt') if r['shape_id'] in shapes))
            cx.executescript("CREATE INDEX times_trip ON times(trip,seq); CREATE INDEX shapes_id ON shapes(id,seq);")
        cx.commit(); cx.close()
        temp.replace(self.db)

    def trip(self, trip_id):
        if trip_id in self.trip_cache:
            return self.trip_cache[trip_id]
        meta = self.trips.get(trip_id)
        if meta is None:
            return None
        route, direction, shape = meta
        rows = self.cx.execute("SELECT seq,stop,arr,dep FROM times WHERE trip=? ORDER BY seq", (trip_id,)).fetchall()
        if not rows or any(sid not in self.coords for _, sid, _, _ in rows):
            return None
        stops = [(seq, sid, *self.coords[sid], arr, dep) for seq, sid, arr, dep in rows]
        # Pattern uses ordered stop IDs, not arbitrary GTFS sequence spacing.
        key = (shape, tuple(s[1] for s in stops))
        if key not in self.pattern_cache:
            if shape not in self.shapes:
                self.shapes[shape] = self.cx.execute("SELECT lat,lon FROM shapes WHERE id=? ORDER BY seq", (shape,)).fetchall()
            points = self.shapes[shape]
            sections = shape_sections([s[2:4] for s in stops], points) if len(points) >= 2 else [None] * (len(stops) - 1)
            segments = [self.registry.add(a[1], b[1], section) for a, b, section in zip(stops, stops[1:], sections)]
            pattern = hashlib.sha256(json.dumps(key, separators=(',', ':')).encode()).hexdigest()[:20]
            self.pattern_cache[key] = (pattern, segments)
        pattern, segments = self.pattern_cache[key]
        result = Trip(route.split('-', 1)[0].upper(), direction, shape, pattern, stops, segments)
        self.trip_cache[trip_id] = result
        return result

    def close(self):
        self.cx.close()


class Archives:
    def __init__(self, package_root, cache_root, latest_query):
        self.paths = sorted((p for p in package_root.glob('SEQ_GTFS_*.zip') if archive_available(p) <= latest_query),
                            key=lambda p: (archive_available(p), p.name))
        self.cache_root, self.loaded = cache_root, {}
        self.available = [archive_available(p) for p in self.paths]

    def at(self, timestamp):
        index = bisect.bisect_right(self.available, timestamp) - 1
        if index < 0:
            return None
        path = self.paths[index]
        if path not in self.loaded:
            print(f"GTFS sidecar: {path.name}", flush=True)
            self.loaded[path] = Snapshot(path, self.cache_root)
        return self.loaded[path]

    def manifest(self):
        return [{"file": p.name, "available_at_proxy": archive_available(p), "sha256": file_digest(p)} for p in self.paths]

    def close(self):
        for snapshot in self.loaded.values():
            snapshot.close()

"""Experimental same-direction overlap evidence; never apportioned delay.

The strict relation implementation remains the control. Geometry is an
approximate road-sharing proxy, NOT a lane match. All thresholds are fixed
engineering screening choices, not tuned on validation/test outcomes.
"""
from __future__ import annotations

import math
from collections import defaultdict, deque
from dataclasses import dataclass, field

import numpy as np

from aim2.relation_branch import relation_features as R, relation_static as S

VERSION = 'directed-overlap-evidence-v1'
STEP_M = 15.
DISTANCE_M = 20.
COS_DIRECTION = math.cos(math.radians(30))
MIN_OVERLAP_M = 80.
MIN_FRACTION = .25              # at least one of the two sections
GRID_M = 100.
GPS_GAP_S = 90.                 # subsegment interpolation is stricter than stop replay
GPS_SPEED_MPS = 35.
POLICY = dict(step_m=STEP_M, distance_m=DISTANCE_M, angle_degrees=30,
              min_overlap_m=MIN_OVERLAP_M, min_one_side_fraction=MIN_FRACTION,
              gps_gap_s=GPS_GAP_S, gps_speed_mps=GPS_SPEED_MPS,
              overlap_selection='longest continuous monotone run',
              subsegment_output='actual duration/pace only; no scheduled residual')
STATS = ('n', 'vehicles', 'source_excess_p50_s', 'source_excess_p90_s',
         'source_duration_p50_s', 'source_length_m_mean', 'overlap_m_mean',
         'target_fraction_mean', 'source_fraction_mean', 'target_end_distance_m_mean',
         'age_s', 'release_age_s', 'same_route_fraction', 'same_pattern_fraction',
         'same_endpoint_pattern_fraction', 'cross_route_n',
         'source_skips_target_stops_mean', 'target_skips_source_stops_mean',
         'gps_subsegment_n', 'gps_subsegment_fraction', 'gps_duration_p50_s',
         'gps_duration_p90_s', 'gps_pace_p50_s_per_km', 'gps_age_s')
PARTIAL_FIELDS = tuple(f'overlap_{w // 60}m_{k}' for w in R.WINDOWS for k in STATS)
SKIP_FIELDS = tuple(f'skip_{w // 60}m_{k}' for w in R.WINDOWS for k in STATS)
FIELDS = PARTIAL_FIELDS + SKIP_FIELDS


@dataclass
class Line:
    points: np.ndarray
    arc: np.ndarray

    @classmethod
    def make(cls, points):
        points = np.asarray(points, float)
        if len(points) < 2 or not np.isfinite(points).all():
            return None
        points = points[np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-6]]
        if len(points) < 2:
            return None
        return cls(points, np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])

    @property
    def length(self):
        return float(self.arc[-1])

    def at(self, positions):
        return np.column_stack([np.interp(positions, self.arc, self.points[:, k]) for k in (0, 1)])

    def project(self, points, extrapolate=False):
        """Nearest segment; mark spatially plausible, distant arc alternatives ambiguous."""
        points = np.asarray(points, float).reshape(-1, 2)
        if len(points) > 128:
            chunks = [self.project(points[i:i+128], extrapolate) for i in range(0, len(points), 128)]
            return tuple(np.concatenate([part[k] for part in chunks]) for k in range(5))
        delta = np.diff(self.points, axis=0)
        length = np.diff(self.arc)
        raw = np.sum((points[:, None] - self.points[:-1]) * delta, axis=2) / length ** 2
        u = np.clip(raw, 0, 1)
        if extrapolate:
            u[:, 0] = np.minimum(raw[:, 0], 1)
            u[:, -1] = np.maximum(raw[:, -1], 0)
            if len(length) == 1:
                u = raw
        dist = np.linalg.norm(self.points[:-1] + u[:, :, None] * delta - points[:, None], axis=2)
        j = np.argmin(dist, axis=1); rows = np.arange(len(points))
        all_arc = self.arc[:-1] + u * length
        at, distance = all_arc[rows, j], dist[rows, j]
        ambiguous = np.any((dist <= distance[:, None] + 5.) &
                           (np.abs(all_arc - at[:, None]) > 50.), axis=1)
        return at, distance, delta[j] / length[j, None], ambiguous, raw[rows, j]


def detailed_sections(meta, shape_points):
    """Keep original shape vertices (17 fractional points are too coarse here)."""
    line = Line.make(S.xy(shape_points))
    if line is None:
        return [None] * (len(meta.stops) - 1)
    delta, length = np.diff(line.points, axis=0), np.diff(line.arc)
    positions, previous = [], -1.
    for point in S.xy([s[2:4] for s in meta.stops]):
        u = np.clip(np.sum((point - line.points[:-1]) * delta, axis=1) / length ** 2, 0, 1)
        at = line.arc[:-1] + u * length
        dist = np.linalg.norm(line.points[:-1] + u[:, None] * delta - point, axis=1)
        dist[at < previous] = np.inf
        j = int(np.argmin(dist))
        if dist[j] > S.PROJECT_MAX_M:
            positions.append(None)
        else:
            previous = float(at[j]); positions.append(previous)
    out = []
    for a, b in zip(positions, positions[1:]):
        if a is None or b is None or b - a < 20:
            out.append(None)
        else:
            arcs = np.r_[a, line.arc[(line.arc > a) & (line.arc < b)], b]
            out.append(Line.make(line.at(arcs)))
    return out


@dataclass(frozen=True)
class Overlap:
    length: float
    target_fraction: float
    source_fraction: float
    target_end_distance: float
    source_start: float
    source_end: float


def directed_overlap(target, source):
    """Longest continuous, forward, similarly oriented shared polyline run.

    Crossing roads, reverse direction, and disjoint tiny matches do not sum
    into an overlap. Endpoint extrapolation is disabled for road matching.
    """
    edges = np.linspace(0, target.length, int(np.ceil(target.length / STEP_M)) + 1)
    mid = (edges[:-1] + edges[1:]) / 2
    points = target.at(mid)
    chord = target.at(edges[1:]) - target.at(edges[:-1])
    chord_length = np.linalg.norm(chord, axis=1)
    direction = chord / np.maximum(chord_length[:, None], 1e-9)
    at, distance, tangent, ambiguous, raw = source.project(points)
    valid = ((distance <= DISTANCE_M) & (~ambiguous) & (raw >= 0) & (raw <= 1)
             & (np.sum(direction * tangent, axis=1) >= COS_DIRECTION) & (chord_length > 0))
    runs, start = [], None
    for i, ok in enumerate(valid):
        continuous = (i == 0 or .5 * (mid[i] - mid[i-1]) <= at[i] - at[i-1] <= 2 * (mid[i] - mid[i-1]))
        if start is not None and (not ok or not continuous):
            runs.append((start, i)); start = None
        if ok and start is None:
            start = i
    if start is not None:
        runs.append((start, len(valid)))
    if not runs:
        return None
    a, b = max(runs, key=lambda r: edges[r[1]] - edges[r[0]])
    target_length = edges[b] - edges[a]
    sa = max(0., at[a] - (mid[a] - edges[a]))
    sb = min(source.length, at[b-1] + (edges[b] - mid[b-1]))
    shared = min(target_length, sb - sa)
    tf, sf = target_length / target.length, (sb - sa) / source.length
    if shared < MIN_OVERLAP_M or max(tf, sf) < MIN_FRACTION:
        return None
    return Overlap(float(shared), float(tf), float(sf), float(target.length - edges[b]), float(sa), float(sb))


def cells(line):
    points = line.at(np.linspace(0, line.length, int(np.ceil(line.length / STEP_M)) + 1))
    return {tuple(p) for p in np.floor(points / GRID_M).astype(int)}


def skipped_stops(meta, sections, source):
    """Count this pattern's stops inside the other's uninterrupted scheduled leg.

    This is relative planned stop omission, not an official 'express' label.
    Direction at the stop must agree; endpoint proximity alone is insufficient.
    """
    count = 0
    for i, stop in enumerate(meta.stops):
        at, dist, tangent, ambiguous, _ = source.project(S.xy([stop[2:4]]))
        if ambiguous[0] or dist[0] > DISTANCE_M or not (30 < at[0] < source.length - 30):
            continue
        directions = []
        if i > 0 and sections[i-1] is not None:
            directions.append(sections[i-1].points[-1] - sections[i-1].points[-2])
        if i < len(sections) and sections[i] is not None:
            directions.append(sections[i].points[1] - sections[i].points[0])
        if any(np.dot(d / np.linalg.norm(d), tangent[0]) >= COS_DIRECTION for d in directions):
            count += 1
    return count


class Geometry:
    def __init__(self, snapshot):
        self.snapshot = snapshot
        self.patterns, self.lines = {}, {}
        self.grid = defaultdict(set)
        self.pairs = {}

    def register(self, meta):
        if meta.pattern in self.patterns:
            return self.patterns[meta.pattern]
        points = self.snapshot.shapes.get(meta.shape)
        if points is None:
            points = self.snapshot.cx.execute('SELECT lat,lon FROM shapes WHERE id=? ORDER BY seq', (meta.shape,)).fetchall()
        sections = detailed_sections(meta, points)
        self.patterns[meta.pattern] = sections
        for i, line in enumerate(sections):
            # Respect the original static quality mask, but not endpoint equality.
            if line is None or meta.segments[i] is None:
                continue
            key = (meta.pattern, i)
            self.lines[key] = (line, meta)
            for cell in cells(line):
                self.grid[cell].add(key)
        return sections

    def candidates(self, target):
        result = set()
        for x, y in cells(target):
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    result.update(self.grid.get((x+dx, y+dy), ()))
        return sorted(result)

    def relation(self, target_key, source_key):
        pair = target_key, source_key
        if pair not in self.pairs:
            target, tm = self.lines[target_key]; source, sm = self.lines[source_key]
            overlap = directed_overlap(target, source)
            if overlap is None:
                self.pairs[pair] = None
            else:
                skipped_by_source = skipped_stops(tm, self.patterns[tm.pattern], source)
                skipped_by_target = skipped_stops(sm, self.patterns[sm.pattern], target)
                self.pairs[pair] = overlap, skipped_by_source, skipped_by_target
        return self.pairs[pair]


def gps_subsegment(trace, line, start, end):
    """First continuously observed boundary crossings, with causal availability.

    Trace columns: observation time, x, y, known time. Times are GPS-based
    estimates, not exact ground truth. No schedule is interpolated or invented.
    """
    if len(trace) < 2 or end <= start:
        return None
    a = np.asarray(trace, float)
    if not np.isfinite(a).all() or np.any(a[:, 3] < a[:, 0]):
        return None
    arc, distance, _, ambiguous, _ = line.project(a[:, 1:3], extrapolate=True)
    valid = (distance <= DISTANCE_M) & ~ambiguous & (arc >= -80) & (arc <= line.length + 80)
    dt, ds = np.diff(a[:, 0]), np.diff(arc)
    good = valid[:-1] & valid[1:] & (dt > 0) & (dt <= GPS_GAP_S) & (ds >= 0) & (ds <= GPS_SPEED_MPS * dt)
    first = None
    for i in range(len(dt)):
        if not good[i]:
            first = None
            continue
        if ds[i] > 0 and first is None and arc[i] <= start <= arc[i+1]:
            first = (i, a[i, 0] + (start-arc[i]) / ds[i] * dt[i])
        if first is not None and ds[i] > 0 and arc[i] <= end <= arc[i+1]:
            finish = a[i, 0] + (end-arc[i]) / ds[i] * dt[i]
            duration = finish - first[1]
            known = float(a[first[0]:i+2, 3].max())
            if 0 < duration <= R.MAX_SECTION_S:
                return dict(duration=float(duration), end=float(finish), known=known,
                            pace=float(duration * 1000 / (end-start)))
    return None


@dataclass
class Evidence:
    event: R.SectionEvent
    index: int
    start: float
    duration: float
    trace: tuple
    subsegments: dict = field(default_factory=dict)


class ExpandedEventState(R.EventState):
    def __init__(self, archives):
        super().__init__()
        self.archives = archives
        self.geometry, self.expanded_events = {}, defaultdict(deque)
        self.traces = {}
        self.expanded_event_n = 0

    def ingest(self, known, identity, vehicle, snapshot, meta, visits, fix):
        if known < self.last_known:
            raise ValueError('Events must be ingested in availability order')
        timestamp, lat, lon = fix
        if known < timestamp:
            raise ValueError('GPS fix is not yet available')
        old = self.traces.get(identity)
        if old is None or old[:2] != (vehicle, snapshot):
            old = (vehicle, snapshot, deque())
            self.traces[identity] = old
        trace = old[2]
        x, y = S.xy([(lat, lon)])[0]
        trace.append((timestamp, x, y, known))
        while trace and trace[0][0] < timestamp - R.MAX_SECTION_S - 2 * R.MAX_FIX_GAP_S:
            trace.popleft()
        snap = self.archives.at(known)
        if snap is not None and snap.digest == snapshot:
            self.geometry.setdefault(snapshot, Geometry(snap)).register(meta)
        super().ingest(known, identity, vehicle, snapshot, meta, visits)

    def on_section(self, item, previous, current):
        if item.snapshot not in self.geometry:
            return
        geometry = self.geometry[item.snapshot]
        key = (item.meta.pattern, current.index - 1)
        if key not in geometry.lines:
            return
        trace = tuple(r for r in self.traces[item.identity][2] if r[0] >= previous.dep - GPS_GAP_S)
        evidence = Evidence(item, current.index-1, previous.dep, current.arr-previous.dep, trace)
        self.expanded_events[(item.snapshot, key)].append(evidence)
        self.expanded_event_n += 1

    def features(self, timestamp, identity, snapshot, meta, seq):
        out, known = super().features(timestamp, identity, snapshot, meta, seq)
        out.update({k: np.nan for k in FIELDS})
        if identity is None or snapshot is None or meta is None:
            return out, known
        indices = [i for i, s in enumerate(meta.stops) if s[0] == seq]
        if len(indices) != 1 or indices[0] == 0:
            return out, known
        index = indices[0]-1
        vehicle_known, vehicle = self.vehicles.get(identity, (np.nan, ''))
        if not vehicle or vehicle_known > timestamp:
            return out, known
        geometry = self.geometry.setdefault(snapshot.digest, Geometry(snapshot))
        geometry.register(meta)
        target_key = (meta.pattern, index)
        if target_key not in geometry.lines:
            return out, known
        target, _ = geometry.lines[target_key]
        collected = {'overlap': [], 'skip': []}
        for source_key in geometry.candidates(target):
            source_line, source_meta = geometry.lines[source_key]
            # Strict events stay exclusively in the original rel_* channel.
            if source_meta.segments[source_key[1]] == meta.segments[index]:
                continue
            queue = self.expanded_events.get((snapshot.digest, source_key))
            if not queue:
                continue
            while queue and queue[0].event.known < timestamp - max(R.WINDOWS):
                queue.popleft()
            usable = [e for e in queue if e.event.known <= timestamp and timestamp-max(R.WINDOWS) <= e.event.end <= timestamp
                      and e.event.identity != identity and e.event.vehicle != vehicle]
            if not usable:
                continue
            relation = geometry.relation(target_key, source_key)
            if relation is None:
                continue
            overlap, source_skips, target_skips = relation
            channel = 'skip' if source_skips or target_skips else 'overlap'
            for e in usable:
                bounds = overlap.source_start, overlap.source_end
                if bounds not in e.subsegments:
                    e.subsegments[bounds] = gps_subsegment(e.trace, source_line, *bounds)
                gps = e.subsegments[bounds]
                if gps is not None and (gps['known'] > timestamp or gps['end'] > timestamp):
                    raise AssertionError('Future GPS evidence')
                collected[channel].append((e, overlap, source_skips, target_skips, gps))
        for channel, matches in collected.items():
            for window in R.WINDOWS:
                rows = [r for r in matches if r[0].event.end >= timestamp-window]
                prefix = f'{channel}_{window // 60}m_'
                out[prefix+'n'] = len(rows)
                out[prefix+'vehicles'] = len({r[0].event.vehicle for r in rows})
                out[prefix+'cross_route_n'] = sum(r[0].event.meta.route != meta.route for r in rows)
                sub = [r[4] for r in rows if r[4] is not None and timestamp-window <= r[4]['end'] <= timestamp]
                out[prefix+'gps_subsegment_n'] = len(sub)
                if not rows:
                    continue
                events = [r[0].event for r in rows]
                known = max(known, max(e.known for e in events))
                out[prefix+'source_excess_p50_s'], out[prefix+'source_excess_p90_s'] = np.quantile([e.excess for e in events], [.5, .9])
                out[prefix+'source_duration_p50_s'] = float(np.median([r[0].duration for r in rows]))
                out[prefix+'age_s'] = timestamp-max(e.end for e in events)
                out[prefix+'release_age_s'] = timestamp-max(e.known for e in events)
                out[prefix+'same_route_fraction'] = np.mean([e.meta.route == meta.route for e in events])
                out[prefix+'same_pattern_fraction'] = np.mean([e.meta.pattern == meta.pattern for e in events])
                endpoints = tuple(s[1] for s in meta.stops[index:index+2])
                out[prefix+'same_endpoint_pattern_fraction'] = np.mean([
                    tuple(s[1] for s in r[0].event.meta.stops[r[0].index:r[0].index+2]) == endpoints for r in rows])
                for field, values in (
                    ('source_length_m_mean', [geometry.lines[(e.meta.pattern, r[0].index)][0].length for r, e in zip(rows, events)]),
                    ('overlap_m_mean', [r[1].length for r in rows]),
                    ('target_fraction_mean', [r[1].target_fraction for r in rows]),
                    ('source_fraction_mean', [r[1].source_fraction for r in rows]),
                    ('target_end_distance_m_mean', [r[1].target_end_distance for r in rows]),
                    ('source_skips_target_stops_mean', [r[2] for r in rows]),
                    ('target_skips_source_stops_mean', [r[3] for r in rows])):
                    out[prefix+field] = float(np.mean(values))
                out[prefix+'gps_subsegment_fraction'] = len(sub) / len(rows)
                if sub:
                    known = max(known, max(s['known'] for s in sub))
                    out[prefix+'gps_duration_p50_s'], out[prefix+'gps_duration_p90_s'] = np.quantile([s['duration'] for s in sub], [.5, .9])
                    out[prefix+'gps_pace_p50_s_per_km'] = float(np.median([s['pace'] for s in sub]))
                    out[prefix+'gps_age_s'] = timestamp-max(s['end'] for s in sub)
        return out, known

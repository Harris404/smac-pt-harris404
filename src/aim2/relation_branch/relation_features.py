"""Causal event/section features, separate from the existing Aim 2 baseline.

Features use raw GPS first confirmations, never the retrospective observed
table or target y. Prediction rows lacking a unique observable-key match to
the raw archive remain in the experiment with missing relation features.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from aim2 import artifacts as A, data as D
from aim2.dataset import OUT_DIR, STALE_S
from aim2.relation_branch.relation_static import Archives
from reconstruct import CausalTripReplay, PKG_DIR, _midnight_epoch, _service_date
from rtdata import COLLECTOR_DB


def _impl_path(name):
    """Implementation files hashed into manifests: this branch's own files sit here,
    the Aim 2 main line (stgcn.py, lgbm.py, ...) one level up since the move to relation_branch/."""
    p = Path(__file__).with_name(name)
    return p if p.exists() else Path(__file__).parent.parent / name

VERSION = "causal-directed-section-v1"
WINDOWS = (300, 900)
MAX_FIX_GAP_S = 300
MAX_SECTION_S = 3600
STATIC_FIELDS = ('rel_static_known', 'rel_direction', 'rel_approach_length_m')
OWN_FIELDS = ('own_up_n', 'own_dev_delta_s', 'own_dev_slope_s_per_min', 'own_recovery_s', 'own_event_age_s')
STAT_FIELDS = ('n', 'vehicles', 'excess_p50_s', 'excess_p90_s', 'age_s', 'release_age_s',
               'same_route_fraction', 'same_pattern_fraction', 'cross_route_n', 'common_path_m_mean')
OTHER_FIELDS = tuple(f'rel_{w // 60}m_{k}' for w in WINDOWS for k in STAT_FIELDS)
FIELDS = STATIC_FIELDS + OWN_FIELDS + OTHER_FIELDS


def raw_chunks(cx, table, columns, lo, hi, monitor):
    """Short indexed reads; never hold a cursor/transaction while sleeping."""
    if table not in ('vpos', 'stu_rev'):
        raise ValueError('Unexpected archive table')
    cursor_ts, cursor_id = lo, 0
    while True:
        rows = cx.execute(f"""SELECT rowid,{columns} FROM {table} INDEXED BY ix_{'vpos' if table == 'vpos' else 'stu'}_ts
            WHERE obs_ts>=? AND obs_ts<? AND (obs_ts>? OR rowid>?)
            ORDER BY obs_ts,rowid LIMIT 20000""", (cursor_ts, hi, cursor_ts, cursor_id)).fetchall()
        if not rows:
            break
        cursor_id, cursor_ts = rows[-1][:2]
        yield rows
        if monitor:
            last = cx.execute('SELECT MAX(obs_ts) FROM poll_log').fetchone()[0] or 0
            if time.time() - last >= STALE_S:
                raise RuntimeError('Collector became stale; relation build stopped to avoid contention.')
        time.sleep(.03)


def query_key(ots, route, stop, seq, pred, delay):
    return int(ots), route, stop, int(seq), int(pred), int(delay) if delay is not None else -99999


def match_identities(data, node_ids, route_ids, chunks):
    """No y, reconstructed arrival or retrospective timetable join in keys.

    Different trip/day identities sharing a key are ambiguous, not first-wins.
    Duplicate sample rows with the same unique key all receive that identity.
    """
    keys = [query_key(t, route_ids[r], node_ids[n], s, t + h, de) for t, r, n, s, h, de in
            zip(data['obs_ts'], data['route'], data['node'], data['seq'], data['h'], data['delay'])]
    wanted, found, ambiguous = set(keys), {}, set()
    scanned = 0
    for rows in chunks:
        scanned += len(rows)
        for _, ots, trip, route, day, stop, seq, pred, delay in rows:
            if pred is None or seq is None or not trip or not day or len(day) != 8 or not day.isdigit():
                continue
            key = query_key(ots, route.split('-', 1)[0].upper(), stop, seq, pred, delay)
            if key not in wanted:
                continue
            identity = (f'{day[:4]}-{day[4:6]}-{day[6:]}', trip)
            if key in found and found[key] != identity:
                ambiguous.add(key)
            found[key] = identity
    result = [None if k in ambiguous else found.get(k) for k in keys]
    info = {'scanned_revisions': scanned, 'samples': len(keys),
            'unique_match_n': sum(x is not None for x in result),
            'ambiguous_n': sum(k in ambiguous for k in keys),
            'unmatched_n': sum(k not in found for k in keys)}
    return result, info


@dataclass
class Visit:
    known: float
    identity: tuple
    vehicle: str
    snapshot: str
    meta: object
    index: int
    arr: float
    dep: float
    sched_arr: float
    sched_dep: float

    @property
    def deviation(self):
        return self.dep - self.sched_dep if self.index == 0 else self.arr - self.sched_arr


@dataclass
class SectionEvent:
    known: float
    end: float
    identity: tuple
    vehicle: str
    snapshot: str
    meta: object
    segment: int
    excess: float


class EventState:
    def __init__(self):
        self.visits = defaultdict(dict)
        self.vehicles = {}
        self.sections = defaultdict(deque)
        self.last_known = -np.inf
        self.confirmed_n = self.section_n = 0

    def ingest(self, known, identity, vehicle, snapshot, meta, visits):
        if known < self.last_known:
            raise ValueError('Events must be ingested in availability order')
        self.last_known = known
        self.vehicles[identity] = (known, vehicle)
        if not visits:
            return
        seq_to_index = {s[0]: i for i, s in enumerate(meta.stops)}
        seen = self.visits[identity]
        for v in visits:
            seq, _, arr, dep, _, sa, sd, available, _ = v
            index = seq_to_index[seq]
            if index in seen:                  # later passes cannot replace first confirmations
                continue
            mid = _midnight_epoch(identity[0])
            event = Visit(available, identity, vehicle, snapshot, meta, index, arr, dep, mid + sa, mid + sd)
            seen[index] = event; self.confirmed_n += 1
            previous = seen.get(index - 1)
            segment = meta.segments[index - 1] if index > 0 else None
            if previous is None or segment is None or not vehicle:
                continue
            actual, scheduled = arr - previous.dep, mid + sa - previous.sched_dep
            if (previous.vehicle != vehicle or previous.snapshot != snapshot
                    or not (0 < actual <= MAX_SECTION_S) or not (0 <= scheduled <= MAX_SECTION_S)):
                continue
            item = SectionEvent(max(available, previous.known), arr, identity, vehicle, snapshot, meta,
                                segment, actual - scheduled)
            self.sections[(snapshot, segment)].append(item); self.section_n += 1
            self.on_section(item, previous, event)

    def on_section(self, item, previous, current):
        """Optional experimental evidence channel; strict outputs are unchanged."""
        pass

    def features(self, timestamp, identity, snapshot, meta, seq):
        if self.last_known > timestamp:
            raise ValueError('State contains information unavailable at prediction issue')
        out = {k: np.nan for k in FIELDS}
        out['rel_static_known'] = 0.
        if identity is None or snapshot is None or meta is None:
            return out, np.nan
        if snapshot.available > timestamp:
            raise ValueError('Future GTFS package cannot supply features')
        indices = [i for i, s in enumerate(meta.stops) if s[0] == seq]
        if len(indices) != 1:
            return out, np.nan
        index = indices[0]
        out['rel_static_known'] = 1.
        out['rel_direction'] = meta.direction if meta.direction is not None else np.nan
        evidence = [snapshot.available]
        upstream = sorted((v for i, v in self.visits.get(identity, {}).items()
                           if i < index and v.snapshot == snapshot.digest), key=lambda v: v.index)
        out['own_up_n'] = len(upstream)
        if upstream:
            last = upstream[-1]
            out['own_event_age_s'] = timestamp - last.known
            evidence.append(last.known)
            if len(upstream) >= 2 and upstream[-2].index + 1 == last.index:
                prev = upstream[-2]
                elapsed = last.arr - (prev.dep if prev.index == 0 else prev.arr)
                if elapsed > 0 and prev.vehicle and prev.vehicle == last.vehicle:
                    delta = last.deviation - prev.deviation
                    out.update(own_dev_delta_s=delta, own_dev_slope_s_per_min=60 * delta / elapsed,
                               own_recovery_s=max(-delta, 0.))
                    evidence.append(prev.known)
        segment = meta.segments[index - 1] if index > 0 else None
        if segment is None:
            return out, max(evidence)
        out['rel_approach_length_m'] = snapshot.registry.lengths[segment]
        vehicle_known, vehicle = self.vehicles.get(identity, (np.nan, ''))
        if not vehicle:                         # cannot assert that a source is a different vehicle
            return out, max(evidence)
        evidence.append(vehicle_known)
        queue = self.sections[(snapshot.digest, segment)]
        while queue and queue[0].known < timestamp - max(WINDOWS):
            queue.popleft()
        remaining = {s for s in meta.segments[(upstream[-1].index if upstream else 0):index] if s is not None}
        for window in WINDOWS:
            rows = [e for e in queue if e.known <= timestamp and e.end >= timestamp - window
                    and e.identity != identity and e.vehicle != vehicle]
            prefix = f'rel_{window // 60}m_'
            out[prefix + 'n'] = len(rows)
            out[prefix + 'vehicles'] = len({e.vehicle for e in rows})
            out[prefix + 'cross_route_n'] = sum(e.meta.route != meta.route for e in rows)
            if rows:
                values = [e.excess for e in rows]
                out[prefix + 'excess_p50_s'], out[prefix + 'excess_p90_s'] = np.quantile(values, [.5, .9])
                out[prefix + 'age_s'] = timestamp - max(e.end for e in rows)
                out[prefix + 'release_age_s'] = timestamp - max(e.known for e in rows)
                out[prefix + 'same_route_fraction'] = np.mean([e.meta.route == meta.route for e in rows])
                out[prefix + 'same_pattern_fraction'] = np.mean([e.meta.pattern == meta.pattern for e in rows])
                out[prefix + 'common_path_m_mean'] = np.mean([
                    sum(snapshot.registry.lengths[s] for s in remaining.intersection(e.meta.segments)) for e in rows])
                evidence.extend(e.known for e in rows)
        return out, max(evidence)


def replay_updates(cx, archives, lo, hi, monitor, include_fix=False):
    """Release GPS at the next recorded collector cycle, without a final flush."""
    cycles = np.asarray([r[0] for r in cx.execute(
        'SELECT DISTINCT obs_ts FROM poll_log WHERE obs_ts>=? AND obs_ts<=? ORDER BY obs_ts', (lo, hi))], np.int64)
    states, current_day = {}, None
    columns = 'obs_ts,trip_id,vehicle_id,lat,lon'
    for rows in raw_chunks(cx, 'vpos', columns, lo, hi, monitor):
        for _, timestamp, trip_id, vehicle, lat, lon in rows:
            if not trip_id or lat is None or lon is None:
                continue
            pos = int(np.searchsorted(cycles, timestamp, side='right'))
            if pos == len(cycles):
                continue
            known = int(cycles[pos])
            day = _service_date(timestamp)
            if current_day != day:
                states.clear(); current_day = day
            identity = (day, trip_id)
            if trip_id not in states:
                snapshot = archives.at(known)
                meta = snapshot.trip(trip_id) if snapshot else None
                if meta is None:
                    continue
                states[trip_id] = (snapshot, meta, CausalTripReplay(meta.stops), vehicle)
            snapshot, meta, state, old_vehicle = states[trip_id]
            if state.prev is not None and timestamp == state.prev[0]:
                continue                      # identical tie-break as the existing replay
            if old_vehicle != vehicle:
                state = CausalTripReplay(meta.stops)
                states[trip_id] = (snapshot, meta, state, vehicle)
            if state.prev is not None and timestamp - state.prev[0] > MAX_FIX_GAP_S:
                state.prev = None; state.active[:] = False   # do not interpolate through a GPS outage
            visits = state.push(timestamp, lat, lon, known)
            update = (known, identity, vehicle or '', snapshot.digest, meta, visits)
            yield (*update, (timestamp, lat, lon)) if include_fix else update


def source_fingerprint(data, rows):
    # Includes row identity, not outcome y: changing labels cannot change features.
    keys = ('obs_ts', 'node', 'route', 'seq', 'h', 'delay')
    return A.dataset_digest({'days': data['days'], 'source_row': rows, **{k: data[k] for k in keys}})


def aligned_trip(meta, seq, stop, route):
    return (meta is not None and meta.route == route
            and sum(s[0] == seq and s[1] == stop for s in meta.stops) == 1)


def archive_prefix(lo, hi):
    """Detect historical backfill in the collector's append-only tables.

    This is not a content checksum and assumes existing archive rows are not
    edited in place. Source row contents are consumed only by the causal scan.
    """
    cx = sqlite3.connect(f'file:{COLLECTOR_DB}?mode=ro', uri=True, timeout=30)
    try:
        result = {'path': str(COLLECTOR_DB)}
        for table, index in (('vpos', 'ix_vpos_ts'), ('stu_rev', 'ix_stu_ts')):
            count, maximum = cx.execute(f'SELECT COUNT(*),MAX(rowid) FROM {table} INDEXED BY {index} '
                                        'WHERE obs_ts>=? AND obs_ts<?', (lo, hi)).fetchone()
            result[table] = {'n': count, 'max_rowid': maximum}
        cycles = np.asarray(cx.execute('SELECT DISTINCT obs_ts FROM poll_log WHERE obs_ts>=? AND obs_ts<? '
                                       'ORDER BY obs_ts', (lo, hi)).fetchall(), dtype=np.int64)
        result['cycles_sha256'] = hashlib.sha256(cycles.tobytes()).hexdigest()
        return result
    finally:
        cx.close()


def build(day, data, source_rows, node_ids, route_ids, cache_root=None, expanded=False):
    from aim2.relation_branch import relation_overlap as O
    fields = FIELDS + O.FIELDS if expanded else FIELDS
    started = time.time()
    cache_root = Path(cache_root or OUT_DIR / 'relation_cache')
    cache_root.mkdir(parents=True, exist_ok=True)
    lo = _midnight_epoch(day) + 4 * 3600
    hi = int(data['obs_ts'].max())
    archives = Archives(PKG_DIR, cache_root, hi)
    source = source_fingerprint(data, source_rows)
    implementation = {p.name: A.file_digest(p) for p in (Path(__file__), _impl_path('relation_static.py'),
                                                       Path(__file__).parent.parent / 'reconstruct.py')}
    if expanded:
        implementation['relation_overlap.py'] = A.file_digest(Path(O.__file__))
    manifest = {'version': VERSION, 'day': day, 'source_sha256': source, 'implementation': implementation,
                'archives': archives.manifest(), 'node_ids': node_ids, 'route_ids': route_ids,
                'raw_prefix_append_only': archive_prefix(lo - 3 * 3600, hi + 1)}
    if expanded:
        manifest.update(expansion_version=O.VERSION, expansion_policy=O.POLICY)
    digest = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    path = cache_root / f'relations_{day}_{digest[:16]}.npz'
    if path.exists():
        with np.load(path, allow_pickle=False) as z:
            if str(z['manifest_sha256']) != digest or not np.array_equal(z['source_row'], source_rows):
                raise ValueError('Stale or misaligned relation cache')
            return {k: z[k].copy() for k in fields}, z['shape'].copy(), z['pattern'].copy(), json.loads(str(z['audit']))
    cx = sqlite3.connect(f'file:{COLLECTOR_DB}?mode=ro', uri=True, timeout=30)
    try:
        last = cx.execute('SELECT MAX(obs_ts) FROM poll_log').fetchone()[0] or 0
        monitor = time.time() - last < STALE_S
        # Never silently read a changing recent day into a reusable historical cache.
        if last <= hi:
            raise ValueError('Need a collector cycle beyond all requested prediction times')
        identities, matching = match_identities(data, node_ids, route_ids,
            raw_chunks(cx, 'stu_rev', 'obs_ts,trip_id,route_id,start_date,stop_id,stop_seq,pred_arrival,delay', lo, hi + 1, monitor))
        print(f'{day}: identity matches {matching} ({time.time()-started:.0f}s)', flush=True)
        out = {k: np.full(len(source_rows), np.nan, np.float32) for k in fields}
        shapes, patterns = [''] * len(source_rows), [''] * len(source_rows)
        evidence = np.full(len(source_rows), np.nan, np.float64)
        state = O.ExpandedEventState(archives) if expanded else EventState()
        static_mismatch = 0
        updates = iter(replay_updates(cx, archives, lo - 3 * 3600, hi, monitor, include_fix=expanded))
        pending = next(updates, None)
        for i in np.argsort(data['obs_ts'], kind='stable'):
            timestamp = int(data['obs_ts'][i])
            while pending is not None and pending[0] <= timestamp:
                state.ingest(*pending)
                pending = next(updates, None)
            snapshot = archives.at(timestamp)
            identity = identities[i]
            meta = snapshot.trip(identity[1]) if snapshot and identity else None
            if meta is not None and not aligned_trip(meta, int(data['seq'][i]),
                    node_ids[data['node'][i]], route_ids[data['route'][i]]):
                meta = None; static_mismatch += 1
            features, evidence[i] = state.features(timestamp, identity, snapshot, meta, int(data['seq'][i]))
            for k, value in features.items():
                out[k][i] = value
            if meta:
                shapes[i], patterns[i] = meta.shape, meta.pattern
        if np.any(evidence > data['obs_ts']):
            raise AssertionError('Future evidence reached relation features')
        if archive_prefix(lo - 3 * 3600, hi + 1) != manifest['raw_prefix_append_only']:
            raise ValueError('Historical collector prefix changed during feature construction; rebuild')
        audit = {**matching, 'version': VERSION, 'cache_file': str(path), 'manifest': manifest,
                 'confirmed_visits': state.confirmed_n, 'section_events': state.section_n,
                 'static_trip_stop_route_mismatch_n': static_mismatch,
                 'future_evidence_n': int(np.sum(evidence > data['obs_ts'])),
                 'static_coverage': float(np.mean(out['rel_static_known'] == 1)),
                 'other_vehicle_15m_coverage': float(np.mean(out['rel_15m_n'] > 0)),
                 'own_delta_coverage': float(np.mean(np.isfinite(out['own_dev_delta_s']))),
                 'elapsed_s': time.time() - started,
                 'availability_policy': 'GPS: next poll; static: max(archive release stamp, preserved mtime)',
                 'limits': ['Archive eligibility is a proxy, not a measured historical download commit.',
                            'Same ordered stop endpoints plus compatible geometry; partial/express overlaps excluded.',
                            'GPS availability replay has a three-hour warmup; trip day uses the existing 04:00 convention.',
                            'Existing labels and baseline features are preserved, not retroactively repaired here.']}
        if expanded:
            audit['limits'][1] = ('Additional longest-continuous same-direction geometry overlaps; source whole-leg '
                                 'residual is evidence, never a subsegment residual. GPS durations are estimates.')
            strict = out['rel_15m_n'] > 0
            partial, skip = out['overlap_15m_n'] > 0, out['skip_15m_n'] > 0
            audit.update(expansion_version=O.VERSION, expanded_section_events=state.expanded_event_n,
                         feature_names=list(fields), partial_15m_coverage=float(np.mean(partial)),
                         skip_15m_coverage=float(np.mean(skip)),
                         union_15m_coverage=float(np.mean(strict | partial | skip)),
                         newly_covered_15m_n=int(np.sum(~strict & (partial | skip))),
                         gps_subsegment_15m_coverage=float(np.mean((out['overlap_15m_gps_subsegment_n'] > 0) |
                                                                   (out['skip_15m_gps_subsegment_n'] > 0))))
        shapes, patterns = np.asarray(shapes, dtype=str), np.asarray(patterns, dtype=str)
        temp = path.with_suffix('.part.npz')
        np.savez_compressed(temp, **out, shape=shapes, pattern=patterns, source_row=source_rows,
                            trip_identity=np.asarray(['|'.join(x) if x else '' for x in identities], dtype=str),
                            max_evidence_known_ts=evidence, manifest_sha256=digest, audit=json.dumps(audit))
        temp.replace(path)
        print(f"{day}: relation coverage {audit['other_vehicle_15m_coverage']:.1%}, own delta {audit['own_delta_coverage']:.1%} "
              f"({time.time()-started:.0f}s)", flush=True)
        return out, shapes, patterns, audit
    finally:
        cx.close(); archives.close()

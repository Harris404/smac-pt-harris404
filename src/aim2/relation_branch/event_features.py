"""V2 causal interval-event records. Old frozen experiments are untouched.

One representative per relation, selected using geometry and age, NEVER y or
the source delay. Sparse observations are individual evidence, not quantiles.
Node payload and edge quality stay row-aligned through all model interfaces.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from pathlib import Path

import numpy as np

from aim2 import artifacts as A
from aim2.relation_branch import relation_features as R, relation_overlap as O
from aim2.relation_branch.relation_static import Archives


def _impl_path(name):
    """Implementation files hashed into manifests: this branch's own files sit here,
    the Aim 2 main line (stgcn.py, lgbm.py, ...) one level up since the move to relation_branch/."""
    p = Path(__file__).with_name(name)
    return p if p.exists() else Path(__file__).parent.parent / name

VERSION = 'interval-event-v2'
RELATIONS = ('strict', 'overlap', 'skip')
WINDOW_S = 900
AGE_SCALE_S = 300.
PAYLOAD = ('source_excess_s', 'source_duration_s', 'source_length_m')
EDGES = ('age_s', 'release_age_s', 'overlap_m', 'target_fraction', 'source_fraction',
         'target_end_distance_m', 'same_route', 'same_pattern', 'source_skips',
         'target_skips', 'gps_pace_s_per_km', 'gps_age_s')
TOKEN_FIELDS = PAYLOAD + EDGES
CONTEXT_FIELDS = ('ev_query_known', 'ev_direction', 'ev_target_length_m',
                  'ev_own_delta_s', 'ev_own_elapsed_s', 'ev_own_age_s')
COUNT_FIELDS = tuple(f'ev_{r}_candidates' for r in RELATIONS)
GLOBAL_FIELDS = CONTEXT_FIELDS + COUNT_FIELDS
POLICY = dict(version=VERSION, window_s=WINDOW_S, slots_per_relation=1,
              selection='max min(target_fraction,source_fraction)*exp(-age/300); newest then stable id ties',
              no_selection_on_delay_or_target=True, own_min_elapsed_s=30,
              whole_source_excess='evidence only, never allocated to overlap',
              gps='actual subsegment pace only, no invented subsegment schedule',
              geometry=O.POLICY)


def names(base_names):
    return list(base_names) + list(GLOBAL_FIELDS) + [
        f'ev_{r}_{f}' for r in RELATIONS for f in ('present',) + TOKEN_FIELDS]


def flatten(base, context, tokens, mask):
    """Identical selected evidence is available to the strong tabular control."""
    n = len(base)
    if context.shape != (n, len(GLOBAL_FIELDS)) or tokens.shape != (n, 3, len(TOKEN_FIELDS)) or mask.shape != (n, 3):
        raise ValueError('Misaligned event records')
    slots = np.concatenate([mask[..., None].astype(float), np.where(mask[..., None], tokens, np.nan)], axis=2)
    return np.column_stack([base, context, slots.reshape(n, -1)]).astype(np.float32)


def event_id(e):
    return '|'.join(map(str, (e.event.snapshot, *e.event.identity, e.event.vehicle, e.index, e.start, e.event.end)))


def choose(rows, timestamp):
    """No mean of qualities detached from a different event's residual."""
    if not rows:
        return None
    def key(row):
        e, ov, _, _, _ = row
        age = timestamp - e.event.end
        quality = min(ov.target_fraction, ov.source_fraction) * np.exp(-age / AGE_SCALE_S)
        return -quality, -e.event.end, -e.event.known, event_id(e)
    return min(rows, key=key)


class EventState(O.ExpandedEventState):
    def query(self, timestamp, identity, snapshot, meta, seq):
        if self.last_known > timestamp:
            raise ValueError('State contains future information')
        context = np.full(len(GLOBAL_FIELDS), np.nan, np.float32)
        context[0] = 0
        tokens = np.full((3, len(TOKEN_FIELDS)), np.nan, np.float32)
        mask = np.zeros(3, bool)
        evidence = [None] * 3
        if identity is None or snapshot is None or meta is None:
            return context, tokens, mask, evidence
        if snapshot.available > timestamp:
            raise ValueError('Future GTFS archive')
        idx = [i for i, s in enumerate(meta.stops) if s[0] == seq]
        if len(idx) != 1 or idx[0] == 0:
            return context, tokens, mask, evidence
        i = idx[0] - 1
        vehicle_known, vehicle = self.vehicles.get(identity, (np.nan, ''))
        if not vehicle or not np.isfinite(vehicle_known) or vehicle_known > timestamp:
            return context, tokens, mask, evidence
        geometry = self.geometry.setdefault(snapshot.digest, O.Geometry(snapshot))
        geometry.register(meta)
        target_key = (meta.pattern, i)
        if target_key not in geometry.lines:
            return context, tokens, mask, evidence
        target, _ = geometry.lines[target_key]
        context[:3] = 1, meta.direction if meta.direction is not None else np.nan, target.length
        context[6:] = 0
        own = sorted((v for j, v in self.visits.get(identity, {}).items()
                      if j <= i and v.snapshot == snapshot.digest and v.known <= timestamp
                      and v.vehicle == vehicle), key=lambda v: v.index)
        if own:
            context[5] = timestamp - own[-1].known
        if len(own) >= 2 and own[-2].index + 1 == own[-1].index:
            before, after = own[-2:]
            elapsed = after.arr - (before.dep if before.index == 0 else before.arr)
            if elapsed >= POLICY['own_min_elapsed_s']:
                context[3:5] = after.deviation - before.deviation, elapsed
        collected = {r: [] for r in RELATIONS}
        seen = set()
        for source_key in geometry.candidates(target):
            source_line, sm = geometry.lines[source_key]
            queue = self.expanded_events.get((snapshot.digest, source_key), ())
            while queue and queue[0].event.known < timestamp - WINDOW_S:
                queue.popleft()
            # Do not derive fresh evidence from later GPS points: on_section
            # already froze the trace prefix at the event's first confirmation.
            usable = [e for e in queue if e.event.known <= timestamp
                      and timestamp - WINDOW_S <= e.event.end <= timestamp
                      and e.event.identity != identity and e.event.vehicle and e.event.vehicle != vehicle]
            if not usable:
                continue
            relation = geometry.relation(target_key, source_key)
            if relation is None:
                continue
            ov, ss, ts = relation
            kind = ('strict' if sm.segments[source_key[1]] == meta.segments[i]
                    else 'skip' if ss or ts else 'overlap')
            for e in usable:
                eid = event_id(e)
                if eid in seen:
                    continue
                seen.add(eid)
                bounds = ov.source_start, ov.source_end
                if bounds not in e.subsegments:
                    e.subsegments[bounds] = O.gps_subsegment(e.trace, source_line, *bounds)
                gps = e.subsegments[bounds]
                if gps is not None and (gps['known'] > timestamp or gps['end'] > timestamp):
                    raise ValueError('Future GPS subsegment')
                if gps is not None and gps['end'] < timestamp - WINDOW_S:
                    gps = None
                collected[kind].append((e, ov, ss, ts, gps))
        for j, kind in enumerate(RELATIONS):
            rows = collected[kind]
            context[6 + j] = len(rows)
            row = choose(rows, timestamp)
            if row is None:
                continue
            e, ov, ss, ts, gps = row
            source = geometry.lines[(e.event.meta.pattern, e.index)][0]
            tokens[j] = (e.event.excess, e.duration, source.length,
                         timestamp - e.event.end, timestamp - e.event.known, ov.length,
                         ov.target_fraction, ov.source_fraction, ov.target_end_distance,
                         e.event.meta.route == meta.route, e.event.meta.pattern == meta.pattern, ss, ts,
                         gps['pace'] if gps else np.nan, timestamp - gps['end'] if gps else np.nan)
            mask[j] = True
            evidence[j] = dict(event_id=event_id(e), source_identity='|'.join(e.event.identity),
                               source_vehicle=e.event.vehicle, target_identity='|'.join(identity), target_vehicle=vehicle,
                               source_section=f'{e.event.meta.pattern}:{e.index}', target_section=f'{meta.pattern}:{i}',
                               known_ts=max(e.event.known, gps['known'] if gps else -np.inf, snapshot.available, vehicle_known),
                               end_ts=e.event.end, snapshot=snapshot.digest)
        return context, tokens, mask, evidence


def build(day, data, source_rows, node_ids, route_ids, cache_root):
    """Read-only archive replay, with label-independent cache identity and audit."""
    root = Path(cache_root); root.mkdir(parents=True, exist_ok=True)
    if not len(source_rows):
        raise ValueError('No samples')
    lo = R._midnight_epoch(day) + 4 * 3600
    hi = int(np.max(data['obs_ts']))
    archives = Archives(R.PKG_DIR, root, hi)
    cx = None
    try:
        implementation = {p.name: A.file_digest(p) for p in (
            Path(__file__), Path(R.__file__), Path(O.__file__), _impl_path('relation_static.py'),
            Path(__file__).parent.parent/'reconstruct.py')}
        manifest = dict(policy=POLICY, day=day, source_sha256=R.source_fingerprint(data, source_rows),
                        implementation=implementation, archives=archives.manifest(), node_ids=node_ids, route_ids=route_ids,
                        archive_prefix=R.archive_prefix(lo-3*3600, hi+1))
        digest = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
        path = root/f'events_{day}_{digest[:16]}.npz'
        if path.exists():
            with np.load(path, allow_pickle=False) as z:
                if str(z['manifest_sha256']) != digest or not np.array_equal(z['source_row'], source_rows):
                    raise ValueError('Event cache changed')
                out = {k: z[k].copy() for k in z.files}
            validate(out, data['obs_ts'])
            return out, json.loads(str(out['audit']))
        cx = sqlite3.connect(f'file:{R.COLLECTOR_DB}?mode=ro', uri=True, timeout=30)
        last = cx.execute('SELECT MAX(obs_ts) FROM poll_log').fetchone()[0] or 0
        if last <= hi:
            raise ValueError('Need a collector cycle beyond requested predictions')
        monitor = time.time()-last < R.STALE_S
        identities, matching = R.match_identities(data, node_ids, route_ids, R.raw_chunks(
            cx, 'stu_rev', 'obs_ts,trip_id,route_id,start_date,stop_id,stop_seq,pred_arrival,delay', lo, hi+1, monitor))
        n = len(source_rows)
        out = dict(context=np.full((n,len(GLOBAL_FIELDS)), np.nan, np.float32),
                   tokens=np.full((n,3,len(TOKEN_FIELDS)), np.nan, np.float32), mask=np.zeros((n,3),bool),
                   known_ts=np.full((n,3),np.nan), end_ts=np.full((n,3),np.nan), source_row=np.asarray(source_rows))
        text_fields = ('event_id','source_identity','source_vehicle','target_identity','target_vehicle',
                       'source_section','target_section','snapshot')
        strings = {k: [['']*3 for _ in range(n)] for k in text_fields}
        state = EventState(archives)
        updates = iter(R.replay_updates(cx, archives, lo-3*3600, hi, monitor, include_fix=True))
        pending = next(updates, None); mismatches = 0
        for i in np.argsort(data['obs_ts'], kind='stable'):
            timestamp = int(data['obs_ts'][i])
            while pending is not None and pending[0] <= timestamp:
                state.ingest(*pending); pending = next(updates, None)
            snap = archives.at(timestamp); identity = identities[i]
            meta = snap.trip(identity[1]) if snap and identity else None
            if meta is not None and not R.aligned_trip(meta, int(data['seq'][i]), node_ids[data['node'][i]], route_ids[data['route'][i]]):
                meta = None; mismatches += 1
            out['context'][i], out['tokens'][i], out['mask'][i], records = state.query(
                timestamp, identity, snap, meta, int(data['seq'][i]))
            for j, record in enumerate(records):
                if record is None:
                    continue
                for k in text_fields: strings[k][i][j] = record[k]
                for k in ('known_ts','end_ts'): out[k][i,j] = record[k]
        out.update({k:np.asarray(v, dtype=str) for k,v in strings.items()})
        validate(out, data['obs_ts'])
        if R.archive_prefix(lo-3*3600, hi+1) != manifest['archive_prefix']:
            raise ValueError('Historical archive changed during replay')
        audit = dict(**matching, manifest=manifest, cache_file=str(path), static_mismatch_n=mismatches,
                     selected_event_n=int(out['mask'].sum()), future_evidence_n=0,
                     coverage={r:float(out['mask'][:,j].mean()) for j,r in enumerate(RELATIONS)},
                     retention='one representative per relation; candidate counts retained, no distribution estimate',
                     limitations=['GTFS availability is an mtime/release proxy.',
                                  'Same-direction geometric match is not a lane/road-ID match.',
                                  'Whole-leg excess is not overlap excess; GPS pace has no synthetic schedule.',
                                  'Original labels/baseline retain existing limitations.'])
        out.update(manifest_sha256=np.asarray(digest), audit=np.asarray(json.dumps(audit)))
        temporary = path.with_suffix('.part.npz')
        np.savez_compressed(temporary, **out); temporary.replace(path)
        return out, audit
    finally:
        if cx is not None: cx.close()
        archives.close()


def validate(data, timestamps):
    mask = data['mask']; t = np.asarray(timestamps)[:,None]
    if mask.dtype != np.bool_ or mask.shape != (len(t),3) or data['tokens'].shape != (len(t),3,len(TOKEN_FIELDS)):
        raise ValueError('Event schema mismatch')
    for k in ('known_ts','end_ts'):
        v = data[k]
        if v.shape != mask.shape or np.any(mask & (~np.isfinite(v) | (v > t))):
            raise ValueError('Future or unverified event')
    if np.any(mask & (data['end_ts'] < t-WINDOW_S)):
        raise ValueError('Stale event')
    if np.any(mask & (data['known_ts'] < data['end_ts'])):
        raise ValueError('Event declared known before it ended')
    for k in ('identity','vehicle'):
        s, target = data[f'source_{k}'], data[f'target_{k}']
        if s.shape != mask.shape or target.shape != mask.shape or np.any(mask & ((s == '') | (target == '') | (s == target))):
            raise ValueError('Own or unidentified source event')
    if not np.isfinite(data['tokens'][mask,:len(PAYLOAD)]).all():
        raise ValueError('Missing event payload')
    for row in data['event_id']:
        ids = row[row != '']
        if len(ids) != len(set(ids.tolist())):
            raise ValueError('Duplicate source event')

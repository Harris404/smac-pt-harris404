"""
aim2/kinfeat.py - batch one of the post-holdout features, every one causal and
computed from the archive alone: the bus's own kinematics, its vehicle chain, and
the route's disruption state at the moment a prediction was issued.

    python aim2/kinfeat.py --date 2026-09-02        python aim2/kinfeat.py --all

For every revision in residuals_<date>.npz (matched by stop node, issue time,
horizon and sequence, exactly like tripfeat.py), using only GPS fixes that the
collector had committed by the issue time (a fix is usable at the NEXT recorded
collector cycle, as in history.confirmed_visits), alerts observed before it, and
visits confirmed before it:

  own-vehicle kinematics (KIN)
    veh_seen        a position for this trip was available (a vehicle is tracking it)
    fix_age_s       issue time - time of the latest available fix
    dist_rem_m      distance from that fix to the target stop along the trip's stop
                    polyline (negative: the projection is already past the stop)
    stops_rem       stops still ahead of the fix (fractional along the segment)
    speed_mps       progress along the polyline over the fixes of the last 5 min
    at_stop         the latest fix reported STOPPED_AT
    kin_eta_gap_s   dist_rem / speed - published horizon: how the bus's own pace
                    disagrees with the operator's ETA
  vehicle chain (CHAIN)
    chain_known     the vehicle serving this trip has been seen on a previous trip today
    prev_dev_s      that previous trip's latest confirmed schedule deviation
    prev_done       that previous trip is finished (vehicle already reporting on this one,
                    or its last stop confirmed)
    prev_stops_rem  stops the previous trip still has to serve (0 once it is finished)
    layover_s       scheduled slack: this trip's origin departure - previous trip's final arrival
    chain_slack_s   layover_s - prev_dev_s (negative: the inbound bus is eating the layover)
  disruption state of the route (DISRUPT)
    alerts_2h / alert_noservice_2h / alert_reduced_2h / alert_delay_2h
                    alert changes naming this route in the last two hours (all / NO_SERVICE /
                    REDUCED_SERVICE / SIGNIFICANT_DELAYS+DETOUR)
    cancel_today    REDUCED_SERVICE alerts headed "cancelled" for this route since 04:00
    route_dropout_30m  share of this route's trips revised in the last 30 min whose vehicle
                    has not reported for 5 min (or never)
    replacement_share_today  share of this route's revisions today with
                    schedule_relationship REPLACEMENT (trips outside the GTFS)
  rail exposure (RAIL, v2; aim2/railmap.py maps bus routes to the rail lines whose
  stations they run past, score = share of that line's stations)
    rail_alert_2h    sum over exposed rail lines of score x alert changes in the last 2 h
    rail_closure_day max exposure score among rail lines with a closure alert in force
                    (active_period when the archive has it, else a closure-headed alert
                    seen since 04:00)

Output: data/aim2/kinfeat_<date>.npz, row-aligned with residuals_<date>.npz (NaN =
unknown). The archive scan is throttled and aborts when the live collector stalls.
"""
from __future__ import annotations

import argparse
import json
import math
import sqlite3
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from aim2.dataset import OUT_DIR, H_MIN, H_MAX, CHUNK, STALE_S, bus_route_keys       # noqa: E402
from aim2 import history as H                                                           # noqa: E402
from reconstruct import _midnight_epoch, _trip_stops, GTFS_DB, SERVICE_DAY_CUTOVER     # noqa: E402
from rtdata import COLLECTOR_DB                                                        # noqa: E402
from aim2 import railmap                                                                # noqa: E402

VERSION = "kinfeat-v2"
KIN = ("veh_seen", "fix_age_s", "dist_rem_m", "stops_rem", "speed_mps", "at_stop", "kin_eta_gap_s")
CHAIN = ("chain_known", "prev_dev_s", "prev_done", "prev_stops_rem", "layover_s", "chain_slack_s")
DISRUPT = ("alerts_2h", "alert_noservice_2h", "alert_reduced_2h", "alert_delay_2h", "cancel_today",
           "route_dropout_30m", "replacement_share_today")
RAIL = ("rail_alert_2h", "rail_closure_day")
FIELDS = KIN + CHAIN + DISRUPT + RAIL
SPEED_WINDOW_S, SPEED_MIN_DT_S, SPEED_CAP_MPS = 300, 30, 35.0
FIX_MAX_AGE_S = 1800          # a fix older than this says nothing about "now"
ALERT_WINDOW_S, DROPOUT_WINDOW_S, DROPOUT_STALE_S = 7200, 1800, 300
LAYOVER_MAX_S = 3 * 3600
EFFECT_NO_SERVICE, EFFECT_REDUCED, EFFECT_DELAYS, EFFECT_DETOUR = 1, 2, 3, 4
REPLACEMENT = 5               # TripDescriptor.ScheduleRelationship as stored in stu_rev.sched_rel


class TripLine:
    """Stop-to-stop polyline of a trip in local metres; projection and along-distances."""
    def __init__(self, stops):
        self.seq = [s[0] for s in stops]
        self.index = {q: i for i, q in enumerate(self.seq)}
        lat0, lon0 = stops[0][2], stops[0][3]
        kx, ky = 111_320.0 * math.cos(math.radians(lat0)), 110_540.0
        self.x = np.array([(s[3] - lon0) * kx for s in stops]); self.y = np.array([(s[2] - lat0) * ky for s in stops])
        self.kx, self.ky, self.lat0, self.lon0 = kx, ky, lat0, lon0
        dx, dy = np.diff(self.x), np.diff(self.y)
        self.seg_len = np.hypot(dx, dy)
        self.cum = np.concatenate([[0.0], np.cumsum(self.seg_len)])
        self.dx, self.dy = dx, dy
        self.sched_arr = [s[4] for s in stops]; self.sched_dep = [s[5] for s in stops]

    def progress(self, lat, lon):
        """(along_m, fractional stop index, perpendicular distance) of a fix."""
        px, py = (lon - self.lon0) * self.kx, (lat - self.lat0) * self.ky
        if len(self.seg_len) == 0:
            return 0.0, 0.0, math.hypot(px - self.x[0], py - self.y[0])
        L2 = np.maximum(self.seg_len ** 2, 1e-6)
        t = np.clip(((px - self.x[:-1]) * self.dx + (py - self.y[:-1]) * self.dy) / L2, 0.0, 1.0)
        cx, cy = self.x[:-1] + t * self.dx, self.y[:-1] + t * self.dy
        d = np.hypot(px - cx, py - cy)
        i = int(np.argmin(d))
        return float(self.cum[i] + t[i] * self.seg_len[i]), float(i + t[i]), float(d[i])

    def along_of_seq(self, seq):
        i = self.index.get(seq)
        return None if i is None else (float(self.cum[i]), i)


class DayState:
    """Causal state for one service day. Feed it fixes, alerts, confirmed visits and
    revisions in availability order; ask for features at an issue time."""
    def __init__(self, lines: dict, n_stops: dict, mid: int, rail_map: dict | None = None):
        self.lines, self.n_stops, self.mid = lines, n_stops, mid
        self.rail_map = rail_map or {}
        self.rail_alerts = {}    # rail key -> deque[(ts, effect)]
        self.rail_closure = {}   # rail key -> list[(start, end)] closure windows (end None = open)
        self.fix = {}            # trip -> (ts, along, frac_idx, status)
        self.track = {}          # trip -> deque[(ts, along)] within SPEED_WINDOW_S
        self.trip_vehicle = {}   # trip -> vehicle id of its latest fix
        self.veh_trips = {}      # vehicle -> [trip ids in order of first appearance]
        self.veh_current = {}    # vehicle -> trip of its latest fix
        self.visit = {}          # trip -> (seq, dev, known, n_confirmed)
        self.alerts = {}         # route -> deque[(ts, effect)]
        self.cancel = {}         # route -> count today
        self.route_trips = {}    # route -> {trip: last revision ts}
        self.rel = {}            # route -> [n_all, n_replacement]
        self.dropout_cache = {}  # route -> (minute, value)

    # ---- events
    def add_fix(self, ts, trip, vehicle, lat, lon, status):
        line = self.lines.get(trip)
        if line is None or lat is None or lon is None:
            return
        along, frac, _ = line.progress(lat, lon)
        self.fix[trip] = (ts, along, frac, status)
        dq = self.track.setdefault(trip, deque())
        if not dq or ts > dq[-1][0]:
            dq.append((ts, along))
        while dq and dq[0][0] < ts - SPEED_WINDOW_S:
            dq.popleft()
        if vehicle:
            self.trip_vehicle[trip] = vehicle
            seq = self.veh_trips.setdefault(vehicle, [])
            if trip not in seq:
                seq.append(trip)
            self.veh_current[vehicle] = trip

    def add_alert(self, ts, routes, effect, header, active_start=None, active_end=None):
        text = (header or "").lower()
        for rk in routes:
            self.alerts.setdefault(rk, deque()).append((ts, effect))
            if effect == EFFECT_REDUCED and "cancel" in text:
                self.cancel[rk] = self.cancel.get(rk, 0) + 1
            self.rail_alerts.setdefault(rk, deque()).append((ts, effect))
            if "closure" in text or "closed" in text or "track" in text:
                # archived alerts before 2026-09-08 carry no active period: fall back to the
                # header's own timing words, otherwise 24 h from the observation
                if active_start is None or active_end is None:
                    kind = ("weekend" if "weekend" in text else "night" if ("late night" in text or "evening" in text or "overnight" in text)
                            else "weekday" if "weekday" in text else "day")
                    self.rail_closure.setdefault(rk, []).append((ts, None, kind))
                else:
                    self.rail_closure.setdefault(rk, []).append((active_start, active_end, "period"))

    def add_visit(self, known, trip, seq, dev):
        prev = self.visit.get(trip)
        n = (prev[3] if prev else 0) + 1
        if prev is None or seq >= prev[0]:
            self.visit[trip] = (seq, dev, known, n)
        else:
            self.visit[trip] = (prev[0], prev[1], prev[2], n)

    def note_revision(self, ts, route, trip, sched_rel):
        self.route_trips.setdefault(route, {})[trip] = ts
        c = self.rel.setdefault(route, [0, 0]); c[0] += 1; c[1] += (sched_rel == REPLACEMENT)

    # ---- queries
    def dropout(self, ts, route):
        minute = ts // 60
        cached = self.dropout_cache.get(route)
        if cached and cached[0] == minute:
            return cached[1]
        trips = self.route_trips.get(route, {})
        active = [t for t, last in trips.items() if last >= ts - DROPOUT_WINDOW_S]
        for t in [t for t, last in trips.items() if last < ts - 2 * DROPOUT_WINDOW_S]:
            del trips[t]
        if not active:
            value = float("nan")
        else:
            stale = sum(1 for t in active if t not in self.fix or ts - self.fix[t][0] > DROPOUT_STALE_S)
            value = stale / len(active)
        self.dropout_cache[route] = (minute, value)
        return value

    def features(self, ts, trip, route, seq, h) -> np.ndarray:
        f = np.full(len(FIELDS), np.nan, np.float32)
        line = self.lines.get(trip)
        # KIN
        fx = self.fix.get(trip)
        f[0] = 1.0 if fx is not None else 0.0
        if fx is not None and line is not None:
            fts, along, frac, status = fx
            age = ts - fts
            f[1] = age
            if age <= FIX_MAX_AGE_S:
                tgt = line.along_of_seq(seq)
                if tgt is not None:
                    f[2] = tgt[0] - along
                    f[3] = tgt[1] - frac
                dq = self.track.get(trip)
                if dq and dq[-1][0] - dq[0][0] >= SPEED_MIN_DT_S:
                    v = (dq[-1][1] - dq[0][1]) / (dq[-1][0] - dq[0][0])
                    f[4] = float(min(max(v, 0.0), SPEED_CAP_MPS))
                f[5] = 1.0 if status == 1 else 0.0
                if np.isfinite(f[2]) and np.isfinite(f[4]) and f[2] >= 0:
                    f[6] = f[2] / max(f[4], 1.0) - h
        # CHAIN
        veh = self.trip_vehicle.get(trip)
        prev = None
        if veh:
            order = self.veh_trips.get(veh, [])
            if trip in order:
                i = order.index(trip)
                prev = order[i - 1] if i > 0 else None
        f[7] = 1.0 if prev is not None else 0.0
        if prev is not None:
            pv = self.visit.get(prev)
            n_prev = self.n_stops.get(prev)
            if pv is not None:
                f[8] = pv[1]
            done = self.veh_current.get(veh) == trip or (pv is not None and n_prev and pv[0] >= line_last_seq(self.lines.get(prev)))
            f[9] = 1.0 if done else 0.0
            pl = self.lines.get(prev)
            if done:
                f[10] = 0.0                                   # finished: nothing of the previous trip is left
            elif pl is not None and pv is not None and pv[0] in pl.index:
                f[10] = len(pl.seq) - 1 - pl.index[pv[0]]     # stops after the last confirmed one
            elif n_prev:
                f[10] = n_prev                                # nothing confirmed yet
            pl, tl = self.lines.get(prev), line
            if pl is not None and tl is not None:
                lay = tl.sched_dep[0] - pl.sched_arr[-1]
                if -LAYOVER_MAX_S <= lay <= LAYOVER_MAX_S:
                    f[11] = lay
                    if pv is not None:
                        f[12] = lay - pv[1]
        # DISRUPT
        dq = self.alerts.get(route)
        if dq is not None:
            while dq and dq[0][0] < ts - ALERT_WINDOW_S:
                dq.popleft()
            f[13] = len(dq)
            f[14] = sum(1 for _, e in dq if e == EFFECT_NO_SERVICE)
            f[15] = sum(1 for _, e in dq if e == EFFECT_REDUCED)
            f[16] = sum(1 for _, e in dq if e in (EFFECT_DELAYS, EFFECT_DETOUR))
        else:
            f[13:17] = 0.0
        f[17] = self.cancel.get(route, 0)
        f[18] = self.dropout(ts, route)
        c = self.rel.get(route)
        f[19] = (c[1] / c[0]) if c and c[0] else np.nan
        # RAIL
        f[20] = 0.0; f[21] = 0.0
        for rail_key, score in self.rail_map.get(route, {}).items():
            dq = self.rail_alerts.get(rail_key)
            if dq:
                while dq and dq[0][0] < ts - ALERT_WINDOW_S:
                    dq.popleft()
                f[20] += score * len(dq)
            for start, end, kind in self.rail_closure.get(rail_key, ()):
                if kind == "period":
                    in_force = start <= ts <= end
                else:
                    lt = time.localtime(ts)
                    recent = 0 <= ts - start <= (6 * 86400 if kind == "weekend" else 86400)   # weekend closures are announced days ahead
                    in_force = recent and ((kind == "weekend" and lt.tm_wday >= 5) or (kind == "weekday" and lt.tm_wday < 5)
                                           or (kind == "night" and (lt.tm_hour >= 21 or lt.tm_hour < 5)) or kind == "day")
                if in_force:
                    f[21] = max(f[21], score)
        return f


def line_last_seq(line):
    return line.seq[-1] if line is not None else float("inf")


def _pack(ots_off, node, h, seq):
    return (((ots_off.astype(np.int64) << 34) | (node.astype(np.int64) << 20))
            | (h.astype(np.int64) << 8)) | np.minimum(seq.astype(np.int64), 255)


def _route_keys(informed_json):
    try:
        ents = json.loads(informed_json or "[]")
    except json.JSONDecodeError:
        return set()
    return {e["route"].split("-", 1)[0].upper() for e in ents if e.get("route")}


def build(date: str) -> Path:
    t0 = time.time()
    node_ids = [n["stop_id"] for n in json.loads((OUT_DIR / "nodes.json").read_text())]
    route_ids = json.loads((OUT_DIR / "routes.json").read_text())
    nodes = {s: i for i, s in enumerate(node_ids)}; routes = {r: i for i, r in enumerate(route_ids)}
    bus = bus_route_keys()
    mid = _midnight_epoch(date); lo = mid + SERVICE_DAY_CUTOVER * 3600; hi = lo + 86400
    with np.load(OUT_DIR / f"residuals_{date}.npz") as z:
        keys = _pack(z["obs_ts"] - lo, z["node"], z["h"], z["seq"]); n_rows = len(keys)
    order = np.argsort(keys, kind="stable"); skeys = keys[order]
    out = np.full((n_rows, len(FIELDS)), np.nan, np.float32)

    gx = sqlite3.connect(f"file:{GTFS_DB}?mode=ro", uri=True)
    lines, n_stops = {}, {}
    def line_of(trip):
        if trip not in lines:
            stops = _trip_stops(gx, trip)
            ok = stops and all(s[2] is not None and s[3] is not None for s in stops)
            lines[trip] = TripLine(stops) if ok else None
            n_stops[trip] = len(stops) if stops else 0
        return lines[trip]
    state = DayState(lines, n_stops, mid, railmap.load())

    cx = sqlite3.connect(f"file:{COLLECTOR_DB}?mode=ro", uri=True, timeout=30)
    cycles = np.array([t for t, in cx.execute("SELECT DISTINCT obs_ts FROM poll_log WHERE obs_ts >= ? AND obs_ts < ? ORDER BY obs_ts",
                                              (lo - 3 * 3600, hi))], np.int64)
    latest = cx.execute("SELECT MAX(obs_ts) FROM poll_log").fetchone()[0] or 0
    monitor_live = time.time() - latest < STALE_S

    def stream(sql, params, lo_ts):
        cursor_ts, cursor_id = lo_ts, 0
        while True:
            rows = cx.execute(sql, (*params, cursor_ts, cursor_ts, cursor_id, CHUNK)).fetchall()
            if not rows:
                return
            cursor_id, cursor_ts = rows[-1][0], rows[-1][1]
            for r in rows:
                yield r
            time.sleep(0.02)
    fixes = stream("""SELECT rowid, obs_ts, trip_id, vehicle_id, lat, lon, cur_status FROM vpos INDEXED BY ix_vpos_ts
                      WHERE obs_ts >= ? AND obs_ts < ? AND trip_id != '' AND lat IS NOT NULL
                      AND (obs_ts > ? OR (obs_ts = ? AND rowid > ?)) ORDER BY obs_ts, rowid LIMIT ?""",
                   (lo - 3 * 3600, hi), lo - 3 * 3600)
    acols = {r[1] for r in cx.execute("PRAGMA table_info(alerts)")}
    period = "active_start, active_end" if "active_start" in acols else "NULL, NULL"
    alerts = cx.execute(f"""SELECT obs_ts, effect, header, informed, {period} FROM alerts
                            WHERE obs_ts >= ? AND obs_ts < ? ORDER BY obs_ts""", (lo - 3 * 3600, hi)).fetchall()
    visits = sorted(H.confirmed_visits(date, lo - 3 * 3600, hi), key=lambda v: v[0])
    print(f"{date}: {len(visits):,} confirmed visits, {len(alerts)} alert changes, {len(cycles)} cycles ({time.time()-t0:.0f}s)", flush=True)

    pending_fix = next(fixes, None); ai = vi = 0; n_fix = 0
    def release(until):
        """Everything committed by `until`: fixes at their next cycle, alerts and visits by known time."""
        nonlocal pending_fix, ai, vi, n_fix
        while pending_fix is not None:
            _, fts, trip, veh, lat, lon, status = pending_fix
            i = int(np.searchsorted(cycles, fts, side="right"))
            if i == len(cycles):
                pending_fix = next(fixes, None); continue        # commit time unknown: never usable
            if int(cycles[i]) > until:
                break
            if trip.split("-")[0] and line_of(trip) is not None:
                state.add_fix(fts, trip, veh or "", lat, lon, status); n_fix += 1
            pending_fix = next(fixes, None)
        while ai < len(alerts) and alerts[ai][0] < until:
            ts_, eff, header, informed, a_start, a_end = alerts[ai]; ai += 1
            state.add_alert(ts_, _route_keys(informed), eff, header, a_start, a_end)
        while vi < len(visits) and visits[vi][0] <= until:
            known, vtrip, vseq, _, _, arr, dep, sa, sd = visits[vi]; vi += 1
            state.add_visit(known, vtrip, vseq, (dep - sd) if vseq == 1 else (arr - sa))

    scanned = matched = 0
    for _, ots, trip, rid, sid, seq, pred, sched_rel in stream(
            """SELECT rowid, obs_ts, trip_id, route_id, stop_id, stop_seq, pred_arrival, sched_rel FROM stu_rev INDEXED BY ix_stu_ts
               WHERE obs_ts >= ? AND obs_ts < ? AND (obs_ts > ? OR (obs_ts = ? AND rowid > ?)) ORDER BY obs_ts, rowid LIMIT ?""",
            (lo, hi), lo):
        scanned += 1
        release(ots)
        rk = rid.split("-", 1)[0].upper()
        if rk not in bus:
            continue
        state.note_revision(ots, rk, trip, sched_rel)
        node = nodes.get(sid); h = pred - ots
        if node is None or seq is None or seq <= 1 or not (H_MIN <= h <= H_MAX):
            continue
        key = ((int(ots - lo) << 34) | (node << 20) | (int(h) << 8)) | min(int(seq), 255)
        pos = int(np.searchsorted(skeys, key))
        if pos < len(skeys) and skeys[pos] == key:
            line_of(trip)
            out[order[pos]] = state.features(ots, trip, rk, int(seq), h); matched += 1
        if scanned % 200000 == 0 and monitor_live:
            last = cx.execute("SELECT MAX(obs_ts) FROM poll_log").fetchone()[0] or 0
            if time.time() - last >= STALE_S:
                raise RuntimeError("Collector is stale; stopping kinfeat build to avoid contention.")
    cx.close(); gx.close()
    path = OUT_DIR / f"kinfeat_{date}.npz"; tmp = path.with_suffix(".part.npz")
    np.savez_compressed(tmp, **{k: out[:, i] for i, k in enumerate(FIELDS)}, feature_version=VERSION, date=date,
                        node_ids=node_ids, route_ids=route_ids, n_rows=n_rows, n_scanned=scanned, n_matched=matched, n_fixes=n_fix)
    tmp.replace(path)
    cov = {k: float(np.isfinite(out[:, FIELDS.index(k)]).mean()) for k in ("dist_rem_m", "speed_mps", "prev_dev_s", "route_dropout_30m")}
    rail_share = float(np.nanmean(out[:, FIELDS.index("rail_closure_day")] > 0))
    seen = float(np.nanmean(out[:, 0])); chain = float(np.nanmean(out[:, 7]))
    print(f"{path.name}: {matched:,}/{n_rows:,} rows; fixes used {n_fix:,}; veh_seen {seen:.2f} chain_known {chain:.2f}; "
          f"coverage dist {cov['dist_rem_m']:.2f} speed {cov['speed_mps']:.2f} prev_dev {cov['prev_dev_s']:.2f} "
          f"dropout {cov['route_dropout_30m']:.2f} rail_closure {rail_share:.2f}  ({time.time()-t0:.0f}s)", flush=True)
    return path


def load_kinfeat(data: dict) -> dict | None:
    """Row-aligned KIN/CHAIN/DISRUPT fields for a load_days() dataset, or None when no
    cache exists for any of its days; a partial or stale cache fails closed."""
    paths = [OUT_DIR / f"kinfeat_{d}.npz" for d in data["days"]]
    present = [p.exists() for p in paths]
    if not any(present):
        return None
    if not all(present):
        raise FileNotFoundError("kinfeat cache incomplete; run python aim2/kinfeat.py --all")
    cached_rows = 0
    for p in paths:                                   # row count first: a synthetic dataset gets None, not an error
        with np.load(p, allow_pickle=False) as z:
            cached_rows += int(z["n_rows"])
    if cached_rows != len(data["y"]):
        print(f"kinfeat skipped: dataset has {len(data['y']):,} rows, cache {cached_rows:,}", flush=True)
        return None
    node_ids = [n["stop_id"] for n in json.loads((OUT_DIR / "nodes.json").read_text())]
    parts = {k: [] for k in FIELDS}
    for p, d in zip(paths, data["days"]):
        with np.load(p, allow_pickle=False) as z:
            if str(z["feature_version"]) != VERSION or str(z["date"]) != d or not np.array_equal(z["node_ids"], node_ids):
                raise ValueError(f"Stale/incompatible kinfeat cache: {p}; rebuild with python aim2/kinfeat.py --all")
            for k in FIELDS:
                parts[k].append(z[k])
    return {k: np.concatenate(v) for k, v in parts.items()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--date", action="append")
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    dates = (sorted(p.stem.split("_")[1] for p in OUT_DIR.glob("residuals_*.npz")) if args.all else args.date or [])
    if not dates:
        ap.error("choose --date YYYY-MM-DD or --all")
    for d in dates:
        cached = OUT_DIR / f"kinfeat_{d}.npz"
        if args.all and cached.exists():
            with np.load(cached, allow_pickle=False) as z:
                if str(z["feature_version"]) == VERSION:
                    continue
        build(d)

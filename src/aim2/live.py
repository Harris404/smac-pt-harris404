"""
aim2/live.py - the served residual model: the frozen LightGBM v8 quantile boosters on
features rebuilt live, with density x horizon CQR shifts refitted every day.

Serving is the offline pipeline run forward in time. Every column the boosters were
trained on is rebuilt here from the same sources with the same rules, for the moment
a tool call happens:

    raw-feed lag bins        history.py rules (add_rows / add_observed), the 6 completed
                             five-minute bins before the current one
    trip features            tripfeat.py rules: the trip's confirmed upstream trail, the
                             prediction's own revision window, headway state, published
                             gaps to neighbours, the operator's realised error upstream
    kinematics / vehicle
    chain / disruption /
    rail exposure            kinfeat.DayState, the offline class itself
    weather                  weather.py sites, completed hours from Open-Meteo
    training priors          the bundle's frozen node/route encodings and density strata

Confirmed visits come from arrivals.db rows published by `reconstruct.py --stream`
(t_known = publication time). The offline caches replay the archive with the same
matcher and release each fix at the next collector cycle; both are causal, the live
source is a minute earlier at most. aim2/live_check.py measures the difference.

State is warmed from the archive over the last WARM_H hours (a (trip, stop) prediction
lives about an hour, alerts count over two hours, lag bins over 30 minutes), the
day-level counters are seeded from SQL aggregates since 04:00, then the collector
tables are tailed. The service day rolls over at 04:00 as everywhere else. The state is
"warm" only once the revision database reaches back to the start of that window: always
on the archive, up to WARM_H hours after a restart on a machine whose database is the
agent's own feed recorder (recorder.py; arrivals.db is then absent and no visit is ever
confirmed). Model files come from data/aim2 or, without it, the tier-2 bundle's copy under
src/.cache/tier1/aim2 (rtdata.AIM2_DIR).

Shifts: live/shifts_<date>.json written by aim2/live_calibrate.py from the newest
complete service days; the newest file is used and its age is reported with every
answer. No shift file, a cold state, an origin stop, an unknown stop or a horizon
outside 30 s .. 60 min all return None, and the caller falls back to the lookup
quantiles - the model never answers with a guess.
"""
from __future__ import annotations

import json
import os
import sqlite3
import sys
import threading
import time
from collections import deque
from datetime import date as _date, datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from aim2.dataset import OUT_DIR, H_MIN, H_MAX, CHUNK                                # noqa: E402
from aim2.data import TRIPFEAT_FIELDS, H_BANDS, BIN_S                               # noqa: E402
from aim2 import kinfeat as K, weather as W, mondrian as C, metrics as M, artifacts as A  # noqa: E402
from aim2.history import T as GRID_T, OBS_CAP_S                                      # noqa: E402
from aim2.tripfeat import upstream_path, node_static, REV_WINDOW_S, ERR_HORIZONS, GAP_FRESH_S  # noqa: E402
from reconstruct import _midnight_epoch, _service_date, _trip_stops, GTFS_DB, SERVICE_DAY_CUTOVER  # noqa: E402
from rtdata import COLLECTOR_DB, ARRIVALS_DB                                         # noqa: E402

LIVE_DIR = Path(os.environ.get("SMAC_LIVE_DIR", OUT_DIR / "live"))
MODEL_JSON = LIVE_DIR / "model.json"
WARM_H = 4.0
REFRESH_S = 60.0
WEATHER_REFRESH_S = 1800.0
SHIFT_MAX_AGE_DAYS = 7          # older shifts are still applied, but flagged stale
METHOD = "lgbm-v8 residual quantiles + density x horizon CQR"
HB_NAMES = [b[2] for b in H_BANDS]
GROUP_NAME = {lab: name for lab, name in C.DH_GROUPS}


# ------------------------------------------------------------------ the model

class LiveModel:
    """The frozen boosters and their bound context, verified against the bundle."""

    def __init__(self, results: Path, tag: str = "lgbm"):
        import lightgbm as lgb
        self.results, self.tag = Path(results), tag
        bundle = json.loads((self.results / f"{tag}_bundle.json").read_text())
        if bundle.get("kind") != "lgbm" or bundle.get("artifact_version") != A.VERSION:
            raise ValueError("Deployed bundle is not a bound LightGBM run")
        for entry in [bundle["context"], *bundle["models"]]:
            A._verify(self.results, entry)
        with np.load(self.results / bundle["context"]["file"], allow_pickle=False) as z:
            ctx = {k: z[k] for k in z.files}
        self.node_ids = [n["stop_id"] for n in json.loads((OUT_DIR / "nodes.json").read_text())]
        self.route_ids = json.loads((OUT_DIR / "routes.json").read_text())
        if (not np.array_equal(ctx["node_ids"], self.node_ids)
                or not np.array_equal(ctx["route_ids"], self.route_ids)):
            raise ValueError("Node/route universe changed since the model was fitted")
        self.strata, self.density = ctx["strata"], ctx["density"]
        self.node_mean, self.node_std, self.route_mean = ctx["node_mean"], ctx["node_std"], ctx["route_mean"]
        meta = bundle["metadata"]
        self.names: list[str] = list(meta["features"])
        self.best = {float(a): int(n) for a, n in meta["best_iterations"].items()}
        self.trip_features = bool(meta.get("trip_features"))
        self.kinfeat, self.weather = bool(meta.get("kinfeat")), bool(meta.get("weather"))
        self.run_id, self.days = bundle["run_id"], bundle["days"]
        self.boosters = {a: lgb.Booster(model_file=str(self.results / f"{tag}_q{int(a*100)}.txt")) for a in M.ALPHAS}
        n_feat = self.boosters[0.5].num_feature()
        if n_feat != len(self.names):
            raise ValueError(f"Booster expects {n_feat} features, bundle lists {len(self.names)}")
        self.threads = 2                      # a tool call scores a handful of rows; batch jobs raise this

    def predict(self, X: np.ndarray):
        pred = [self.boosters[a].predict(X, num_iteration=self.best[a], num_threads=self.threads).astype(np.float32)
                for a in M.ALPHAS]
        q10 = pred[0]; q50 = np.maximum(pred[1], q10)
        return q10, q50, np.maximum(pred[2], q50)


def _pointer_stamp() -> tuple:
    """Identity of live/model.json on disk (mtime and size), for change detection."""
    try:
        st = MODEL_JSON.stat()
        return (st.st_mtime_ns, st.st_size)
    except FileNotFoundError:
        return (0, 0)


def deployed() -> tuple[Path, str]:
    """(results dir, tag) named by live/model.json; paths relative to data/aim2."""
    if not MODEL_JSON.exists():
        raise FileNotFoundError(f"{MODEL_JSON} names no deployed model")
    m = json.loads(MODEL_JSON.read_text())
    results = Path(m["results"])
    if not results.is_absolute():
        results = OUT_DIR / results
    return results, m.get("tag", "lgbm")


# ----------------------------------------------------------------- the shifts

def load_shifts(live_dir: Path = LIVE_DIR) -> dict | None:
    files = sorted(live_dir.glob("shifts_*.json"))
    if not files:
        return None
    s = json.loads(files[-1].read_text())
    if s.get("scheme") != "density_horizon" or "shifts" not in s:
        raise ValueError(f"{files[-1].name}: not a density x horizon shift file")
    s["file"] = files[-1].name
    return s


def group_of(stratum: int, hband: int) -> str:
    lab = int(C.combine_groups(np.asarray([stratum]), np.asarray([hband]))[0])
    return GROUP_NAME.get(lab, "unseen")


def apply_shift(q10: float, q50: float, q90: float, group: str, shifts: dict) -> tuple[float, float, dict]:
    """One row of mondrian.apply_mondrian: signed one-sided CQR, median anchored."""
    table = shifts["shifts"]
    s = table.get(group) or table.get("unseen") or table["global"]
    lo, hi = q10 - s["q10_down"], q90 + s["q90_up"]
    return min(lo, q50), max(hi, q50), s


# ------------------------------------------------------------ raw-feed bins

class LiveGrid:
    """history.py's grid for the current service day, kept as a ring of recent bins.

    add_row mirrors history.add_rows for one revision (including the revision step
    state kept for every row), add_observed mirrors add_observed; lag() returns the
    lag features lgbm.lag_features derives from the finished grid, for one sample.
    """
    NODE = ("count", "delay_count", "delay_sum", "h_sum", "rev_count", "rev_step_sum", "rev_abs_sum",
            "obs_count", "obs_delay_sum")
    ROUTE = ("route_count", "route_delay_count", "route_delay_sum", "route_obs_count", "route_obs_delay_sum")
    KEEP = 8

    def __init__(self, nodes: dict, routes: dict, midnight: int):
        self.nodes, self.routes, self.mid = nodes, routes, midnight
        self.bins: dict[int, dict] = {}
        self.state: dict[tuple, int] = {}

    def _bin(self, b: int) -> dict:
        g = self.bins.get(b)
        if g is None:
            g = self.bins[b] = {**{k: {} for k in self.NODE}, **{k: {} for k in self.ROUTE}}
            for old in [x for x in self.bins if x < b - self.KEEP]:
                del self.bins[old]
        return g

    @staticmethod
    def _add(d: dict, key: int, v: float) -> None:
        d[key] = d.get(key, 0.0) + v

    def add_row(self, ots: int, route_id: str, stop_id: str, seq, pred, delay, trip: str | None) -> None:
        step = None
        if trip is not None and pred is not None:
            prev = self.state.get((trip, seq))
            if prev is not None:
                step = pred - prev
            self.state[(trip, seq)] = pred
        node, route = self.nodes.get(stop_id), self.routes.get(route_id.split("-", 1)[0].upper())
        if node is None or route is None or seq is None or seq <= 1 or pred is None:
            return
        h = pred - ots
        b = (ots - self.mid) // BIN_S
        if not (H_MIN <= h <= H_MAX and 0 <= b < GRID_T):
            return
        g = self._bin(int(b))
        if step is not None:
            self._add(g["rev_count"], node, 1); self._add(g["rev_step_sum"], node, step)
            self._add(g["rev_abs_sum"], node, abs(step))
        self._add(g["count"], node, 1); self._add(g["h_sum"], node, h); self._add(g["route_count"], route, 1)
        if delay is not None:
            self._add(g["delay_count"], node, 1); self._add(g["delay_sum"], node, delay)
            self._add(g["route_delay_count"], route, 1); self._add(g["route_delay_sum"], route, delay)

    def add_observed(self, t_known: float, stop_id: str, route_key: str, dev: float) -> None:
        node, route = self.nodes.get(stop_id), self.routes.get(route_key)
        if node is None or route is None or t_known is None or dev is None:
            return
        b = int((t_known - self.mid) // BIN_S)
        if abs(dev) <= OBS_CAP_S and 0 <= b < GRID_T:
            g = self._bin(b)
            self._add(g["obs_count"], node, 1); self._add(g["obs_delay_sum"], node, dev)
            self._add(g["route_obs_count"], route, 1); self._add(g["route_obs_delay_sum"], route, dev)

    def _sum(self, key: str, idx: int, b: int, k: int) -> float:
        lo = max(b - k, 0)
        return float(sum(self.bins[x][key].get(idx, 0.0) for x in range(lo, b) if x in self.bins))

    def lag(self, node: int, route: int, b: int) -> dict[str, float]:
        """Completed bins strictly before b, exactly as lgbm.lag_features reads the grid."""
        b = int(min(max(b, 0), GRID_T - 1))
        f = {}
        for k in (1, 3, 6):
            n, nv, s = self._sum("count", node, b, k), self._sum("delay_count", node, b, k), self._sum("delay_sum", node, b, k)
            f[f"lag{k}_n"] = n; f[f"lag{k}_delay_n"] = nv; f[f"lag{k}_delay"] = s / nv if nv > 0 else np.nan
        n, nv, s = self._sum("route_count", route, b, 3), self._sum("route_delay_count", route, b, 3), self._sum("route_delay_sum", route, b, 3)
        f["rlag3_n"] = n; f["rlag3_delay_n"] = nv; f["rlag3_delay"] = s / nv if nv > 0 else np.nan
        for k in (1, 3, 6):
            n, s = self._sum("obs_count", node, b, k), self._sum("obs_delay_sum", node, b, k)
            f[f"olag{k}_n"] = n; f[f"olag{k}_delay"] = s / n if n > 0 else np.nan
        n, s = self._sum("route_obs_count", route, b, 3), self._sum("route_obs_delay_sum", route, b, 3)
        f["rolag3_n"] = n; f["rolag3_delay"] = s / n if n > 0 else np.nan
        for k in (1, 3):
            n = self._sum("rev_count", node, b, k)
            f[f"vlag{k}_n"] = n
            f[f"vlag{k}_step"] = self._sum("rev_step_sum", node, b, k) / n if n > 0 else np.nan
            f[f"vlag{k}_abs"] = self._sum("rev_abs_sum", node, b, k) / n if n > 0 else np.nan
        return f


# ------------------------------------------------------------- trip features

def op_errors(rows, arr: float):
    """tripfeat.op_errors on (obs_ts, pred) rows in issue order: the operator's final
    pre-arrival error and its error at each horizon bucket before the arrival."""
    last, at = None, {}
    for ots_, pred_ in rows:
        if ots_ < arr:
            last = pred_
        for hb in ERR_HORIZONS:
            if ots_ <= arr - hb:
                at[hb] = pred_
    return (arr - last) if last is not None else None, {hb: arr - p for hb, p in at.items()}


class TripState:
    """tripfeat.py's per-day state, fed in availability order, queried at issue time.

    trip_vis   trip -> [(seq, dev, known, node, t_arr)] in confirmation order
    last_arr   (stop_id, route_key) -> (t_arr, sched_arr) of the latest confirmed arrival
    revs       (trip, seq) -> deque[(obs_ts, pred)] of archived revisions
    stop_preds (stop_id, route_key) -> {trip: (obs_ts, pred)} as the feed stood
    """

    def __init__(self, nodes: dict):
        self.nodes = nodes
        self.trip_vis: dict[str, list] = {}
        self.last_arr: dict[tuple, tuple] = {}
        self.revs: dict[tuple, deque] = {}
        self.stop_preds: dict[tuple, dict] = {}

    def add_visit(self, known, trip, seq, stop_id, route_key, t_arr, t_dep, sched_arr, sched_dep) -> None:
        dev = (t_dep - sched_dep) if seq == 1 else (t_arr - sched_arr)
        self.trip_vis.setdefault(trip, []).append((seq, dev, known, self.nodes.get(stop_id), t_arr))
        prev = self.last_arr.get((stop_id, route_key))
        if seq > 1 and (prev is None or t_arr > prev[0]):
            self.last_arr[(stop_id, route_key)] = (t_arr, sched_arr)

    def note(self, ots, trip, route_key, stop_id, seq, pred) -> None:
        """An archived revision that passed the sample filter (bus route, node, seq > 1, horizon)."""
        dq = self.revs.get((trip, seq))
        if dq is None:
            dq = self.revs[(trip, seq)] = deque()
        while dq and dq[0][0] < ots - REV_WINDOW_S:
            dq.popleft()
        dq.append((ots, pred))
        sp = self.stop_preds.setdefault((stop_id, route_key), {})
        sp[trip] = (ots, pred)
        if len(sp) > 40:
            for other in [t for t, (o_ts, _) in sp.items() if o_ts < ots - 1800]:
                del sp[other]

    def forget_before(self, ts: float) -> None:
        for key in [k for k, dq in self.revs.items() if not dq or dq[-1][0] < ts]:
            del self.revs[key]
        for key in [k for k, sp in self.stop_preds.items() if all(o_ts < ts for o_ts, _ in sp.values())]:
            del self.stop_preds[key]

    def features(self, now, trip, route_key, stop_id, seq, h, pred, delay, sched_abs, n_stops,
                 n_routes_stop, is_station, hist_rows, first_seen) -> dict:
        f = {k: np.nan for k in TRIPFEAT_FIELDS}
        # revision dynamics of this very prediction: archived revisions in the window, less
        # the archive's copy of the current one
        dq = self.revs.get((trip, seq))
        entries = [(t, p) for t, p in dq if t >= now - REV_WINDOW_S and t <= now] if dq else []
        if entries and entries[-1][1] == pred:
            entries = entries[:-1]
        if entries:
            preds = [p for _, p in entries] + [pred]
            f["rev_n"] = len(entries); f["rev_drift"] = pred - entries[0][1]
            f["rev_maxstep"] = max(abs(b - a) for a, b in zip(preds, preds[1:]))
        else:
            f["rev_n"] = 0; f["rev_drift"] = 0.0; f["rev_maxstep"] = 0.0
        f["rev_age"] = (now - first_seen) if first_seen is not None else 0.0
        # the trip's confirmed upstream trail, closest first
        path = upstream_path(self.trip_vis.get(trip, ()), seq)
        for k, (vseq, dev, known, _, _) in enumerate(path, 1):
            if k >= 2:
                f[f"path_dev{k}"] = dev; f[f"path_age{k}"] = now - known; f[f"path_gap{k}"] = seq - vseq
        if path:
            vseq, dev, known, _, arr = path[0]
            f["up_dev"] = dev; f["up_age"] = now - known; f["up_gap"] = seq - vseq
            if delay is not None:
                f["up_minus_delay"] = dev - delay
            err_last, err_at = op_errors(hist_rows(trip, vseq, arr), arr)
            if err_last is not None:
                f["up_op_err_last"] = err_last
            if err_at:
                hb = min(ERR_HORIZONS, key=lambda H_: abs(H_ - h))
                if hb in err_at:
                    f["up_op_err"] = err_at[hb]
        # published gaps to the buses behind / ahead at this stop, as the archive stood
        sp = self.stop_preds.get((stop_id, route_key))
        if sp:
            behind = ahead = None
            for other, (o_ts, o_pred) in sp.items():
                if other == trip or o_ts < now - GAP_FRESH_S or o_pred < now - 60 or o_ts > now:
                    continue
                if o_pred > pred and (behind is None or o_pred < behind):
                    behind = o_pred
                if o_pred < pred and (ahead is None or o_pred > ahead):
                    ahead = o_pred
            if behind is not None:
                f["gap_behind"] = behind - pred
            if ahead is not None:
                f["gap_ahead"] = pred - ahead
        if n_stops:
            f["route_pos"] = seq / n_stops
        f["n_routes_stop"] = n_routes_stop; f["stop_is_station"] = is_station
        prev = self.last_arr.get((stop_id, route_key))
        if sched_abs is not None and prev is not None and prev[0] < sched_abs and prev[1] < sched_abs:
            f["hw_actual"] = sched_abs - prev[0]; f["hw_sched"] = sched_abs - prev[1]
            if sched_abs - prev[1] > 60:
                f["hw_ratio"] = (sched_abs - prev[0]) / (sched_abs - prev[1])
        return f


# ---------------------------------------------------------------- the state

class LiveState:
    """Everything the boosters need, for the current service day, as of a moment.

    `visits` = "stream" (arrivals.db rows published by reconstruct.py --stream) or
    "replay" (history.confirmed_visits over the day, the offline rule; used by
    live_check.py). `fixes` = "next_cycle" (the training rule: a GPS fix is usable
    from the next recorded collector cycle, so kinematics are up to a minute old,
    exactly as the boosters saw them) or "committed" (a fix counts as soon as the
    collector has committed it: fresher, but fix_age_s then takes values the training
    matrix never contained; live_check.py measured a 2.6 s median / 23-38 s p95 shift
    of the median quantile on 8 Sep 2026).
    """

    def __init__(self, model: LiveModel, visits: str = "stream", fixes: str = "next_cycle",
                 warm_h: float = WARM_H):
        self.model = model
        self.nodes = {s: i for i, s in enumerate(model.node_ids)}
        self.routes = {r: i for i, r in enumerate(model.route_ids)}
        self.bus = set(model.route_ids)
        self.visit_source, self.fix_rule, self.warm_h = visits, fixes, warm_h
        self.lock = threading.RLock()
        # one connection each, shared by the refresh thread and the tool threads under self.lock
        self.gx = sqlite3.connect(f"file:{GTFS_DB}?mode=ro", uri=True, timeout=10, check_same_thread=False)
        self.cx = sqlite3.connect(f"file:{COLLECTOR_DB}?mode=ro", uri=True, timeout=10, check_same_thread=False)
        # arrivals.db is optional: without it (the server, fed by recorder.py) no visit is ever
        # confirmed and the confirmed-visit features stay at their "none yet" values
        self.ob = (sqlite3.connect(f"file:{ARRIVALS_DB}?mode=ro", uri=True, timeout=10, check_same_thread=False)
                   if visits == "stream" and ARRIVALS_DB.exists() else None)
        self.static = node_static(self.gx, model.node_ids)
        self.lat = np.asarray([n["lat"] for n in json.loads((OUT_DIR / "nodes.json").read_text())])
        self.site = W.site_of(self.lat)
        self.site_names = list(W.SITES)
        self.rail_map = K.railmap.load()
        self.scheduled_trips = {t for t, in self.gx.execute("SELECT trip_id FROM trips")}
        self.stops_cache: dict[str, list | None] = {}
        self.lines: dict[str, K.TripLine | None] = {}
        self.n_stops: dict[str, int] = {}
        self.weather_table: dict = {}
        self.weather_at = 0.0
        self.service_date = None
        self.ready = False
        self.warmed_at = None
        self.last_refresh = 0.0
        self.rows_seen = {"stu": 0, "vpos": 0, "obs": 0, "alerts": 0}

    # ---- schedule helpers
    def stops_of(self, trip: str):
        if trip not in self.stops_cache:
            self.stops_cache[trip] = _trip_stops(self.gx, trip)
        return self.stops_cache[trip]

    def line_of(self, trip: str):
        if trip not in self.lines:
            stops = self.stops_of(trip)
            ok = stops and all(s[2] is not None and s[3] is not None for s in stops)
            self.lines[trip] = K.TripLine(stops) if ok else None
            self.n_stops[trip] = len(stops) if stops else 0
        return self.lines[trip]

    # ---- day (re)initialisation
    def _init_day(self, until: float) -> None:
        self.service_date = _service_date(int(until))
        self.mid = _midnight_epoch(self.service_date)
        self.lo = self.mid + SERVICE_DAY_CUTOVER * 3600
        self.dow = _date.fromisoformat(self.service_date).weekday()
        self.day = K.DayState(self.lines, self.n_stops, self.mid, self.rail_map)
        self.trip = TripState(self.nodes)
        self.grid = LiveGrid(self.nodes, self.routes, self.mid)
        warm_start = max(self.lo, int(until - self.warm_h * 3600))
        # revisions from the warm window (the day from 04:00 when it is short), GPS from
        # 01:00 when the day is young (trips crossing 04:00), alerts and visits always from 01:00
        self.cursor = {"stu": (warm_start, 0),
                       "vpos": (warm_start if warm_start > self.lo else self.lo - 3 * 3600, 0),
                       "alerts": self.lo - 3 * 3600, "obs": float(self.lo - 3 * 3600)}
        self.cycles = None
        self.pending_fix = None
        self.replay_visits, self.replay_i = None, 0
        self.rows_seen = {k: 0 for k in self.rows_seen}
        self._seed(warm_start)

    def _seed(self, warm_start: int) -> None:
        """Day-level counters that the warm window would miss: the vehicle chain (order
        of first appearance since 01:00), route revision / replacement counts and the
        cancellation alerts since the day began. Alerts are always read from 01:00."""
        if warm_start <= self.lo:
            return
        rows = self.cx.execute("""
            SELECT vehicle_id, trip_id, MIN(obs_ts) AS t0 FROM vpos INDEXED BY ix_vpos_ts
            WHERE obs_ts >= ? AND obs_ts < ? AND trip_id != '' AND lat IS NOT NULL AND vehicle_id != ''
            GROUP BY vehicle_id, trip_id ORDER BY t0""", (self.lo - 3 * 3600, warm_start)).fetchall()
        for veh, trip, _ in rows:
            if trip.split("-")[0] and trip in self.scheduled_trips:
                seq = self.day.veh_trips.setdefault(veh, [])
                if trip not in seq:
                    seq.append(trip)
        for rid, n, n_rep in self.cx.execute("""
            SELECT route_id, COUNT(*), SUM(sched_rel = ?) FROM stu_rev INDEXED BY ix_stu_ts
            WHERE obs_ts >= ? AND obs_ts < ? GROUP BY route_id""", (K.REPLACEMENT, self.lo, warm_start)):
            rk = rid.split("-", 1)[0].upper()
            if rk in self.bus:
                c = self.day.rel.setdefault(rk, [0, 0]); c[0] += n; c[1] += (n_rep or 0)

    # ---- tails
    def _tail_stu(self, until: float) -> None:
        ts, rid_ = self.cursor["stu"]
        while True:
            rows = self.cx.execute("""
                SELECT rowid, obs_ts, trip_id, route_id, stop_id, stop_seq, pred_arrival, delay, sched_rel
                FROM stu_rev INDEXED BY ix_stu_ts
                WHERE obs_ts >= ? AND obs_ts <= ? AND (obs_ts > ? OR (obs_ts = ? AND rowid > ?))
                ORDER BY obs_ts, rowid LIMIT ?""", (ts, int(until), ts, ts, rid_, CHUNK)).fetchall()
            if not rows:
                break
            rid_, ts = rows[-1][0], rows[-1][1]
            for _, ots, trip, rid, sid, seq, pred, delay, rel in rows:
                self.grid.add_row(ots, rid, sid, seq, pred, delay, trip)
                rk = rid.split("-", 1)[0].upper()
                if rk not in self.bus:
                    continue
                self.day.note_revision(ots, rk, trip, rel)
                if pred is None or seq is None or seq <= 1 or self.nodes.get(sid) is None:
                    continue
                h = pred - ots
                if H_MIN <= h <= H_MAX:
                    self.trip.note(ots, trip, rk, sid, seq, pred)
            self.rows_seen["stu"] += len(rows)
            if len(rows) < CHUNK:
                break
        self.cursor["stu"] = (ts, rid_)

    def _load_cycles(self, until: float) -> None:
        self.cycles = np.array([t for t, in self.cx.execute(
            "SELECT DISTINCT obs_ts FROM poll_log WHERE obs_ts >= ? AND obs_ts <= ? ORDER BY obs_ts",
            (self.lo - 3 * 3600, int(until) + 3600))], np.int64)

    def _tail_vpos(self, until: float) -> None:
        if self.fix_rule == "next_cycle" and (self.cycles is None or (len(self.cycles) and self.cycles[-1] < until)):
            self._load_cycles(until)
        ts, rid_ = self.cursor["vpos"]
        while True:
            rows = self.cx.execute("""
                SELECT rowid, obs_ts, trip_id, vehicle_id, lat, lon, cur_status FROM vpos INDEXED BY ix_vpos_ts
                WHERE obs_ts >= ? AND obs_ts <= ? AND (obs_ts > ? OR (obs_ts = ? AND rowid > ?))
                  AND trip_id != '' AND lat IS NOT NULL
                ORDER BY obs_ts, rowid LIMIT ?""", (ts, int(until), ts, ts, rid_, CHUNK)).fetchall()
            if not rows:
                break
            stop_at = None
            for i, (rowid, fts, trip, veh, lat, lon, status) in enumerate(rows):
                if self.fix_rule == "next_cycle":
                    j = int(np.searchsorted(self.cycles, fts, side="right"))
                    if j == len(self.cycles) or self.cycles[j] > until:
                        stop_at = i; break                       # not yet released: resume here next time
                if trip.split("-")[0] and self.line_of(trip) is not None:
                    self.day.add_fix(fts, trip, veh or "", lat, lon, status)
                self.rows_seen["vpos"] += 1
            if stop_at is not None:
                last = rows[stop_at - 1] if stop_at > 0 else None
                if last is not None:
                    ts, rid_ = last[1], last[0]
                break
            rid_, ts = rows[-1][0], rows[-1][1]
            if len(rows) < CHUNK:
                break
        self.cursor["vpos"] = (ts, rid_)

    def _tail_alerts(self, until: float) -> None:
        acols = {r[1] for r in self.cx.execute("PRAGMA table_info(alerts)")}
        period = "active_start, active_end" if "active_start" in acols else "NULL, NULL"
        rows = self.cx.execute(f"""SELECT obs_ts, effect, header, informed, {period} FROM alerts
                                   WHERE obs_ts >= ? AND obs_ts < ? ORDER BY obs_ts""",
                               (self.cursor["alerts"], int(until))).fetchall()
        for ts_, eff, header, informed, a_start, a_end in rows:
            self.day.add_alert(ts_, K._route_keys(informed), eff, header, a_start, a_end)
        if rows:
            self.cursor["alerts"] = rows[-1][0] + 1
        self.rows_seen["alerts"] += len(rows)

    def _visit(self, known, trip, seq, sid, rk, arr, dep, sa, sd) -> None:
        dev = (dep - sd) if seq == 1 else (arr - sa)
        self.day.add_visit(known, trip, seq, dev)
        self.trip.add_visit(known, trip, seq, sid, rk, arr, dep, sa, sd)
        if seq > 1:
            self.grid.add_observed(known, sid, rk, dev)
        self.rows_seen["obs"] += 1

    def _tail_visits(self, until: float) -> None:
        if self.visit_source == "replay":
            if self.replay_visits is None:
                from aim2 import history as H
                self.replay_visits = sorted(H.confirmed_visits(self.service_date, self.lo - 3 * 3600, self.lo + 86400),
                                            key=lambda v: v[0])
            while self.replay_i < len(self.replay_visits) and self.replay_visits[self.replay_i][0] <= until:
                self._visit(*self.replay_visits[self.replay_i]); self.replay_i += 1
            return
        if self.ob is None:
            return
        rows = self.ob.execute("""
            SELECT t_known, trip_id, seq, stop_id, route_key, t_arr, t_dep, sched_arr, sched_dep
            FROM observed INDEXED BY ob_known WHERE t_known > ? AND t_known <= ? ORDER BY t_known""",
            (self.cursor["obs"], until)).fetchall()
        for known, trip, seq, sid, rk, arr, dep, sa, sd in rows:
            self._visit(known, trip, seq, sid, rk, arr, dep, sa, sd)
        if rows:
            self.cursor["obs"] = rows[-1][0]

    def _weather(self, until: float) -> None:
        if until - self.weather_at < WEATHER_REFRESH_S:
            return
        table = {}
        if W.CSV.exists():
            try:
                table.update(W._table())
            except Exception:
                pass
        try:
            table.update(W.fetch_table(days_back=1))
        except Exception:
            pass                                    # keep what we have; hours missing become NaN
        if table:
            self.weather_table = table
        self.weather_at = until

    def refresh(self, until: float | None = None, stu_until: float | None = None) -> None:
        """Bring the state up to `until` (default now). `stu_until` lets live_check.py
        hold back the revisions of the cycle being checked, as the offline builders do."""
        until = time.time() if until is None else until
        with self.lock:
            if self.service_date != _service_date(int(until)):
                self._init_day(until)
            self._tail_vpos(until); self._tail_alerts(until); self._tail_visits(until)
            self._tail_stu(until if stu_until is None else stu_until)
            self.trip.forget_before(until - 2 * 3600)
            if self.model.weather:
                self._weather(until)
            self.last_refresh = until
            if not self.ready and self._covered(until):
                self.ready, self.warmed_at = True, until

    def _covered(self, until: float) -> bool:
        """Does the revision database reach back to the start of the warm window? The
        archive always does; the agent's own recorder (recorder.py) starts empty, so for
        up to WARM_H hours after a restart the state is not warm and the tools answer with
        the lookup quantiles ("state warming up")."""
        warm_start = max(self.lo, int(until - self.warm_h * 3600))
        first = self.cx.execute("SELECT MIN(obs_ts) FROM poll_log").fetchone()[0]
        return first is not None and first <= warm_start + 2 * REFRESH_S

    # ---- per-sample helpers
    def first_seen(self, trip: str, seq: int, now: float):
        row = self.cx.execute("""
            SELECT MIN(obs_ts) FROM stu_rev INDEXED BY ix_stu_trip
            WHERE trip_id = ? AND stop_seq = ? AND obs_ts >= ? AND obs_ts <= ?
              AND pred_arrival - obs_ts BETWEEN ? AND ?""", (trip, int(seq), self.lo, int(now), H_MIN, H_MAX)).fetchone()
        return row[0] if row else None

    def hist_rows(self, trip: str, seq: int, arr: float):
        return self.cx.execute("""
            SELECT obs_ts, pred_arrival FROM stu_rev INDEXED BY ix_stu_trip
            WHERE trip_id = ? AND stop_seq = ? AND obs_ts >= ? AND obs_ts < ?
              AND pred_arrival - obs_ts BETWEEN ? AND ? ORDER BY obs_ts, rowid""",
            (trip, int(seq), self.lo, arr, H_MIN, H_MAX)).fetchall()

    def weather_for(self, node: int, now: float) -> dict:
        out = {k: np.nan for k in W.WEATHER_FIELDS}
        if not self.weather_table:
            return out
        site = self.site_names[int(self.site[node])]
        h0 = (int(now) // 3600) * 3600
        vals = [self.weather_table.get((site, datetime.fromtimestamp(h0 - back * 3600, W.TZ).strftime("%Y-%m-%dT%H:00")))
                for back in (1, 2, 3)]
        out["rain_1h_mm"] = vals[0][0] if vals[0] else np.nan
        out["rain_3h_mm"] = sum(v[0] for v in vals if v) if any(vals) else np.nan
        out["temp_c"] = vals[0][1] if vals[0] else np.nan
        return out

    def features(self, row: dict, now: float):
        """The model's feature vector for one live arrival row, or (None, reason)."""
        rk = str(row["route_key"]).upper(); sid = str(row["stop_id"]); seq = int(row["stop_seq"])
        trip = row["trip_id"]; pred = int(row["pred_arrival"]); delay = row.get("delay_s")
        route, node = self.routes.get(rk), self.nodes.get(sid)
        if route is None:
            return None, "route outside the model's bus routes"
        if node is None:
            return None, "stop outside the model's node universe"
        if seq <= 1:
            return None, "origin stop"
        h = pred - now
        if not (H_MIN <= h <= H_MAX):
            return None, "horizon outside 30 s .. 60 min"
        if not self.ready:                       # checked before the lock: warm-up holds it for a while
            return None, "state warming up"
        with self.lock:
            stops = self.stops_of(trip)
            if not stops:
                return None, "trip not in the GTFS index"
            sched = {s[0]: self.mid + s[4] for s in stops}
            if seq not in sched:
                return None, "stop sequence not in the trip's schedule"
            self.line_of(trip)
            sod = now - self.mid
            b = int(sod // BIN_S)
            hband = int(np.searchsorted([300, 900, 1800], h, side="right"))
            m = self.model
            cols = {"h": h, "hband": hband, "sod": sod, "dow": self.dow, "seq": seq,
                    "delay": np.nan if delay is None else float(delay),
                    "sched_dev": pred - sched[seq],
                    "node_density": m.density[node], "node_mean_y": m.node_mean[node],
                    "node_std_y": m.node_std[node], "route_mean_y": m.route_mean[route]}
            cols.update(self.grid.lag(node, route, b))
            if m.trip_features:
                cols.update(self.trip.features(
                    now, trip, rk, sid, seq, h, pred, delay, sched[seq], self.n_stops.get(trip, 0),
                    float(self.static["n_routes"][node]), float(self.static["is_station"][node]),
                    self.hist_rows, self.first_seen(trip, seq, now)))
            if m.kinfeat:
                kf = self.day.features(now, trip, rk, seq, h)
                for i, k in enumerate(K.FIELDS):
                    cols[k] = float(np.clip(kf[i], -3600, 3600)) if k == "kin_eta_gap_s" else float(kf[i])
            if m.weather:
                cols.update(self.weather_for(node, now))
            cols["route"] = route
        try:
            x = np.asarray([float(cols[n]) for n in m.names], np.float32)
        except KeyError as exc:
            raise ValueError(f"Live features lack a model column: {exc}") from None
        return x, {"node": node, "route": route, "hband": hband, "stratum": int(m.strata[node]), "h": h}


# -------------------------------------------------------------- the service

class LiveService:
    """Model + state + shifts behind one lock, warmed and refreshed by a daemon thread."""

    def __init__(self, results: Path | None = None, tag: str | None = None, start: bool = True):
        if results is None:
            results, tag = deployed()
        model = LiveModel(results, tag or "lgbm")
        self.pair = (model, LiveState(model))          # swapped as one when the pointer changes
        self.pointer_seen = _pointer_stamp()
        self.reloaded_at = None
        self.shifts, self.shifts_checked = None, 0.0
        self.error = None
        self.thread = None
        if start:
            self.thread = threading.Thread(target=self._loop, name="aim2-live", daemon=True)
            self.thread.start()

    @property
    def model(self) -> LiveModel:
        return self.pair[0]

    @property
    def state(self) -> "LiveState":
        return self.pair[1]

    def _loop(self) -> None:
        while True:
            try:
                self.state.refresh()
                self.error = None
                self._maybe_reload()
            except Exception as exc:              # keep serving the last good state; report it
                self.error = f"{type(exc).__name__}: {exc}"
            time.sleep(REFRESH_S)

    def _maybe_reload(self) -> None:
        """Follow live/model.json: the weekly retrain (aim2/live_retrain.py) switches the
        pointer after writing the new bundle and its shifts, and the served process picks
        the new boosters up here - warming the new state in this thread while the old pair
        keeps answering, then swapping both at once so features and boosters never mix."""
        stamp = _pointer_stamp()
        if stamp == self.pointer_seen:
            return
        self.pointer_seen = stamp
        results, tag = deployed()
        if (results, tag) == (self.model.results, self.model.tag):
            return
        model = LiveModel(results, tag)
        state = LiveState(model)
        state.refresh()
        self.pair = (model, state)
        self.shifts_checked = 0.0                   # re-read the shifts written for the new run
        self.reloaded_at = time.time()

    def current_shifts(self) -> dict | None:
        if time.time() - self.shifts_checked > 300:
            try:
                self.shifts = load_shifts()
            except Exception as exc:
                self.error = f"shifts: {exc}"
            self.shifts_checked = time.time()
        return self.shifts

    def status(self) -> dict:
        st, sh = self.state, self.current_shifts()
        age = None
        if sh:
            today = _date.fromisoformat(_service_date(int(time.time())))
            age = (today - _date.fromisoformat(sh["fitted_on"][-1])).days
        return {"method": METHOD, "state": "warm" if st.ready else "warming",
                "state_age_s": int(time.time() - st.last_refresh) if st.ready else None,
                "service_date": st.service_date, "model_run": self.model.run_id[:8],
                "model_bundle": self.model.results.name,
                "model_reloaded_at": None if self.reloaded_at is None else datetime.fromtimestamp(self.reloaded_at).isoformat(timespec="seconds"),
                "model_trained_on": self.model.days["train"][0] + ".." + self.model.days["train"][-1],
                "shifts": None if not sh else {"file": sh["file"], "fitted_on": sh["fitted_on"],
                                               "age_days": age, "stale": age is not None and age > SHIFT_MAX_AGE_DAYS},
                "error": self.error}

    def quantiles(self, row: dict, now: float | None = None) -> dict | None:
        """Calibrated residual quantiles (seconds, relative to the operator's predicted
        arrival) for one live arrival row, or None when the model must not answer."""
        now = time.time() if now is None else now
        sh = self.current_shifts()
        if sh is None:
            return None
        x, meta = self.state.features(row, now)
        if x is None:
            return None
        q10, q50, q90 = (float(v[0]) for v in self.model.predict(x[None, :]))
        group = group_of(meta["stratum"], meta["hband"])
        lo, hi, s = apply_shift(q10, q50, q90, group, sh)
        return {"q10": int(round(lo)), "q50": int(round(q50)), "q90": int(round(hi)),
                "raw": {"q10": int(round(q10)), "q50": int(round(q50)), "q90": int(round(q90))},
                "n": int(s.get("n_cal", 0)), "stratum": f"model:{group}", "group": group,
                "shift_source": s.get("source"), "shifts_fitted_on": sh["fitted_on"],
                "method": METHOD}


_service: LiveService | None = None
_service_lock = threading.Lock()
_service_error: str | None = None


def service(start: bool = True) -> LiveService | None:
    """The process-wide service, created on first use; None when the deployment is
    missing or broken (the reason is kept in last_error())."""
    global _service, _service_error
    if os.environ.get("SMAC_LIVE_MODEL", "1") == "0":
        return None
    with _service_lock:
        if _service is None and _service_error is None:
            try:
                _service = LiveService(start=start)
            except Exception as exc:
                _service_error = f"{type(exc).__name__}: {exc}"
        return _service


def last_error() -> str | None:
    return _service_error


def files_changed() -> None:
    """Called by bundle_refresh.py after it swapped a new bundle into place: the next call
    re-reads the newest shifts file instead of waiting out the 5-minute cache, and the
    loop's next pass sees live/model.json's new stamp (a new run is loaded there)."""
    svc = _service
    if svc is not None:
        svc.shifts_checked = 0.0

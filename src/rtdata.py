"""
rtdata.py - the reliability layer's data access.

Three things live here, matching the three time scales of the design:

  1. Empirical residual quantiles, precomputed from the author's continuously
     collected GTFS-RT archive (running since 18 Aug 2026). Build them with:

         python rtdata.py --build          # minutes; rerun daily or weekly

     The residual is observed_arrival - prediction_at_observation: how far
     each displayed prediction differed from the geofence-observed arrival
     (arrivals.db, built by reconstruct.py). When the arrivals table is absent
     the build falls back to the v0 proxy - final prediction standing in for
     the realised arrival (--proxy forces it). Quantiles are stratified by
     (route, day type, time band, horizon band) with a fallback chain.

  2. Live current predictions, fetched from the Translink TripUpdates feed and
     cached in memory for CACHE_TTL seconds - well inside the 45 s tool budget.

  3. prediction_stability (formal): exp(-mean |revision| / 120 s) over the
     last 15 minutes - 1.0 when predictions are not moving, falling as the mean
     revision magnitude grows. Chosen empirically over span-share and
     revision-count candidates by Spearman correlation with realised prediction
     error (stability_study.py --define).

The collector database is NOT part of this repository. Point SMAC_RT_DB at it
(defaults to the author's local path). It is opened read-only; the collector
keeps writing to it in WAL mode, which tolerates concurrent readers.
"""

from __future__ import annotations

import os
import sqlite3
import threading
import time
from pathlib import Path

import httpx

RT_FEED_URL = "https://gtfsrt.api.translink.com.au/api/realtime/SEQ/TripUpdates"
RT_LICENCE = "Translink SEQ GTFS-Realtime (TripUpdates) via data.qld.gov.au, CC BY 4.0"
ARCHIVE_NOTE = "Author-collected SEQ GTFS-RT revision archive, 18 Aug 2026 onward (source feed CC BY 4.0)"

COLLECTOR_DB = Path(os.environ.get(
    "SMAC_RT_DB",
    Path.home() / "Desktop/REIT7820/data/collector/seq_rt.db",
))
# Stats live NEXT TO the archive, not in the repo: they are derived from it,
# machine-local, and in Docker both arrive through the same read-only mount.
STATS_DB = Path(os.environ.get("SMAC_STATS_DB", COLLECTOR_DB.parent / "rt_stats.db"))
ARRIVALS_DB = COLLECTOR_DB.parent / "arrivals.db"   # written by reconstruct.py

BRISBANE_OFFSET = "+10 hours"          # AEST year-round, matches smac.BRISBANE_TZ
CACHE_TTL = 45.0                       # live feed cache, seconds
STABILITY_WINDOW_S = 15 * 60
STABILITY_SCALE_S = 120                # e-folding scale of the formal stability score
MIN_STRATUM_N = 50                     # below this, fall back to a coarser stratum

# Horizon bands: prediction error grows with how far out the prediction is.
HORIZON_BANDS = [(300, "0-5m"), (900, "5-15m"), (1800, "15-30m"), (3600, "30-60m")]


def _horizon_band(seconds: float) -> str:
    for limit, name in HORIZON_BANDS:
        if seconds <= limit:
            return name
    return HORIZON_BANDS[-1][1]


# SQL fragments shared by build and query. Band/day-type are derived from the
# *predicted arrival* instant, local time - that is when the passenger cares.
SQL_ROUTE_KEY = "substr(route_id, 1, instr(route_id || '-', '-') - 1)"
SQL_DOW = f"CASE WHEN CAST(strftime('%w', pred_arrival, 'unixepoch', '{BRISBANE_OFFSET}') AS INT) IN (0, 6) THEN 'we' ELSE 'wd' END"
SQL_BAND = f"""CASE
    WHEN CAST(strftime('%H', pred_arrival, 'unixepoch', '{BRISBANE_OFFSET}') AS INT) < 6  THEN 'night'
    WHEN CAST(strftime('%H', pred_arrival, 'unixepoch', '{BRISBANE_OFFSET}') AS INT) < 9  THEN 'am_peak'
    WHEN CAST(strftime('%H', pred_arrival, 'unixepoch', '{BRISBANE_OFFSET}') AS INT) < 15 THEN 'day'
    WHEN CAST(strftime('%H', pred_arrival, 'unixepoch', '{BRISBANE_OFFSET}') AS INT) < 19 THEN 'pm_peak'
    ELSE 'evening' END"""


def band_for(ts: float) -> tuple[str, str]:
    """(day type, time band) for a unix timestamp, Brisbane local time."""
    t = time.gmtime(ts + 10 * 3600)
    dow = "we" if t.tm_wday >= 5 else "wd"
    h = t.tm_hour
    band = ("night" if h < 6 else "am_peak" if h < 9 else
            "day" if h < 15 else "pm_peak" if h < 19 else "evening")
    return dow, band


# ---------------------------------------------------------------- offline build

def build_residual_stats(since_days: int | None = None, verbose: bool = True,
                         source: str = "observed") -> dict:
    """Aggregate prediction residuals into stratified quantiles.

    source="observed" (v1, default): residual = geofence-observed arrival minus
    the prediction, joining the revision archive to arrivals.db. Origins
    (seq 1) are excluded - fence entry is not a meaningful arrival there.
    source="proxy" (v0): the last prediction stands in for the arrival; used
    automatically when arrivals.db does not exist.

    Writes rt_stats.db with one row per stratum at four fallback levels:
      3: (route, day type, band, horizon band)   most specific
      2: (route, day type, band)
      1: (route)
      0: ()                                       network-wide
    """
    if source == "observed" and not ARRIVALS_DB.exists():
        source = "proxy"
    t0 = time.time()
    STATS_DB.parent.mkdir(parents=True, exist_ok=True)
    # Temp tables need a writable main database, so work in a scratch file and
    # attach the collector archive strictly read-only alongside it.
    scratch = STATS_DB.with_name("build_scratch.db")
    scratch.unlink(missing_ok=True)
    src = sqlite3.connect(scratch, timeout=60)
    src.execute("ATTACH DATABASE ? AS arc", (str(COLLECTOR_DB),))
    # NB: no query_only pragma - it is connection-wide in SQLite and would
    # block the scratch tables too. This function only SELECTs from arc.
    src.execute("PRAGMA temp_store=FILE")

    cutoff = 0
    if since_days:
        cutoff = int(time.time()) - since_days * 86400

    if verbose:
        print(f"pass 1/2: building residual table (source={source}) ...", flush=True)
    rk_q = SQL_ROUTE_KEY.replace("route_id", "s.route_id")
    dow_q = SQL_DOW.replace("pred_arrival", "s.pred_arrival")
    band_q = SQL_BAND.replace("pred_arrival", "s.pred_arrival")
    hband_q = """CASE WHEN s.pred_arrival - s.obs_ts <= 300  THEN '0-5m'
                      WHEN s.pred_arrival - s.obs_ts <= 900  THEN '5-15m'
                      WHEN s.pred_arrival - s.obs_ts <= 1800 THEN '15-30m'
                      ELSE '30-60m' END"""
    if source == "observed":
        # v1: every archived prediction against the GPS-observed arrival.
        # Drive from the (small) observed table, probing the archive by its
        # (trip_id, stop_seq) index - the join order matters at this scale.
        src.execute("ATTACH DATABASE ? AS obs", (str(ARRIVALS_DB),))
        src.executescript(f"""
            CREATE TABLE resid AS
              SELECT {rk_q} AS rk, {dow_q} AS dow, {band_q} AS band,
                     {hband_q} AS hband,
                     CAST(o.t_arr - s.pred_arrival AS INT) AS r
              FROM obs.observed o
              CROSS JOIN arc.stu_rev AS s INDEXED BY ix_stu_trip
                ON s.trip_id = o.trip_id AND s.stop_seq = o.seq
               AND s.start_date = replace(o.service_date, '-', '')
              WHERE o.seq > 1
                AND s.obs_ts >= {cutoff}
                AND s.pred_arrival - s.obs_ts BETWEEN 30 AND 3600
                AND o.t_arr - s.pred_arrival BETWEEN -7200 AND 7200;
            CREATE INDEX tr ON resid(rk, dow, band, hband, r);
        """)
    else:
        # v0 proxy: the last prediction per stop visit stands in for the
        # arrival. Hard caps discard the feed's known garbage first.
        src.executescript(f"""
            CREATE TABLE finals AS
              SELECT trip_id, start_date, stop_seq, MAX(obs_ts) AS t_last
              FROM arc.stu_rev WHERE obs_ts >= {cutoff}
              GROUP BY trip_id, start_date, stop_seq;
            CREATE INDEX tf ON finals(trip_id, stop_seq, start_date);
            CREATE TABLE resid AS
              SELECT {rk_q} AS rk, {dow_q} AS dow, {band_q} AS band,
                     {hband_q} AS hband,
                     fp.pred_arrival - s.pred_arrival AS r
              FROM arc.stu_rev s
              JOIN finals f  ON f.trip_id = s.trip_id AND f.stop_seq = s.stop_seq
                            AND f.start_date = s.start_date
              JOIN arc.stu_rev fp ON fp.trip_id = s.trip_id AND fp.stop_seq = s.stop_seq
                             AND fp.start_date = s.start_date AND fp.obs_ts = f.t_last
              WHERE s.obs_ts >= {cutoff}
                AND s.obs_ts < f.t_last
                AND s.pred_arrival - s.obs_ts BETWEEN 30 AND 3600
                AND fp.pred_arrival - s.pred_arrival BETWEEN -7200 AND 7200;
            CREATE INDEX tr ON resid(rk, dow, band, hband, r);
        """)
    n_resid = src.execute("SELECT COUNT(*) FROM resid").fetchone()[0]
    if verbose:
        print(f"  {n_resid:,} residual observations  ({time.time()-t0:.0f}s)", flush=True)

    out = sqlite3.connect(STATS_DB)
    out.executescript("""
        DROP TABLE IF EXISTS stats;
        CREATE TABLE stats(level INT, rk TEXT, dow TEXT, band TEXT, hband TEXT,
                           n INT, q10 INT, q50 INT, q90 INT,
                           PRIMARY KEY(level, rk, dow, band, hband));
        DROP TABLE IF EXISTS meta;
        CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT);
    """)

    def quantiles_for(where: str, params: tuple) -> tuple | None:
        n = src.execute(f"SELECT COUNT(*) FROM resid WHERE {where}", params).fetchone()[0]
        if n == 0:
            return None
        q = []
        for frac in (0.10, 0.50, 0.90):
            row = src.execute(
                f"SELECT r FROM resid WHERE {where} ORDER BY r LIMIT 1 OFFSET ?",
                params + (int(frac * (n - 1)),),
            ).fetchone()
            q.append(row[0])
        return (n, *q)

    if verbose:
        print("pass 2/2: quantiles per stratum ...", flush=True)
    levels = [
        (3, "rk, dow, band, hband", "rk=? AND dow=? AND band=? AND hband=?"),
        (2, "rk, dow, band",        "rk=? AND dow=? AND band=?"),
        (1, "rk",                   "rk=?"),
    ]
    written = 0
    for level, keys, where in levels:
        for row in src.execute(f"SELECT DISTINCT {keys} FROM resid"):
            stat = quantiles_for(where, tuple(row))
            if stat is None:
                continue
            full = list(row) + [""] * (4 - len(row))
            out.execute("INSERT OR REPLACE INTO stats VALUES(?,?,?,?,?,?,?,?,?)",
                        (level, *full, *stat))
            written += 1
    stat = quantiles_for("1=1", ())
    out.execute("INSERT OR REPLACE INTO stats VALUES(0,'','','','',?,?,?,?)", stat)
    out.execute("INSERT OR REPLACE INTO meta VALUES('built_at', ?)", (str(int(time.time())),))
    out.execute("INSERT OR REPLACE INTO meta VALUES('source', ?)", (source,))
    out.execute("INSERT OR REPLACE INTO meta VALUES('n_residuals', ?)", (str(n_resid),))
    out.commit()
    out.close()
    src.close()
    scratch.unlink(missing_ok=True)
    if verbose:
        print(f"done: {written + 1:,} strata -> {STATS_DB}  ({time.time()-t0:.0f}s)", flush=True)
    return {"strata": written + 1, "residuals": n_resid, "seconds": round(time.time() - t0)}


# ---------------------------------------------------------------- query side

def residual_quantiles(route_short: str, when_ts: float, horizon_s: float) -> dict | None:
    """Quantiles of the prediction residual for this route/time/horizon.

    Walks the fallback chain until a stratum has at least MIN_STRATUM_N
    observations. Returns q10/q50/q90 in seconds plus which stratum answered,
    or None when the stats file has not been built.
    """
    if not STATS_DB.exists():
        return None
    dow, band = band_for(when_ts)
    hband = _horizon_band(horizon_s)
    rk = route_short.strip().upper()
    cx = sqlite3.connect(f"file:{STATS_DB}?mode=ro", uri=True)
    try:
        chain = [
            (3, "level=3 AND rk=? AND dow=? AND band=? AND hband=?", (rk, dow, band, hband)),
            (2, "level=2 AND rk=? AND dow=? AND band=?", (rk, dow, band)),
            (1, "level=1 AND rk=?", (rk,)),
            (0, "level=0", ()),
        ]
        for level, where, params in chain:
            row = cx.execute(f"SELECT n, q10, q50, q90 FROM stats WHERE {where}", params).fetchone()
            if row and (row[0] >= MIN_STRATUM_N or level == 0):
                return {"n": row[0], "q10": row[1], "q50": row[2], "q90": row[3],
                        "stratum": {3: f"{rk}/{dow}/{band}/{hband}", 2: f"{rk}/{dow}/{band}",
                                    1: rk, 0: "network"}[level]}
        return None
    finally:
        cx.close()


# ---------------------------------------------------------------- live feed

_feed_lock = threading.Lock()
_feed_cache: tuple[float, list[dict]] = (0.0, [])


def _fetch_trip_updates() -> list[dict]:
    """Flatten the live TripUpdates feed into per-stop arrival records."""
    from google.transit import gtfs_realtime_pb2 as pb  # imported lazily
    raw = httpx.get(RT_FEED_URL, timeout=20.0,
                    headers={"User-Agent": "REIT7820-SMAC-agent/0.1"}).content
    msg = pb.FeedMessage()
    msg.ParseFromString(raw)
    rows = []
    for e in msg.entity:
        if not e.HasField("trip_update"):
            continue
        t = e.trip_update
        rk = t.trip.route_id.split("-", 1)[0].upper()
        for s in t.stop_time_update:
            if s.HasField("arrival") and s.arrival.HasField("time"):
                rows.append({
                    "trip_id": t.trip.trip_id,
                    "route_key": rk,
                    "stop_id": s.stop_id,
                    "pred_arrival": s.arrival.time,
                    "delay_s": s.arrival.delay if s.arrival.HasField("delay") else None,
                })
    return rows


def live_arrivals(stop_id: str, route_short: str, limit: int = 3) -> list[dict]:
    """Upcoming predicted arrivals for a route at a stop, from the live feed."""
    global _feed_cache
    with _feed_lock:
        age = time.time() - _feed_cache[0]
        if age > CACHE_TTL:
            _feed_cache = (time.time(), _fetch_trip_updates())
        rows = _feed_cache[1]
    now = time.time()
    rk = route_short.strip().upper()
    hits = [r for r in rows
            if r["stop_id"] == str(stop_id).strip()
            and r["route_key"] == rk
            and r["pred_arrival"] >= now - 60]
    return sorted(hits, key=lambda r: r["pred_arrival"])[:limit]


# ---------------------------------------------------------------- stability v0

def stability(route_short: str, stop_id: str | None = None) -> dict | None:
    """Formal prediction stability over the last 15 minutes.

        stability = exp(-mean |revision| / STABILITY_SCALE_S)

    where the mean is over every prediction revision recorded for the route
    (preferring the specific stop when it has enough active visits) in the
    window. 1.0 means predictions are not moving; ~0.5 means the average
    revision is about two minutes. Selected over span-share (the v0) and
    revision-count candidates because it ranks realised prediction error best
    in the archive study (stability_study.py --define). None when the archive
    is unreachable or nothing ran in the window.
    """
    if not COLLECTOR_DB.exists():
        return None
    cutoff = int(time.time()) - STABILITY_WINDOW_S
    try:
        cx = sqlite3.connect(f"file:{COLLECTOR_DB}?mode=ro", uri=True, timeout=10)
    except sqlite3.Error:
        return None                      # archive unreachable: degrade, never fail
    try:
        def rows_for(extra: str, params: tuple):
            # INDEXED BY matters: without it SQLite picks the (trip_id, stop_seq)
            # index and scans the whole multi-GB archive (see git history).
            return cx.execute(f"""
                SELECT trip_id, stop_seq, pred_arrival
                FROM stu_rev INDEXED BY ix_stu_ts
                WHERE obs_ts >= ? AND ({SQL_ROUTE_KEY}) = ? {extra}
                ORDER BY trip_id, stop_seq, obs_ts""", params).fetchall()

        rk = route_short.strip().upper()
        scope = "stop"
        try:
            rows = rows_for("AND stop_id = ?", (cutoff, rk, str(stop_id))) if stop_id else []
            if len({(t_, s_) for t_, s_, _ in rows}) < 3:
                scope, rows = "route", rows_for("", (cutoff, rk))
        except sqlite3.Error:
            return None                  # e.g. WAL shm not writable on a ro mount
        if not rows:
            return None
        visits: dict = {}
        for trip, seq, pred in rows:
            visits.setdefault((trip, seq), []).append(pred)
        total_mag = n_revs = 0
        for preds in visits.values():
            for a, b in zip(preds, preds[1:]):
                if a != b:
                    n_revs += 1
                    total_mag += abs(b - a)
        import math
        mean_mag = total_mag / n_revs if n_revs else 0.0
        return {
            "value": round(math.exp(-mean_mag / STABILITY_SCALE_S), 2),
            "definition": f"exp(-mean|revision|/{STABILITY_SCALE_S}s), last 15 min",
            "scope": scope,
            "window_s": STABILITY_WINDOW_S,
            "visits_tracked": len(visits),
            "revisions": n_revs,
            "mean_abs_revision_s": int(mean_mag),
        }
    finally:
        cx.close()


# ----------------------------------------------------- observed delay sampling

_delay_lock = threading.Lock()
_delay_cache: dict = {}
_network_pool = None
DELAY_CAP = 5000       # samples kept per stratum; plenty for Monte Carlo


def delay_samples(route_short: str, dow: str, band: str):
    """Empirical schedule-deviation samples (observed arrival - scheduled) for
    a route in a time band, from the geofence-reconstructed events.

    Returns (numpy array of delays in seconds, stratum tag). Falls back from
    (route, day type, band) to (route) to a network-wide pool, so a journey leg
    on a thinly observed route still simulates against real network behaviour
    rather than an invented distribution. Origin stops (seq 1) are excluded -
    departure behaviour there is a different process.
    """
    import numpy as np
    global _network_pool
    rk = route_short.strip().upper()
    key = (rk, dow, band)
    with _delay_lock:
        if key in _delay_cache:
            return _delay_cache[key]
    if not ARRIVALS_DB.exists():
        return None, "none"
    try:
        cx = sqlite3.connect(f"file:{ARRIVALS_DB}?mode=ro", uri=True, timeout=10)
        rows = cx.execute("""
            SELECT t_arr, t_arr - sched_arr FROM observed
            WHERE route_key = ? AND seq > 1
              AND t_arr - sched_arr BETWEEN -1800 AND 3600""", (rk,)).fetchall()
        banded = [d for ta, d in rows if band_for(ta) == (dow, band)]
        if len(banded) >= 30:
            out, tag = banded, f"{rk}/{dow}/{band}"
        elif len(rows) >= 30:
            out, tag = [d for _, d in rows], rk
        else:
            with _delay_lock:
                if _network_pool is None:
                    _network_pool = np.asarray([d for d, in cx.execute("""
                        SELECT t_arr - sched_arr FROM observed
                        WHERE seq > 1 AND t_arr - sched_arr BETWEEN -1800 AND 3600
                        ORDER BY RANDOM() LIMIT 20000""")], dtype=np.float64)
            out, tag = _network_pool, "network"
        cx.close()
    except sqlite3.Error:
        return None, "none"
    arr = np.asarray(out, dtype=np.float64)
    if len(arr) > DELAY_CAP:
        arr = np.random.default_rng(0).choice(arr, DELAY_CAP, replace=False)
    with _delay_lock:
        _delay_cache[key] = (arr, tag)
    return arr, tag


# ------------------------------------------------------------- headway regularity

BUNCH_FACTOR = 0.5     # Pi et al.: a gap under half the scheduled headway = bunched
GAP_MIN_S, GAP_MAX_S = 60, 7200   # gaps outside this range are data artefacts


def headway_stats(route_short: str, stop_id: str,
                  dow: str | None = None, band: str | None = None) -> dict | None:
    """Observed vs scheduled headways for a route at a stop, from the
    geofence-reconstructed arrival events (reconstruct.py).

    Gaps are computed within one service day and one time band, then pooled
    across the archive. Scheduled gaps come from the same trips' timetable
    times, so both series describe services that actually ran. Returns None
    when the arrivals table is missing or the stop/route pair is unobserved.
    """
    if not ARRIVALS_DB.exists():
        return None
    if dow is None or band is None:
        dow, band = band_for(time.time())
    try:
        cx = sqlite3.connect(f"file:{ARRIVALS_DB}?mode=ro", uri=True, timeout=10)
        rows = cx.execute("""
            SELECT service_date, t_arr, sched_arr FROM observed
            WHERE route_key = ? AND stop_id = ?""",
            (route_short.strip().upper(), str(stop_id).strip())).fetchall()
        cx.close()
    except sqlite3.Error:
        return None
    by_day: dict[str, list] = {}
    for date, t_arr, sched in rows:
        d, b = band_for(t_arr)
        if d == dow and b == band:
            by_day.setdefault(date, []).append((t_arr, sched))
    obs_gaps, sched_gaps = [], []
    for day_rows in by_day.values():
        day_rows.sort(key=lambda r: r[1])            # timetable order
        for (t1, s1), (t2, s2) in zip(day_rows, day_rows[1:]):
            if GAP_MIN_S <= s2 - s1 <= GAP_MAX_S:
                sched_gaps.append(s2 - s1)
            g = sorted((t1, t2))
            if GAP_MIN_S <= g[1] - g[0] <= GAP_MAX_S:
                obs_gaps.append(g[1] - g[0])
    if len(obs_gaps) < 3 or not sched_gaps:
        return None
    obs_gaps.sort(); sched_gaps.sort()
    med_obs = obs_gaps[len(obs_gaps) // 2]
    med_sched = sched_gaps[len(sched_gaps) // 2]
    mean = sum(obs_gaps) / len(obs_gaps)
    var = sum((g - mean) ** 2 for g in obs_gaps) / len(obs_gaps)
    threshold = BUNCH_FACTOR * med_sched
    return {
        "day_type": dow,
        "band": band,
        "days_covered": len(by_day),
        "n_gaps": len(obs_gaps),
        "scheduled_headway_s": int(med_sched),
        "observed_headway_s": int(med_obs),
        "headway_cov": round(var ** 0.5 / mean, 2) if mean else None,
        "bunched_share": round(sum(1 for g in obs_gaps if g < threshold) / len(obs_gaps), 3),
        "bunching_threshold_s": int(threshold),
    }


# ---------------------------------------------------------------- service alerts

ALERTS_URL = "https://gtfsrt.api.translink.com.au/api/realtime/SEQ/alerts"
ALERTS_LICENCE = "Translink SEQ GTFS-Realtime (ServiceAlerts) via data.qld.gov.au, CC BY 4.0"

# GTFS-Realtime enumerations, spelled out so a consuming model never has to
# guess what cause=4 means. Both maps follow the official spec.
ALERT_CAUSE = {1: "UNKNOWN_CAUSE", 2: "OTHER_CAUSE", 3: "TECHNICAL_PROBLEM",
               4: "STRIKE", 5: "DEMONSTRATION", 6: "ACCIDENT", 7: "HOLIDAY",
               8: "WEATHER", 9: "MAINTENANCE", 10: "CONSTRUCTION",
               11: "POLICE_ACTIVITY", 12: "MEDICAL_EMERGENCY"}
ALERT_EFFECT = {1: "NO_SERVICE", 2: "REDUCED_SERVICE", 3: "SIGNIFICANT_DELAYS",
                4: "DETOUR", 5: "ADDITIONAL_SERVICE", 6: "MODIFIED_SERVICE",
                7: "OTHER_EFFECT", 8: "UNKNOWN_EFFECT", 9: "STOP_MOVED",
                10: "NO_EFFECT", 11: "ACCESSIBILITY_ISSUE"}

_alerts_lock = threading.Lock()
_alerts_cache: tuple[float, list[dict]] = (0.0, [])


def _fetch_alerts() -> list[dict]:
    """Flatten the live ServiceAlerts feed into plain records."""
    from google.transit import gtfs_realtime_pb2 as pb  # imported lazily
    raw = httpx.get(ALERTS_URL, timeout=20.0,
                    headers={"User-Agent": "REIT7820-SMAC-agent/0.1"}).content
    msg = pb.FeedMessage()
    msg.ParseFromString(raw)
    now = time.time()
    out = []
    for e in msg.entity:
        if not e.HasField("alert"):
            continue
        a = e.alert
        periods, active_now = [], not a.active_period  # no window = always active
        for w in a.active_period:
            start = w.start if w.HasField("start") else None
            end = w.end if w.HasField("end") else None
            periods.append({
                "start": None if start is None else _period_iso(start),
                "end": None if end is None else _period_iso(end),
            })
            if (start is None or start <= now) and (end is None or now <= end):
                active_now = True
        routes, stops = set(), set()
        for ie in a.informed_entity:
            if ie.route_id:
                routes.add(ie.route_id.split("-", 1)[0].upper())
            if ie.stop_id:
                stops.add(ie.stop_id)
        header = a.header_text.translation[0].text if a.header_text.translation else ""
        desc = a.description_text.translation[0].text if a.description_text.translation else ""
        out.append({
            "id": e.id,
            "cause": ALERT_CAUSE.get(a.cause, f"CAUSE_{a.cause}"),
            "effect": ALERT_EFFECT.get(a.effect, f"EFFECT_{a.effect}"),
            "header": header,
            "description": (desc[:400] + "...") if len(desc) > 400 else desc,
            "routes": sorted(routes),
            "stops": sorted(stops),
            "active_period": periods,
            "active_now": active_now,
        })
    return out


def _period_iso(ts: int) -> str:
    from datetime import datetime, timedelta, timezone
    return datetime.fromtimestamp(ts, timezone(timedelta(hours=10))).isoformat(timespec="seconds")


def live_alerts(route_short: str = "", stop_id: str = "") -> list[dict]:
    """Current service alerts, optionally filtered to those that explicitly
    name a route or a stop. No filter returns the whole feed."""
    global _alerts_cache
    with _alerts_lock:
        if time.time() - _alerts_cache[0] > CACHE_TTL:
            _alerts_cache = (time.time(), _fetch_alerts())
        alerts = _alerts_cache[1]
    rk = route_short.strip().upper()
    sid = str(stop_id).strip()
    if not rk and not sid:
        return list(alerts)
    return [a for a in alerts
            if (rk and rk in a["routes"]) or (sid and sid in a["stops"])]


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Build the residual quantile stats.")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--days", type=int, default=None, help="only use the last N days")
    ap.add_argument("--proxy", action="store_true",
                    help="force the v0 final-prediction proxy instead of observed arrivals")
    args = ap.parse_args()
    if args.build:
        print(build_residual_stats(since_days=args.days,
                                   source="proxy" if args.proxy else "observed"))
    else:
        ap.print_help()

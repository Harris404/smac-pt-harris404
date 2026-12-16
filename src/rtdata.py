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
(defaults to a data/ folder beside the repository). It is opened read-only; the collector
keeps writing to it in WAL mode, which tolerates concurrent readers. A machine
without it (the server) records the feeds itself into src/.cache/tier2/seq_rt.db
(recorder.py, same schema, last six hours) and COLLECTOR_DB points there.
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

# The revision archive the collector writes (SMAC_RT_DB, default ../data beside the repository). The
# folder it sits in is where the derived files live too (rt_stats.db, arrivals.db, the
# timetable index, ../aim2), whether or not the archive itself is present.
ARCHIVE_DB = Path(os.environ.get(
    "SMAC_RT_DB",
    Path(__file__).resolve().parents[2] / "data/collector/seq_rt.db",
))
ARCHIVE_DIR = ARCHIVE_DB.parent
# src/.cache: the one folder a fresh clone, the Docker image and the server can all write.
# SMAC_CACHE_DIR moves it (tests use a scratch folder so the real one stays untouched).
CACHE_DIR = Path(os.environ.get("SMAC_CACHE_DIR") or Path(__file__).resolve().parent / ".cache")
# Stats live NEXT TO the archive, not in the repo: they are derived from it,
# machine-local, and in Docker both arrive through the same read-only mount.
# A machine without the archive (the server) can hold a copy under src/.cache/tier1/,
# put there by fetch_tier1.py; that copy answers only when the one beside the
# archive is absent, so the laptop and Docker keep reading beside the archive.
TIER1_DIR = CACHE_DIR / "tier1"
# Where the agent's own feed recorder (recorder.py) writes when there is no archive:
# the collector's schema, the last SMAC_RECORDER_KEEP_S seconds of the feeds.
RECORDER_DB = CACHE_DIR / "tier2" / "seq_rt.db"
RECORDER_ENABLED = os.environ.get("SMAC_RECORDER", "1") != "0"


def _collector_db_path() -> Path:
    """The revision database every live-state reader opens: the archive when it is there;
    otherwise the recorder's file, when the recorder is enabled (it creates the file at
    start) or has left one behind. With the recorder disabled and no archive, the path
    stays the absent archive and the readers return their 'no archive' answers."""
    if ARCHIVE_DB.exists() or not (RECORDER_ENABLED or RECORDER_DB.exists()):
        return ARCHIVE_DB
    return RECORDER_DB


COLLECTOR_DB = _collector_db_path()


def _stats_db_path() -> Path:
    override = os.environ.get("SMAC_STATS_DB")
    if override:
        return Path(override)
    beside = ARCHIVE_DIR / "rt_stats.db"
    if not beside.exists() and (TIER1_DIR / "rt_stats.db").exists():
        return TIER1_DIR / "rt_stats.db"
    return beside


STATS_DB = _stats_db_path()
ARRIVALS_DB = ARCHIVE_DIR / "arrivals.db"   # written by reconstruct.py


def _aim2_dir() -> Path:
    """data/aim2: SMAC_AIM2_DIR, else the folder beside the archive, else the copy a
    tier-2 bundle leaves under src/.cache/tier1/aim2 (fetch_tier1.py). crowding.py and
    aim2/dataset.py (hence aim2/live.py) resolve their files from here."""
    override = os.environ.get("SMAC_AIM2_DIR")
    if override:
        return Path(override)
    beside = ARCHIVE_DIR.parent / "aim2"
    if not beside.is_dir() and (TIER1_DIR / "aim2").is_dir():
        return TIER1_DIR / "aim2"
    return beside


AIM2_DIR = _aim2_dir()
# Tier 3 of the data bundle: arrivals.db thinned to at most a few thousand delays per
# stratum, packed as int16 seconds (aim2/export_tier3.py), plus the precomputed
# observed-headway statistics (aim2/export_headways.py). Read by delay_samples(),
# origin_departure_stats(), headway_stats() and route_headway() only when the archive
# is absent.
DELAY_EXPORT_DB = TIER1_DIR / "delay_samples.db"


def _gtfs_index_path() -> Path:
    """Where the timetable index lives. Next to the archive when it is already there or
    the folder can take it (the author's machine); otherwise in src/.cache, which a fresh
    clone and the Docker image can both write to, so the agent can build the index itself
    on first start. SMAC_GTFS_DB overrides."""
    override = os.environ.get("SMAC_GTFS_DB")
    if override:
        return Path(override)
    beside = ARCHIVE_DIR / "gtfs_index.db"
    if beside.exists() or (ARCHIVE_DIR.is_dir() and os.access(ARCHIVE_DIR, os.W_OK)):
        return beside
    return CACHE_DIR / "gtfs_index.db"


GTFS_DB = _gtfs_index_path()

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


# ------------------------------------------------------- served residual model
#
# aim2/live.py: the frozen LightGBM v8 quantile boosters on features rebuilt live
# from the same archive, with density x horizon CQR shifts refitted daily. The
# lookup quantiles above stay as the fallback for every case the model declines
# (origin stops, horizons beyond an hour, stops outside the modelled bus network,
# a state still warming up, no shift file). Imported lazily: the aim2 package
# imports this module, and lightgbm is only needed when the model is used.

def model_warmup() -> None:
    """Start the served model in the background at process start (SMAC_LIVE_MODEL=0 disables)."""
    try:
        from aim2 import live
        live.service(start=True)
    except Exception:
        pass                                # the tools fall back to the lookup quantiles


def model_status() -> dict:
    try:
        from aim2 import live
        svc = live.service()
        if svc is None:
            return {"state": "unavailable", "reason": live.last_error() or "disabled (SMAC_LIVE_MODEL=0)"}
        return svc.status()
    except Exception as exc:
        return {"state": "unavailable", "reason": f"{type(exc).__name__}: {exc}"}


def model_quantiles(row: dict, now: float | None = None) -> dict | None:
    """Calibrated residual quantiles (seconds, relative to the operator's predicted
    arrival) from the served model for one live_arrivals() row, or None when the
    model declines - the caller then uses residual_quantiles()."""
    try:
        from aim2 import live
        svc = live.service()
        return None if svc is None else svc.quantiles(row, now)
    except Exception:
        return None


# ---------------------------------------------------------------- live feed

_feed_lock = threading.Lock()
_feed_cache: tuple[float, list[dict], dict] = (0.0, [], {})


def _feed():
    """(rows, cancelled trips) from the cached live feed."""
    global _feed_cache
    with _feed_lock:
        if time.time() - _feed_cache[0] > CACHE_TTL:
            rows, cancelled = _fetch_trip_updates()
            _feed_cache = (time.time(), rows, cancelled)
        return _feed_cache[1], _feed_cache[2]


def live_cancelled(route_short: str) -> set[str]:
    """trip_ids the live feed currently marks CANCELED for a route."""
    _, cancelled = _feed()
    rk = route_short.strip().upper()
    return {tid for tid, r in cancelled.items() if r == rk}


def _fetch_trip_updates() -> list[dict]:
    """Flatten the live TripUpdates feed into per-stop arrival records."""
    from google.transit import gtfs_realtime_pb2 as pb  # imported lazily
    raw = httpx.get(RT_FEED_URL, timeout=20.0,
                    headers={"User-Agent": "smac-pt-reliability/0.10"}).content
    msg = pb.FeedMessage()
    msg.ParseFromString(raw)
    rows, cancelled = [], {}
    for e in msg.entity:
        if not e.HasField("trip_update"):
            continue
        t = e.trip_update
        rk = t.trip.route_id.split("-", 1)[0].upper()
        if t.trip.schedule_relationship == 3:          # CANCELED
            cancelled[t.trip.trip_id] = rk
            continue
        for s in t.stop_time_update:
            # Origin stops usually carry a departure only (968 of 1,287 first
            # StopTimeUpdates in a 2 Sep 2026 probe) - an arrival-only parser
            # is blind to every bus that has not left its first stop yet.
            if s.HasField("arrival") and s.arrival.HasField("time"):
                ev, kind = s.arrival, "arrival"
            elif s.HasField("departure") and s.departure.HasField("time"):
                ev, kind = s.departure, "departure"
            else:
                continue
            rows.append({
                "trip_id": t.trip.trip_id,
                "route_key": rk,
                "stop_id": s.stop_id,
                "stop_seq": s.stop_sequence,
                "pred_arrival": ev.time,
                "delay_s": ev.delay if ev.HasField("delay") else None,
                "skipped": s.schedule_relationship == 1,   # SKIPPED
                "time_kind": kind,
                # the operator publishes a vehicle id once a bus is assigned; a
                # prediction without one is the timetable restated (2026-09-08)
                "vehicle_id": t.vehicle.id if t.HasField("vehicle") else "",
            })
    return rows, cancelled


# ------------------------------------------------------------- ghost risk

def ghost_risk(route_short: str, when_ts: float, horizon_s: float, tracked: bool) -> dict | None:
    """What became of archived predictions in this stratum (ghost_study.py --build),
    falling back from route x day type x band x horizon band x tracked to
    route x horizon x tracked, route x tracked, then network x tracked.
      share             this exact stop never geofence-confirmed (the old definition,
                        kept for compatibility; an upper bound that counts GPS gaps)
      no_show_share     trip cancelled or its updates vanished before the predicted time
      unconfirmed_share trip kept publishing, never a position, never an arrival
      confirmed_share   a position or a later geofence arrival proves the bus ran
    The three outcome shares are None when the table predates them (older rt_stats.db).
    None when the tables are missing."""
    if not STATS_DB.exists():
        return None
    rk = route_short.strip().upper(); dow, band = band_for(when_ts); hb = _horizon_band(horizon_s); tr = 1 if tracked else 0
    try:
        cx = sqlite3.connect(f"file:{STATS_DB}?mode=ro", uri=True, timeout=10)
        if not cx.execute("SELECT name FROM sqlite_master WHERE name='ghost'").fetchone():
            cx.close(); return None
        outcomes = {r[1] for r in cx.execute("PRAGMA table_info(ghost)")} >= {"confirmed", "cancelled", "vanished", "unconfirmed"}
        route_row = cx.execute("SELECT n, share, verifiable FROM ghost_routes WHERE rk = ?", (rk,)).fetchone()
        if route_row and not route_row[2]:
            cx.close()
            return {"share": None, "no_show_share": None, "unconfirmed_share": None, "confirmed_share": None,
                    "n": int(route_row[0]), "tracked": tracked, "stratum": None,
                    "note": f"route {rk} is not verifiable: {route_row[1]:.0%} of its predictions never map onto "
                            "an observed arrival in the archive (reconstruction blind spot), so no ghost rate is quoted"}
        cols = "n, ghosts" + (", confirmed, cancelled, vanished, unconfirmed" if outcomes else "")
        for level, key in ((3, (rk, dow, band, hb)), (2, (rk, "", "", hb)), (1, (rk, "", "", "")), (0, ("", "", "", ""))):
            row = cx.execute(f"SELECT {cols} FROM ghost WHERE level=? AND rk=? AND dow=? AND band=? AND hband=? AND tracked=?",
                             (level, *key, tr)).fetchone()
            if row and row[0] >= MIN_STRATUM_N:
                cx.close()
                name = {3: f"route:{dow}:{band}:{hb}", 2: f"route:{hb}", 1: "route", 0: "network"}[level] + (":tracked" if tr else ":untracked")
                n = row[0]
                out = {"share": round(row[1] / n, 4), "no_show_share": None, "unconfirmed_share": None, "confirmed_share": None}
                if outcomes:
                    confirmed, cancelled, vanished, unconfirmed = row[2:6]
                    out.update({"no_show_share": round((cancelled + vanished) / n, 4),
                                "unconfirmed_share": round(unconfirmed / n, 4),
                                "confirmed_share": round(confirmed / n, 4)})
                out.update({"n": int(n), "tracked": tracked, "stratum": name})
                return out
        cx.close()
    except sqlite3.Error:
        return None
    return None


def live_arrivals(stop_id, route_short: str, limit: int = 3) -> list[dict]:
    """Upcoming predicted arrivals for a route at a stop (or a cluster of
    platforms passed as a list), from the live feed. One row per trip."""
    rows, _ = _feed()
    now = time.time()
    rk = route_short.strip().upper()
    ids = {str(s).strip() for s in ([stop_id] if isinstance(stop_id, str) else stop_id)}
    best: dict[str, dict] = {}
    last_seq: dict[str, int] = {}
    for r in rows:
        if r["route_key"] != rk:
            continue
        if r["stop_seq"] > last_seq.get(r["trip_id"], -1):
            last_seq[r["trip_id"]] = r["stop_seq"]
        if r["stop_id"] in ids and r["pred_arrival"] >= now - 60:
            prev = best.get(r["trip_id"])
            if prev is None or r["pred_arrival"] < prev["pred_arrival"]:
                best[r["trip_id"]] = r
    out = []
    for r in sorted(best.values(), key=lambda r: r["pred_arrival"])[:limit]:
        # the feed trims stops already passed, so the highest seq left is the
        # trip's last stop: an arrival there terminates, nobody boards it
        out.append({**r, "terminating": r["stop_seq"] == last_seq.get(r["trip_id"])})
    return out


def live_trips(route_short: str) -> set[str]:
    """Every trip_id the live feed currently carries for a route (predicted or
    cancelled) - used to measure how much of the live day the GTFS index knows."""
    rows, cancelled = _feed()
    rk = route_short.strip().upper()
    out = {r["trip_id"] for r in rows if r["route_key"] == rk}
    out.update(t for t, r in cancelled.items() if r == rk)
    return out


# ------------------------------------------------ per-trip live-state signals

def trip_trail(trip_id: str, stop_seq: int, window_s: int = STABILITY_WINDOW_S) -> dict:
    """How this specific prediction has moved recently: revisions recorded
    for (trip, stop) in the archive within the window. The archive stores a
    row only when the prediction changes, so every row here is a revision."""
    empty = {"tracked": False, "revisions": 0, "last_change_s": None,
             "last_change_at": None, "net_change_s": None}
    if not COLLECTOR_DB.exists():
        return empty
    try:
        cx = sqlite3.connect(f"file:{COLLECTOR_DB}?mode=ro", uri=True, timeout=10)
        args = (trip_id, int(stop_seq), int(time.time()) - window_s)
        rows = [(ts, pr, "A") for ts, pr in cx.execute("""
            SELECT obs_ts, pred_arrival FROM stu_rev INDEXED BY ix_stu_trip
            WHERE trip_id = ? AND stop_seq = ? AND obs_ts >= ?
            ORDER BY obs_ts""", args)]
        try:    # departure-only revisions (origin stops before the trip starts), since 2 Sep 2026
            rows += [(ts, pr, "D") for ts, pr in cx.execute("""
                SELECT obs_ts, pred_departure FROM stu_dep INDEXED BY ix_dep_trip
                WHERE trip_id = ? AND stop_seq = ? AND obs_ts >= ?
                ORDER BY obs_ts""", args)]
        except sqlite3.OperationalError:
            pass
        rows.sort()
        # No revision in the window is only "stable" if the archive has ever
        # tracked this (trip, stop) at all.
        tracked = bool(rows) or cx.execute(
            "SELECT 1 FROM stu_rev INDEXED BY ix_stu_trip WHERE trip_id = ? AND stop_seq = ? LIMIT 1",
            (trip_id, int(stop_seq))).fetchone() is not None
        cx.close()
    except sqlite3.Error:
        return empty
    empty["tracked"] = tracked
    if rows:    # a departure-time row followed by an arrival-time row changes quantity, not a revision
        rows = [r for r in rows if r[2] == rows[-1][2]]
    changes = [(b_ts, b_ - a_) for (_, a_, _k), (b_ts, b_, _k2) in zip(rows, rows[1:]) if b_ != a_]
    if not changes:
        return empty
    return {"tracked": True,
            "revisions": len(changes),
            "last_change_s": int(changes[-1][1]),
            "last_change_at": int(changes[-1][0]),
            "net_change_s": int(rows[-1][1] - rows[0][1])}


def vehicle_continuity(trip_id: str, window_s: int = STABILITY_WINDOW_S,
                       gap_s: int = 150) -> dict:
    """Has this trip's vehicle been dropping out of the feed? VehiclePositions
    are stored every poll (no dedupe), so a gap longer than two polls means the
    vehicle vanished from the feed and later reappeared - the ghost bus."""
    empty = {"positions": 0, "dropouts": 0, "last_seen_s_ago": None}
    if not COLLECTOR_DB.exists():
        return empty
    try:
        cx = sqlite3.connect(f"file:{COLLECTOR_DB}?mode=ro", uri=True, timeout=10)
        ts = [r for r, in cx.execute("""
            SELECT obs_ts FROM vpos INDEXED BY ix_vpos_ts
            WHERE obs_ts >= ? AND trip_id = ? ORDER BY obs_ts""",
            (int(time.time()) - window_s, trip_id))]
        cx.close()
    except sqlite3.Error:
        return empty
    if not ts:
        return empty
    dropouts = sum(1 for a, b in zip(ts, ts[1:]) if b - a > gap_s)
    return {"positions": len(ts), "dropouts": dropouts,
            "last_seen_s_ago": int(time.time() - ts[-1])}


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
_route_rows: dict = {}      # route -> (t_arr array, delay array): one archive scan per route, not per band
ROUTE_ROWS_MAX = 60
_network_pool = None
DELAY_CAP = 5000       # samples kept per stratum; plenty for Monte Carlo


def _bands_vector(t_arr):
    """band_for() over an array: (day-type array, band array), Brisbane local time."""
    import numpy as np
    lt = np.asarray(t_arr, dtype=np.float64) + 10 * 3600
    h = ((lt % 86400) // 3600).astype(np.int64)
    wday = ((lt // 86400).astype(np.int64) + 3) % 7            # 1970-01-01 was a Thursday
    dow = np.where(wday >= 5, "we", "wd")
    band = np.select([h < 6, h < 9, h < 15, h < 19], ["night", "am_peak", "day", "pm_peak"], "evening")
    return dow, band


def _delay_source():
    """(path, stratum suffix) of what the two delay readers below draw from: the archive
    when it is present (suffix ''), else the tier-3 export fetched into src/.cache/tier1/
    (suffix ':export', so every stratum tag says where its rows came from), else None.
    The archive always wins, so the laptop and Docker are unchanged."""
    if ARRIVALS_DB.exists():
        return ARRIVALS_DB, ""
    if DELAY_EXPORT_DB.exists():
        return DELAY_EXPORT_DB, ":export"
    return None


def unpack_delays(blob: bytes):
    """A packed stratum of the export (little-endian int16 seconds) as float64 seconds."""
    import numpy as np
    return np.frombuffer(blob, dtype="<i2").astype(np.float64)


def _route_delay_rows(rk: str, cx):
    """(t_arr, delay) arrays for a route's non-origin observations, cached per route.

    The archive's index covers (route_key, stop_id) only, so the query visits every row of
    the route (6-14 s for a frequent route on 17.7M rows); the same scan used to run once per
    (route, day type, band). Now it runs once per route and the banding is vectorised.
    """
    import numpy as np
    with _delay_lock:
        hit = _route_rows.get(rk)
    if hit is not None:
        return hit
    rows = cx.execute("""
        SELECT t_arr, t_arr - sched_arr FROM observed
        WHERE route_key = ? AND seq > 1
          AND t_arr - sched_arr BETWEEN -1800 AND 3600""", (rk,)).fetchall()
    arr = np.asarray(rows, dtype=np.float64).reshape(-1, 2)
    hit = (arr[:, 0], arr[:, 1])
    with _delay_lock:
        while len(_route_rows) >= ROUTE_ROWS_MAX:
            _route_rows.pop(next(iter(_route_rows)))
        _route_rows[rk] = hit
    return hit


def _archive_delay_samples(rk: str, dow: str, band: str, cx):
    """delay_samples() against arrivals.db: (samples, tag) with the same three-tier fallback."""
    import numpy as np
    global _network_pool
    t_arr, delays = _route_delay_rows(rk, cx)
    if len(delays):
        dows, bands = _bands_vector(t_arr)
        banded = delays[(dows == dow) & (bands == band)]
    else:
        banded = delays
    if len(banded) >= 30:
        return banded, f"{rk}/{dow}/{band}"
    if len(delays) >= 30:
        return delays, rk
    with _delay_lock:
        if _network_pool is None:
            _network_pool = np.asarray([d for d, in cx.execute("""
                SELECT t_arr - sched_arr FROM observed
                WHERE seq > 1 AND t_arr - sched_arr BETWEEN -1800 AND 3600
                ORDER BY RANDOM() LIMIT 20000""")], dtype=np.float64)
    return _network_pool, "network"


def _export_delay_samples(rk: str, dow: str, band: str, cx):
    """delay_samples() against the tier-3 export: the strata are pre-banded and packed, the
    fallback order (route x day type x band -> route -> network pool) is the same."""
    import numpy as np
    global _network_pool
    rows = cx.execute("SELECT dow, band, delays FROM delay_samples WHERE route_key = ?", (rk,)).fetchall()
    banded = [unpack_delays(b) for d, bd, b in rows if d == dow and bd == band]
    banded = banded[0] if banded else np.zeros(0)
    if len(banded) >= 30:
        return banded, f"{rk}/{dow}/{band}"
    whole = np.concatenate([unpack_delays(b) for _, _, b in rows]) if rows else np.zeros(0)
    if len(whole) >= 30:
        return whole, rk
    with _delay_lock:
        if _network_pool is None:
            row = cx.execute("SELECT delays FROM network_pool LIMIT 1").fetchone()
            _network_pool = unpack_delays(row[0]) if row else np.zeros(0)
    return _network_pool, "network"


def delay_samples(route_short: str, dow: str, band: str):
    """Empirical schedule-deviation samples (observed arrival - scheduled) for
    a route in a time band, from the geofence-reconstructed events.

    Returns (numpy array of delays in seconds, stratum tag). Falls back from
    (route, day type, band) to (route) to a network-wide pool, so a journey leg
    on a thinly observed route still simulates against real network behaviour
    rather than an invented distribution. Origin stops (seq 1) are excluded -
    departure behaviour there is a different process.

    Without the archive the samples come from the tier-3 export (delay_samples.db,
    at most a few thousand per stratum) and the tag ends in ":export".
    """
    import numpy as np
    rk = route_short.strip().upper()
    key = (rk, dow, band)
    with _delay_lock:
        if key in _delay_cache:
            return _delay_cache[key]
    source = _delay_source()
    if source is None:
        return None, "none"
    db, suffix = source
    try:
        cx = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=10)
        try:
            out, tag = (_archive_delay_samples if not suffix else _export_delay_samples)(rk, dow, band, cx)
        finally:
            cx.close()
    except sqlite3.Error:
        return None, "none"
    tag += suffix
    arr = np.asarray(out, dtype=np.float64)
    if len(arr) > DELAY_CAP:
        arr = np.random.default_rng(0).choice(arr, DELAY_CAP, replace=False)
    with _delay_lock:
        _delay_cache[key] = (arr, tag)
    return arr, tag


_origin_cache: dict = {}


def forget_delay_samples() -> None:
    """Drop the per-process delay and origin sample caches, so the next call reads the
    file in place again (bundle_refresh.py calls this after swapping a new tier-3 export in)."""
    _delay_cache.clear()
    _origin_cache.clear()


ORIGIN_ON_TIME = (-60, 300)   # Translink's on-time window: <=1 min early, <=5 min late


def _origin_tiers_archive(rk: str, sid: str, dow: str, band: str, cx) -> list:
    rows = cx.execute("""
        SELECT stop_id, t_dep, t_dep - sched_dep FROM observed
        WHERE route_key = ? AND seq = 1 AND t_dep IS NOT NULL
          AND t_dep - sched_dep BETWEEN -1800 AND 3600""", (rk,)).fetchall()
    return [
        ([d for st, td, d in rows if st == sid and band_for(td) == (dow, band)],
         f"origin:{rk}@{sid}/{dow}/{band}"),
        ([d for st, td, d in rows if band_for(td) == (dow, band)], f"origin:{rk}/{dow}/{band}"),
        ([d for _, _, d in rows], f"origin:{rk}"),
    ]


def _origin_tiers_export(rk: str, sid: str, dow: str, band: str, cx) -> list:
    import numpy as np
    rows = cx.execute("SELECT stop_id, dow, band, delays FROM origin_samples WHERE route_key = ?",
                      (rk,)).fetchall()

    def pool(pred):
        parts = [unpack_delays(b) for st, d, bd, b in rows if pred(st, d, bd)]
        return np.concatenate(parts) if parts else np.zeros(0)

    return [
        (pool(lambda st, d, bd: st == sid and (d, bd) == (dow, band)), f"origin:{rk}@{sid}/{dow}/{band}"),
        (pool(lambda st, d, bd: (d, bd) == (dow, band)), f"origin:{rk}/{dow}/{band}"),
        (pool(lambda st, d, bd: True), f"origin:{rk}"),
    ]


def origin_departure_stats(route_short: str, stop_id: str = "",
                           dow: str | None = None, band: str | None = None):
    """What actually happens at a route's first stop: observed departure
    minus scheduled departure from the geofence events (seq 1). The feed's
    prediction at an origin is the timetable restated (47% equal the schedule
    to the second), so this - not the mid-route residual distribution - is
    the honest error model there. Falls back stop -> route/band -> route.
    Returns (samples ndarray, stats dict) or (None, None). Without the archive
    the samples come from the tier-3 export and the stratum ends in ":export"."""
    import numpy as np
    rk, sid = route_short.strip().upper(), str(stop_id).strip()
    if dow is None or band is None:
        dow, band = band_for(time.time())
    key = (rk, sid, dow, band)
    with _delay_lock:
        if key in _origin_cache:
            return _origin_cache[key]
    source = _delay_source()
    if source is None:
        return None, None
    db, suffix = source
    try:
        cx = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=10)
        try:
            tiers = (_origin_tiers_archive if not suffix else _origin_tiers_export)(rk, sid, dow, band, cx)
        finally:
            cx.close()
    except sqlite3.Error:
        return None, None
    out = (None, None)
    lo, hi = ORIGIN_ON_TIME
    for vals, tag in tiers:
        if len(vals) >= 30:
            arr = np.asarray(vals, dtype=np.float64)
            out = (arr, {"stratum": tag + suffix, "n": int(len(arr)),
                         "on_time_share": round(float(((arr >= lo) & (arr <= hi)).mean()), 3),
                         "early_share": round(float((arr < lo).mean()), 3),
                         "late_share": round(float((arr > hi).mean()), 3),
                         "q10": int(np.percentile(arr, 10)), "q50": int(np.percentile(arr, 50)),
                         "q90": int(np.percentile(arr, 90))})
            break
    with _delay_lock:
        _origin_cache[key] = out
    return out


# ------------------------------------------------------------- headway regularity

BUNCH_FACTOR = 0.5     # Pi et al.: a gap under half the scheduled headway = bunched
GAP_MIN_S, GAP_MAX_S = 60, 7200   # gaps outside this range are data artefacts


HEADWAY_COLS = ("days", "n_gaps", "n_sched", "sched_med", "obs_med", "obs_mean", "obs_p10", "obs_p90",
                "cov", "bunched", "threshold")


def _export_headway_row(table: str, where: str, args: tuple) -> dict | None:
    """One row of the export's headway_stats / headway_route table (aim2/export_headways.py)
    as a dict keyed by HEADWAY_COLS; None when the export, the table or the row is absent."""
    if not DELAY_EXPORT_DB.exists():
        return None
    try:
        cx = sqlite3.connect(f"file:{DELAY_EXPORT_DB}?mode=ro", uri=True, timeout=10)
        try:
            row = cx.execute(f"SELECT {', '.join(HEADWAY_COLS)} FROM {table} WHERE {where}", args).fetchone()
        finally:
            cx.close()
    except sqlite3.Error:                # an older export without the headway tables
        return None
    return dict(zip(HEADWAY_COLS, row)) if row else None


def _headway_dict(r: dict, dow: str, band: str, stratum: str) -> dict:
    """headway_stats()'s return shape from an export row, plus the export-only extras."""
    return {
        "day_type": dow,
        "band": band,
        "days_covered": int(r["days"]),
        "n_gaps": int(r["n_gaps"]),
        "scheduled_headway_s": int(r["sched_med"]),
        "observed_headway_s": int(r["obs_med"]),
        "headway_cov": r["cov"],
        "bunched_share": r["bunched"],
        "bunching_threshold_s": int(r["threshold"]),
        "stratum": stratum,
        "observed_p10_s": int(r["obs_p10"]),
        "observed_p90_s": int(r["obs_p90"]),
    }


def export_headway_window() -> int | None:
    """Days of archive behind the export's headway tables (meta headway_days), or None."""
    if not DELAY_EXPORT_DB.exists():
        return None
    try:
        cx = sqlite3.connect(f"file:{DELAY_EXPORT_DB}?mode=ro", uri=True, timeout=10)
        try:
            row = cx.execute("SELECT value FROM meta WHERE key = 'headway_days'").fetchone()
        finally:
            cx.close()
    except sqlite3.Error:
        return None
    return int(row[0]) if row else None


def route_headway(route_short: str, dow: str, band: str) -> dict | None:
    """The route's headway pooled over every stop the export covers in this stratum
    (headway_route table): what a missed transfer costs at a stop the per-stop table has no
    row for. Export only: with the archive present this returns None and the callers keep
    their archive behaviour (900 s when the stop is unobserved)."""
    if ARRIVALS_DB.exists():
        return None
    rk = route_short.strip().upper()
    r = _export_headway_row("headway_route", "route_key = ? AND dow = ? AND band = ?", (rk, dow, band))
    if r is None:
        return None
    return _headway_dict(r, dow, band, f"{rk}/{dow}/{band}:export")


def headway_stats(route_short: str, stop_id: str,
                  dow: str | None = None, band: str | None = None) -> dict | None:
    """Observed vs scheduled headways for a route at a stop, from the
    geofence-reconstructed arrival events (reconstruct.py).

    Gaps are computed within one service day and one time band, then pooled
    across the archive. Scheduled gaps come from the same trips' timetable
    times, so both series describe services that actually ran. Returns None
    when the arrivals table is missing or the stop/route pair is unobserved.

    Without the archive the same statistics come precomputed from the tier-3
    export (headway_stats table of delay_samples.db, the last few weeks of the
    archive, aim2/export_headways.py) and the stratum tag ends in ":export";
    the export rows also carry observed_p10_s / observed_p90_s.
    """
    if dow is None or band is None:
        dow, band = band_for(time.time())
    rk, sid = route_short.strip().upper(), str(stop_id).strip()
    if not ARRIVALS_DB.exists():
        r = _export_headway_row("headway_stats",
                                "route_key = ? AND stop_id = ? AND dow = ? AND band = ?", (rk, sid, dow, band))
        return None if r is None else _headway_dict(r, dow, band, f"{rk}@{sid}/{dow}/{band}:export")
    try:
        cx = sqlite3.connect(f"file:{ARRIVALS_DB}?mode=ro", uri=True, timeout=10)
        rows = cx.execute("""
            SELECT service_date, t_arr, sched_arr FROM observed
            WHERE route_key = ? AND stop_id = ?""", (rk, sid)).fetchall()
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
        "stratum": f"{rk}@{sid}/{dow}/{band}",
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
                    headers={"User-Agent": "smac-pt-reliability/0.10"}).content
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

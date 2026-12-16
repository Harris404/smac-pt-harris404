"""
recorder.py - a built-in GTFS-RT feed recorder for a machine without the archive.

The laptop's collector (data/collector/collect.py, outside this repository) stores every
prediction revision, vehicle position and alert in seq_rt.db, and that database is what
prediction_stability, the per-trip trail/continuity signals and the served LightGBM model
read. The server has no such process and no archive. This module gives the agent its own,
much smaller recorder: a daemon thread that polls Translink's TripUpdates, VehiclePositions
and Alerts feeds once a minute and writes them into

    src/.cache/tier2/seq_rt.db          (rtdata.RECORDER_DB; SMAC_CACHE_DIR moves src/.cache)

with exactly the collector's tables and indexes, so every reader of rtdata.COLLECTOR_DB works
unchanged. rtdata points COLLECTOR_DB at this file when the real archive is absent (see
rtdata._collector_db_path). What differs from the collector: rows older than
SMAC_RECORDER_KEEP_S (default 21600 s, six hours) are deleted once a minute, so the file stays
at tens of megabytes rather than growing by about 700 MB a day. Six hours covers the model's
four-hour warm window (aim2/live.WARM_H) with margin; a shorter window than that keeps the
model warming for ever, so do not go below 4 h.

Like the collector, a stop time update is written only when its predicted time or delay
changed since the last stored row for that (trip, stop sequence): every row is a revision.
Arrival-only predictions go to stu_rev, departure-only ones (origin stops before departure)
to stu_dep; vehicle positions are stored every poll (no dedupe); alerts only when their
content changes; tu_vehicle records the first time a trip carried a vehicle id. poll_log
gets one row per feed per cycle, ok or not. The database is in WAL mode and every write is
a short transaction, so the tool threads reading it (mode=ro) never wait.

Start it with start(): it returns immediately after creating the database file (so readers
can open it) and runs the loop in the background; the first cycle happens within a second.
A failed fetch is one printed line and a poll_log row with ok=0; the loop continues.

Switches: SMAC_RECORDER=0 disables the recorder entirely; it also never starts when the real
archive is present (the laptop, Docker with the archive mounted), so nothing changes there.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from pathlib import Path

import httpx

import rtdata

INTERVAL_S = 60                 # poll period, as the collector's
HORIZON_S = 60 * 60             # only predictions within the next hour, as the collector's
KEEP_S = max(0, int(os.environ.get("SMAC_RECORDER_KEEP_S", str(6 * 3600)) or 0))
USER_AGENT = "smac-pt-reliability/0.10 recorder"
FETCH_TIMEOUT_S = 45.0
BASE = "https://gtfsrt.api.translink.com.au/api/realtime/SEQ"
FEEDS = {                        # poll_log `feed` value -> URL (TripUpdates and Alerts as rtdata fetches them)
    "TripUpdates": rtdata.RT_FEED_URL,
    "VehiclePositions": f"{BASE}/VehiclePositions",
    "Alerts": rtdata.ALERTS_URL,
}

# The collector's schema, verbatim (data/collector/collect.py SCHEMA), so every reader of
# COLLECTOR_DB - including the INDEXED BY hints - works on this file unchanged.
SCHEMA = """
CREATE TABLE IF NOT EXISTS stu_rev(
  obs_ts INT, trip_id TEXT, route_id TEXT, start_date TEXT,
  stop_id TEXT, stop_seq INT, pred_arrival INT, delay INT, sched_rel INT);
CREATE INDEX IF NOT EXISTS ix_stu_trip ON stu_rev(trip_id, stop_seq);
CREATE INDEX IF NOT EXISTS ix_stu_ts   ON stu_rev(obs_ts);
CREATE TABLE IF NOT EXISTS stu_dep(
  obs_ts INT, trip_id TEXT, route_id TEXT, start_date TEXT,
  stop_id TEXT, stop_seq INT, pred_departure INT, delay INT, sched_rel INT);
CREATE INDEX IF NOT EXISTS ix_dep_trip ON stu_dep(trip_id, stop_seq);
CREATE INDEX IF NOT EXISTS ix_dep_ts   ON stu_dep(obs_ts);
CREATE TABLE IF NOT EXISTS vpos(
  obs_ts INT, trip_id TEXT, vehicle_id TEXT, route_id TEXT,
  lat REAL, lon REAL, bearing REAL, stop_id TEXT, cur_status INT);
CREATE INDEX IF NOT EXISTS ix_vpos_ts ON vpos(obs_ts);
CREATE TABLE IF NOT EXISTS alerts(
  obs_ts INT, alert_id TEXT, cause INT, effect INT,
  header TEXT, description TEXT, informed TEXT, active_start INT, active_end INT);
CREATE TABLE IF NOT EXISTS tu_vehicle(
  obs_ts INT, trip_id TEXT, start_date TEXT, route_id TEXT, vehicle_id TEXT, sched_rel INT,
  PRIMARY KEY(trip_id, start_date, vehicle_id));
CREATE TABLE IF NOT EXISTS poll_log(
  obs_ts INT, feed TEXT, ok INT, n_entity INT, n_written INT, nbytes INT, err TEXT);
"""
PRUNE_TABLES = ("stu_rev", "stu_dep", "vpos", "alerts", "tu_vehicle", "poll_log")

_lock = threading.Lock()
_thread: threading.Thread | None = None
_status: dict = {"enabled": False, "db": None, "started_at": None, "cycles": 0,
                 "last_cycle_at": None, "last_error": None}


def _say(msg: str) -> None:
    print(f"recorder: {msg}", flush=True)


def enabled() -> bool:
    """Runs only where the real archive is absent and SMAC_RECORDER is not 0 - i.e. exactly
    when rtdata has pointed COLLECTOR_DB at the recorder's own database."""
    return rtdata.RECORDER_ENABLED and rtdata.COLLECTOR_DB == rtdata.RECORDER_DB


def status() -> dict:
    return dict(_status)


def open_db(path: Path = rtdata.RECORDER_DB) -> sqlite3.Connection:
    """Create or open the recorder database with the collector's schema. WAL so readers
    never block a write or vice versa; incremental auto-vacuum so the hourly deletions give
    pages back instead of leaving a file that only ever grows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fresh = not path.exists()
    cx = sqlite3.connect(path, timeout=10, check_same_thread=False)
    if fresh:
        cx.execute("PRAGMA auto_vacuum=INCREMENTAL")      # must precede the first table
    cx.execute("PRAGMA journal_mode=WAL")
    cx.execute("PRAGMA synchronous=NORMAL")
    cx.execute("PRAGMA busy_timeout=5000")
    cx.executescript(SCHEMA)
    cx.commit()
    return cx


def fetch(feed: str):
    """(FeedMessage, byte count) for one of FEEDS; raises on any HTTP or parse failure."""
    from google.transit import gtfs_realtime_pb2 as pb  # imported lazily, as rtdata does
    r = httpx.get(FEEDS[feed], timeout=FETCH_TIMEOUT_S, headers={"User-Agent": USER_AGENT})
    r.raise_for_status()
    raw = r.content
    m = pb.FeedMessage()
    m.ParseFromString(raw)
    return m, len(raw)


class Recorder:
    """One polling cycle at a time against one connection; the dedupe maps mirror the
    collector's (last prediction per (trip, stop_seq), last alert signature, vehicle
    assignments already written)."""

    def __init__(self, db: Path = rtdata.RECORDER_DB, keep_s: int = KEEP_S):
        self.db, self.keep_s = Path(db), int(keep_s)
        self.cx = open_db(self.db)
        self.last_pred: dict[tuple, tuple] = {}     # (trip_id, stop_seq) -> (pred_arrival, delay)
        self.last_dep: dict[tuple, tuple] = {}      # (trip_id, stop_seq) -> (pred_departure, delay)
        self.last_alert: dict[str, tuple] = {}      # alert_id -> signature
        self.seen_vehicle: dict[tuple, int] = {}    # (trip_id, start_date, vehicle_id) -> first seen
        self.last_prune = 0

    # ---- the three feeds, each its own short transaction

    def _log(self, now: int, feed: str, ok: int, n_entity: int, n_written: int, nbytes: int, err: str | None):
        self.cx.execute("INSERT INTO poll_log VALUES(?,?,?,?,?,?,?)",
                        (now, feed, ok, n_entity, n_written, nbytes, err))

    def trip_updates(self, now: int) -> int:
        m, nb = fetch("TripUpdates")
        rows, drows, vrows = [], [], []
        for e in m.entity:
            if not e.HasField("trip_update"):
                continue
            t = e.trip_update; tr = t.trip
            if t.HasField("vehicle") and t.vehicle.id:
                vk = (tr.trip_id, tr.start_date, t.vehicle.id)
                if vk not in self.seen_vehicle:
                    self.seen_vehicle[vk] = now
                    vrows.append((now, tr.trip_id, tr.start_date, tr.route_id, t.vehicle.id, tr.schedule_relationship))
            for s in t.stop_time_update:
                if not (s.HasField("arrival") and s.arrival.HasField("time")):
                    # departure-only STU (an origin stop before departure) -> stu_dep
                    if s.HasField("departure") and s.departure.HasField("time"):
                        dt = s.departure.time
                        if dt - now > HORIZON_S or dt < now - 300:
                            continue
                        dd = s.departure.delay if s.departure.HasField("delay") else None
                        k = (tr.trip_id, s.stop_sequence); v = (dt, dd)
                        if self.last_dep.get(k) == v:
                            continue
                        self.last_dep[k] = v
                        drows.append((now, tr.trip_id, tr.route_id, tr.start_date,
                                      s.stop_id, s.stop_sequence, dt, dd, tr.schedule_relationship))
                    continue
                at = s.arrival.time
                if at - now > HORIZON_S or at < now - 300:
                    continue
                d = s.arrival.delay if s.arrival.HasField("delay") else None
                k = (tr.trip_id, s.stop_sequence); v = (at, d)
                if self.last_pred.get(k) == v:
                    continue
                self.last_pred[k] = v
                rows.append((now, tr.trip_id, tr.route_id, tr.start_date,
                             s.stop_id, s.stop_sequence, at, d, tr.schedule_relationship))
        with self.cx:
            self.cx.executemany("INSERT INTO stu_rev VALUES(?,?,?,?,?,?,?,?,?)", rows)
            self.cx.executemany("INSERT INTO stu_dep VALUES(?,?,?,?,?,?,?,?,?)", drows)
            self.cx.executemany("INSERT OR IGNORE INTO tu_vehicle VALUES(?,?,?,?,?,?)", vrows)
            self._log(now, "TripUpdates", 1, len(m.entity), len(rows), nb, None)
        # forget predictions that are past: they can no longer come back unchanged
        stale = now - 600
        for d in (self.last_pred, self.last_dep):
            for k in [k for k, v in d.items() if v[0] < stale]:
                del d[k]
        if len(self.seen_vehicle) > 200000:
            for k in [k for k, ts in self.seen_vehicle.items() if ts < now - 86400]:
                del self.seen_vehicle[k]
        return len(rows)

    def vehicle_positions(self, now: int) -> int:
        m, nb = fetch("VehiclePositions")
        rows = []
        for e in m.entity:
            if not e.HasField("vehicle"):
                continue
            v = e.vehicle; p = v.position
            rows.append((now, v.trip.trip_id, v.vehicle.id, v.trip.route_id,
                         p.latitude if p else None, p.longitude if p else None,
                         p.bearing if p and p.HasField("bearing") else None,
                         v.stop_id, v.current_status))
        with self.cx:
            self.cx.executemany("INSERT INTO vpos VALUES(?,?,?,?,?,?,?,?,?)", rows)
            self._log(now, "VehiclePositions", 1, len(m.entity), len(rows), nb, None)
        return len(rows)

    def alerts(self, now: int) -> int:
        m, nb = fetch("Alerts")
        rows = []
        for e in m.entity:
            if not e.HasField("alert"):
                continue
            a = e.alert
            hdr = a.header_text.translation[0].text if a.header_text.translation else ""
            dsc = a.description_text.translation[0].text if a.description_text.translation else ""
            inf = json.dumps([{"route": i.route_id, "stop": i.stop_id, "trip": i.trip.trip_id}
                              for i in a.informed_entity], ensure_ascii=False)
            starts = [p.start for p in a.active_period if p.HasField("start")]
            ends = [p.end for p in a.active_period if p.HasField("end")]
            a_start = min(starts) if starts else None
            a_end = max(ends) if ends else None
            sig = (a.cause, a.effect, hdr, inf, a_start, a_end)
            if self.last_alert.get(e.id) == sig:
                continue
            self.last_alert[e.id] = sig
            rows.append((now, e.id, a.cause, a.effect, hdr, dsc, inf, a_start, a_end))
        with self.cx:
            self.cx.executemany("INSERT INTO alerts VALUES(?,?,?,?,?,?,?,?,?)", rows)
            self._log(now, "Alerts", 1, len(m.entity), len(rows), nb, None)
        return len(rows)

    def cycle(self) -> int:
        """Poll the three feeds. A failed feed is one line and a poll_log row with ok=0."""
        now = int(time.time())
        for feed, fn in (("TripUpdates", self.trip_updates), ("VehiclePositions", self.vehicle_positions),
                         ("Alerts", self.alerts)):
            try:
                fn(now)
            except Exception as ex:
                err = f"{type(ex).__name__}: {str(ex)[:160]}"
                _say(f"{feed} fetch failed ({err}); continuing")
                try:
                    with self.cx:
                        self._log(now, feed, 0, 0, 0, 0, err[:200])
                except sqlite3.Error:
                    pass
        return now

    def prune(self, now: int) -> int:
        """Delete rows older than keep_s, one short transaction per table, then hand a few
        freed pages back. Runs once a minute, so each pass removes about a minute of rows."""
        if self.keep_s <= 0 or now - self.last_prune < INTERVAL_S:
            return 0
        self.last_prune = now
        cutoff = now - self.keep_s
        n = 0
        for table in PRUNE_TABLES:
            with self.cx:
                n += self.cx.execute(f"DELETE FROM {table} WHERE obs_ts < ?", (cutoff,)).rowcount
        try:
            self.cx.execute("PRAGMA incremental_vacuum(256)")
            self.cx.execute("PRAGMA wal_checkpoint(PASSIVE)")   # keep the -wal file small; never waits on readers
        except sqlite3.Error:
            pass
        return n

    def close(self) -> None:
        self.cx.close()


def _loop(rec: Recorder) -> None:
    while True:
        t0 = time.time()
        try:
            now = rec.cycle()
            rec.prune(now)
            _status["cycles"] += 1
            _status["last_cycle_at"] = now
            _status["last_error"] = None
        except Exception as ex:                      # the database itself: keep trying each minute
            _status["last_error"] = f"{type(ex).__name__}: {ex}"
            _say(f"cycle failed ({_status['last_error']}); retrying next minute")
        time.sleep(max(1.0, INTERVAL_S - (time.time() - t0)))


def start() -> threading.Thread | None:
    """Start the recorder thread if this machine should run one; idempotent. The database
    file exists when this returns, so rtdata.stability() and aim2/live.py can open it at
    once; its rows arrive from the first cycle a moment later. Returns None (and prints
    why) when the recorder is not for this machine or cannot create its database."""
    global _thread
    with _lock:
        if _thread is not None and _thread.is_alive():
            return _thread
        if not enabled():
            return None
        try:
            rec = Recorder()
        except Exception as ex:
            _say(f"cannot create {rtdata.RECORDER_DB} ({type(ex).__name__}: {ex}); "
                 "prediction_stability and the served model stay unavailable")
            _status["last_error"] = f"{type(ex).__name__}: {ex}"
            return None
        _status.update({"enabled": True, "db": str(rec.db), "started_at": int(time.time())})
        _thread = threading.Thread(target=_loop, args=(rec,), name="feed-recorder", daemon=True)
        _thread.start()
        _say(f"no archive at {rtdata.ARCHIVE_DB}: recording the live feeds into {rec.db} "
             f"every {INTERVAL_S} s, keeping {rec.keep_s // 3600} h")
        return _thread


if __name__ == "__main__":          # a standalone run for a quick check: python recorder.py [cycles]
    import sys
    rec = Recorder()
    for _ in range(int(sys.argv[1]) if len(sys.argv) > 1 else 1):
        t = rec.cycle(); rec.prune(t)
        rows = {tb: rec.cx.execute(f"SELECT COUNT(*) FROM {tb}").fetchone()[0] for tb in PRUNE_TABLES}
        print(rows, flush=True)

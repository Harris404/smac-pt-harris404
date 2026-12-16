"""
aim2/export_headways.py - precomputed observed-headway statistics for the server bundle.

    cd src && .venv/bin/python aim2/export_headways.py                 # adds the tables to ../bundles/delay_samples.db
    cd src && .venv/bin/python aim2/export_headways.py --days 28 --out ../bundles/delay_samples.db

aim2/export_tier3.py calls write_tables() at the end of its own run, so a fresh
delay_samples.db carries these tables already; this command line refreshes them in an
existing file without redoing the six-minute delay export.

rtdata.headway_stats() answers get_headway_regularity and prices a missed transfer in
assess_journey_feasibility's Monte Carlo. It reads every row of a (route, stop) pair from
arrivals.db, keeps the rows of one day type and time band (band_for on t_arr), orders each
service day by scheduled arrival and takes consecutive pairs: the scheduled gap and the
observed gap |t2 - t1| each count when they fall within 60..7200 s. It reports the lower
median of both series, the coefficient of variation of the observed gaps, and the share of
observed gaps under half the scheduled median (Pi et al.'s bunching definition). This
module runs exactly that computation over the last --days service days (28 by default) for
every (route, stop, day type, band) stratum with at least three observed gaps and one
scheduled gap - the reader's own minimum - and writes the results as two tables into
delay_samples.db:

    headway_stats(route_key, stop_id, dow, band, days, n_gaps, n_sched, sched_med, obs_med,
                  obs_mean, obs_p10, obs_p90, cov, bunched, threshold)
    headway_route(route_key, dow, band, stops, days, n_gaps, n_sched, sched_med, obs_med,
                  obs_mean, obs_p10, obs_p90, cov, bunched, threshold)

headway_route pools the gaps of every stop of the route in that stratum; the feasibility
Monte Carlo charges its scheduled median for a missed transfer at a stop the per-stop table
does not cover (the archive path, which has no such fallback, assumes 900 s there).

The tables go into delay_samples.db rather than a file of their own so the bundle's member
list, fetch_tier1.py's checks and the server commands stay as they are; the file grows by a
few megabytes. rtdata.py reads them only when arrivals.db is absent, and every stratum
tag then ends in ":export".
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
import time
from datetime import date, timedelta
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SRC))

import rtdata                                                      # noqa: E402

DEFAULT_OUT = SRC.parent / "bundles" / "delay_samples.db"
DEFAULT_DAYS = 28
BANDS = ("night", "am_peak", "day", "pm_peak", "evening")
DOWS = ("wd", "we")
MIN_GAPS = 3             # rtdata.headway_stats: under three observed gaps -> None

SCHEMA = """
DROP TABLE IF EXISTS headway_stats;
DROP TABLE IF EXISTS headway_route;
CREATE TABLE headway_stats(
    route_key TEXT NOT NULL, stop_id TEXT NOT NULL, dow TEXT NOT NULL, band TEXT NOT NULL,
    days INT NOT NULL,                -- service days with an observation in the stratum
    n_gaps INT NOT NULL,              -- observed gaps within 60..7200 s
    n_sched INT NOT NULL,             -- scheduled gaps within 60..7200 s
    sched_med INT NOT NULL,           -- lower median scheduled gap, s
    obs_med INT NOT NULL,             -- lower median observed gap, s
    obs_mean REAL NOT NULL, obs_p10 INT NOT NULL, obs_p90 INT NOT NULL,
    cov REAL,                         -- std / mean of the observed gaps, 2 dp
    bunched REAL NOT NULL,            -- share of observed gaps under threshold, 3 dp
    threshold INT NOT NULL,           -- 0.5 x sched_med
    PRIMARY KEY(route_key, stop_id, dow, band)) WITHOUT ROWID;
CREATE TABLE headway_route(
    route_key TEXT NOT NULL, dow TEXT NOT NULL, band TEXT NOT NULL,
    stops INT NOT NULL, days INT NOT NULL, n_gaps INT NOT NULL, n_sched INT NOT NULL,
    sched_med INT NOT NULL, obs_med INT NOT NULL, obs_mean REAL NOT NULL,
    obs_p10 INT NOT NULL, obs_p90 INT NOT NULL, cov REAL, bunched REAL NOT NULL, threshold INT NOT NULL,
    PRIMARY KEY(route_key, dow, band)) WITHOUT ROWID;
"""


def _stats(obs, sched):
    """rtdata.headway_stats' arithmetic on two gap arrays (sorted or not); None when too thin."""
    import numpy as np
    if len(obs) < MIN_GAPS or not len(sched):
        return None
    obs = np.sort(np.asarray(obs, dtype=np.float64))
    sched = np.sort(np.asarray(sched, dtype=np.float64))
    med_obs = obs[len(obs) // 2]
    med_sched = sched[len(sched) // 2]
    mean = float(obs.mean())
    var = float(((obs - mean) ** 2).mean())
    threshold = rtdata.BUNCH_FACTOR * med_sched
    return {"n_gaps": int(len(obs)), "n_sched": int(len(sched)),
            "sched_med": int(med_sched), "obs_med": int(med_obs), "obs_mean": round(mean, 1),
            "obs_p10": int(np.percentile(obs, 10)), "obs_p90": int(np.percentile(obs, 90)),
            "cov": round(var ** 0.5 / mean, 2) if mean else None,
            "bunched": round(float((obs < threshold).mean()), 3), "threshold": int(threshold)}


def route_headways(cx, rk: str, since: str):
    """Per-stratum gap lists of one route from `since` (service_date, inclusive).

    Returns ({(stop_id, dow, band): (obs_gaps, sched_gaps, day codes)}, n_rows). The grouping
    and filters are rtdata.headway_stats' exactly: rows of a stratum are grouped by service
    day, ordered by scheduled arrival, and consecutive pairs give one scheduled gap and one
    observed gap each, kept independently when within GAP_MIN_S..GAP_MAX_S.
    """
    import numpy as np
    rows = cx.execute("""
        SELECT stop_id, service_date, t_arr, sched_arr FROM observed
        WHERE route_key = ? AND service_date >= ? AND t_arr IS NOT NULL AND sched_arr IS NOT NULL""",
        (rk, since)).fetchall()
    if not rows:
        return {}, 0
    stops = np.asarray([str(r[0]) for r in rows])
    dates = np.asarray([r[1] for r in rows])
    t_arr = np.asarray([r[2] for r in rows], dtype=np.float64)
    sched = np.asarray([r[3] for r in rows], dtype=np.float64)
    u_stops, stop_code = np.unique(stops, return_inverse=True)
    u_dates, date_code = np.unique(dates, return_inverse=True)
    dow, band = rtdata._bands_vector(t_arr)
    dow_code = (dow == "we").astype(np.int64)
    band_code = np.zeros(len(band), dtype=np.int64)
    for i, b in enumerate(BANDS):
        band_code[band == b] = i
    stratum = (stop_code * 2 + dow_code) * len(BANDS) + band_code      # (stop, dow, band)
    group = stratum * len(u_dates) + date_code                          # ... x service day
    order = np.lexsort((sched, group))
    stratum, group, t_arr, sched, date_code = (stratum[order], group[order], t_arr[order],
                                               sched[order], date_code[order])
    same = group[1:] == group[:-1]
    sg = sched[1:] - sched[:-1]
    og = np.abs(t_arr[1:] - t_arr[:-1])
    lo, hi = rtdata.GAP_MIN_S, rtdata.GAP_MAX_S
    sched_ok = same & (sg >= lo) & (sg <= hi)
    obs_ok = same & (og >= lo) & (og <= hi)
    pair_stratum = stratum[:-1]
    out = {}
    for s in np.unique(pair_stratum[obs_ok]):
        obs = og[obs_ok & (pair_stratum == s)]
        sch = sg[sched_ok & (pair_stratum == s)]
        # service days with any row of the stratum, as len(by_day) in the reader
        day_codes = np.unique(date_code[stratum == s])
        stop_i, rest = divmod(int(s), 2 * len(BANDS))
        d_i, b_i = divmod(rest, len(BANDS))
        out[(str(u_stops[stop_i]), DOWS[d_i], BANDS[b_i])] = (obs, sch, day_codes)
    return out, len(rows)


def write_tables(src_cx, out_cx, days: int = DEFAULT_DAYS, verbose: bool = True,
                 today: date | None = None) -> dict:
    """Compute the two tables from `src_cx` (arrivals.db, read-only) into `out_cx`
    (delay_samples.db, open for writing; existing tables replaced). Returns the counts
    that go into the export's meta table (keys prefixed headway_)."""
    import numpy as np
    t0 = time.time()
    today = today or date.today()
    since = (today - timedelta(days=days)).isoformat()
    routes = [r for r, in src_cx.execute("SELECT DISTINCT route_key FROM observed ORDER BY route_key")]
    out_cx.executescript(SCHEMA)
    counts = {"headway_days": days, "headway_since": since, "headway_rows_in": 0,
              "headway_stop_strata": 0, "headway_route_strata": 0, "headway_routes": 0}
    for i, rk in enumerate(routes):
        strata, n_rows = route_headways(src_cx, rk, since)
        counts["headway_rows_in"] += n_rows
        if not strata:
            continue
        pooled: dict[tuple, list] = {}
        for (sid, dow, band), (obs, sch, day_codes) in strata.items():
            st = _stats(obs, sch)
            p = pooled.setdefault((dow, band), [[], [], [], 0])
            p[0].append(obs); p[1].append(sch); p[2].append(day_codes); p[3] += 1
            if st is None:
                continue
            counts["headway_stop_strata"] += 1
            out_cx.execute("INSERT INTO headway_stats VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                           (rk, sid, dow, band, int(len(day_codes)), st["n_gaps"], st["n_sched"], st["sched_med"],
                            st["obs_med"], st["obs_mean"], st["obs_p10"], st["obs_p90"], st["cov"],
                            st["bunched"], st["threshold"]))
        wrote = False
        for (dow, band), (obs_l, sch_l, days_l, n_stops) in pooled.items():
            st = _stats(np.concatenate(obs_l), np.concatenate(sch_l))
            if st is None:
                continue
            nd = int(len(np.unique(np.concatenate(days_l))))
            counts["headway_route_strata"] += 1
            wrote = True
            out_cx.execute("INSERT INTO headway_route VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                           (rk, dow, band, n_stops, nd, st["n_gaps"], st["n_sched"], st["sched_med"],
                            st["obs_med"], st["obs_mean"], st["obs_p10"], st["obs_p90"], st["cov"],
                            st["bunched"], st["threshold"]))
        counts["headway_routes"] += int(wrote)
        if verbose and (i + 1) % 50 == 0:
            print(f"  headways: {i + 1}/{len(routes)} routes, {counts['headway_stop_strata']:,} stop strata, "
                  f"{time.time() - t0:.0f} s", flush=True)
    out_cx.commit()
    counts["headway_seconds"] = round(time.time() - t0)
    if verbose:
        print(f"  headways: {counts['headway_rows_in']:,} rows since {since} -> "
              f"{counts['headway_stop_strata']:,} stop strata, {counts['headway_route_strata']:,} route strata "
              f"({counts['headway_routes']} routes) in {counts['headway_seconds']} s")
    return counts


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Add or refresh the observed-headway tables in delay_samples.db")
    ap.add_argument("--src", default=str(rtdata.ARRIVALS_DB), help=f"arrivals.db to read (default {rtdata.ARRIVALS_DB})")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help=f"existing delay_samples.db to write into (default {DEFAULT_OUT})")
    ap.add_argument("--days", type=int, default=DEFAULT_DAYS, help=f"service days to cover, back from today (default {DEFAULT_DAYS})")
    args = ap.parse_args(argv)
    src, out = Path(args.src), Path(args.out)
    if not src.is_file():
        raise SystemExit(f"no archive at {src}")
    if not out.is_file():
        raise SystemExit(f"{out} does not exist; run aim2/export_tier3.py first (it writes these tables too)")
    cx = sqlite3.connect(f"file:{src}?mode=ro", uri=True, timeout=30)
    ox = sqlite3.connect(out)
    try:
        counts = write_tables(cx, ox, days=args.days)
        counts["headway_built_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        ox.executemany("INSERT OR REPLACE INTO meta VALUES (?, ?)", ((k, str(v)) for k, v in counts.items()))
        ox.commit()
        ox.execute("VACUUM")
    finally:
        ox.close(); cx.close()
    print(f"wrote headway tables into {out} ({out.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

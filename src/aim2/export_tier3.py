"""
aim2/export_tier3.py - thin the observed-arrivals archive into delay_samples.db for the server.

    cd src && .venv/bin/python aim2/export_tier3.py                 # -> ../bundles/delay_samples.db
    cd src && .venv/bin/python aim2/export_tier3.py --per-stratum 3000 --seed 0 --force

assess_journey_feasibility draws its Monte Carlo delays from two readers in rtdata.py:
delay_samples() (non-origin observations of a route, banded by day type and time band)
and origin_departure_stats() (departures at a trip's first stop, by route, stop, day type
and band). Both read the `observed` table of arrivals.db, 4 GB and growing, which a server
cannot hold. This script writes a small SQLite file holding, for every stratum those two
readers distinguish, at most --per-stratum delays chosen by a seeded random sample and
packed as little-endian int16 seconds (2 bytes a sample):

    delay_samples(route_key, dow, band, n_source, n, delays)             seq > 1 rows, band of t_arr
    origin_samples(route_key, stop_id, dow, band, n_source, n, delays)   seq = 1 rows, band of t_dep
    network_pool(n_source, n, delays)                                    20 000 delays over all routes
    headway_stats(route_key, stop_id, dow, band, ...)                    observed-headway statistics, last 28 days
    headway_route(route_key, dow, band, ...)                             the same pooled over the route's stops
    meta(key, value)                                                     source, cap, seed, counts

The two headway tables are written by aim2/export_headways.py (called at the end of this
run; --headway-days sets the window): what rtdata.headway_stats computes from arrivals.db
for get_headway_regularity and the missed-transfer wait of assess_journey_feasibility,
precomputed per stratum so the server can answer without the archive.

The same filters as the readers are applied first (delay within -1800..3600 s, t_dep
present at origins), so a stratum with fewer rows than the cap is copied whole and a
stratum the readers would reject as too thin (under 30) stays too thin. Strata use the
readers' band_for() rule (Brisbane local time). Delays are rounded to the second, which
the origin reader already does when it reports them. The network pool, which
delay_samples() falls back to for a route with under 30 observations, is drawn from the
kept samples with each stratum weighted back to its source count, so it approximates the
archive-wide distribution rather than the thinned one.

A route-based format (one row per observation, as in arrivals.db) was tried first and
reached 46 MB after 100 of 555 routes; the packed form is about a tenth of that.

The output goes to bundles/ (git-ignored) where aim2/bundle_tier1.py picks it up as the
tier-3 member of the data bundle; fetch_tier1.py lands it at src/.cache/tier1/
delay_samples.db, which rtdata.py reads when arrivals.db is absent.
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SRC))

import rtdata                                                      # noqa: E402
from aim2 import export_headways                                   # noqa: E402

DEFAULT_OUT = SRC.parent / "bundles" / "delay_samples.db"
PER_STRATUM = 3000
NETWORK_POOL_N = 20000                    # rtdata.delay_samples draws the same number from the archive
DELAY_LO, DELAY_HI = -1800, 3600          # the readers' window, rtdata.delay_samples / origin_departure_stats
DTYPE = "<i2"                             # what rtdata.unpack_delays expects

SCHEMA = """
CREATE TABLE delay_samples(
    route_key TEXT NOT NULL, dow TEXT NOT NULL, band TEXT NOT NULL,
    n_source INT NOT NULL,            -- rows in the archive stratum after the readers' filters
    n INT NOT NULL,                   -- rows kept (min(n_source, per_stratum))
    delays BLOB NOT NULL,             -- n little-endian int16 delays, seconds
    PRIMARY KEY(route_key, dow, band));
CREATE TABLE origin_samples(
    route_key TEXT NOT NULL, stop_id TEXT NOT NULL, dow TEXT NOT NULL, band TEXT NOT NULL,
    n_source INT NOT NULL, n INT NOT NULL, delays BLOB NOT NULL,
    PRIMARY KEY(route_key, stop_id, dow, band));
CREATE TABLE network_pool(n_source INT NOT NULL, n INT NOT NULL, delays BLOB NOT NULL);
CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT);
"""


def _pack(vals) -> bytes:
    import numpy as np
    return np.rint(np.asarray(vals, dtype=np.float64)).astype(DTYPE).tobytes()


def _thin(vals, cap: int, rng):
    """At most `cap` of vals, a seeded sample without replacement."""
    if len(vals) <= cap:
        return vals
    return rng.choice(vals, cap, replace=False)


def export(src_db: Path, out: Path, per_stratum: int = PER_STRATUM, seed: int = 0,
           verbose: bool = True, headway_days: int = export_headways.DEFAULT_DAYS) -> dict:
    import numpy as np
    if not src_db.is_file():
        raise SystemExit(f"no archive at {src_db}")
    t0 = time.time()
    cx = sqlite3.connect(f"file:{src_db}?mode=ro", uri=True, timeout=30)
    routes = [r for r, in cx.execute("SELECT DISTINCT route_key FROM observed ORDER BY route_key")]
    tmp = out.with_suffix(".tmp")
    tmp.unlink(missing_ok=True)
    Path(str(tmp) + "-journal").unlink(missing_ok=True)
    ox = sqlite3.connect(tmp)
    ox.executescript(SCHEMA)
    counts = {"routes": len(routes), "arrival_rows_in": 0, "arrival_rows_out": 0,
              "arrival_strata": 0, "arrival_strata_capped": 0,
              "origin_rows_in": 0, "origin_rows_out": 0, "origin_strata": 0, "origin_strata_capped": 0}
    rng = np.random.default_rng(seed)
    pool_vals, pool_w = [], []                 # for the network pool: kept delays and their weights
    for i, rk in enumerate(routes):
        rows = cx.execute("""
            SELECT seq, stop_id, t_arr, sched_arr, t_dep, sched_dep FROM observed
            WHERE route_key = ?""", (rk,)).fetchall()
        if not rows:
            continue
        seq = np.asarray([r[0] for r in rows], dtype=np.int64)
        nan = float("nan")
        # ---- arrival rows: what delay_samples() reads
        t_arr = np.asarray([r[2] if r[2] is not None else nan for r in rows], dtype=np.float64)
        s_arr = np.asarray([r[3] if r[3] is not None else nan for r in rows], dtype=np.float64)
        d = t_arr - s_arr
        keep = (seq > 1) & np.isfinite(d) & (d >= DELAY_LO) & (d <= DELAY_HI)
        counts["arrival_rows_in"] += int(keep.sum())
        if keep.any():
            pos = np.flatnonzero(keep)
            dows, bands = rtdata._bands_vector(t_arr[pos])
            for dow in ("wd", "we"):
                for band in ("night", "am_peak", "day", "pm_peak", "evening"):
                    vals = d[pos[(dows == dow) & (bands == band)]]
                    if not len(vals):
                        continue
                    counts["arrival_strata"] += 1
                    counts["arrival_strata_capped"] += int(len(vals) > per_stratum)
                    kept = _thin(vals, per_stratum, rng)
                    counts["arrival_rows_out"] += len(kept)
                    ox.execute("INSERT INTO delay_samples VALUES (?,?,?,?,?,?)",
                               (rk, dow, band, int(len(vals)), int(len(kept)), _pack(kept)))
                    pool_vals.append(kept)
                    pool_w.append(np.full(len(kept), len(vals) / len(kept)))
        # ---- origin rows: what origin_departure_stats() reads
        t_dep = np.asarray([r[4] if r[4] is not None else nan for r in rows], dtype=np.float64)
        s_dep = np.asarray([r[5] if r[5] is not None else nan for r in rows], dtype=np.float64)
        dd = t_dep - s_dep
        keep = (seq == 1) & np.isfinite(dd) & (dd >= DELAY_LO) & (dd <= DELAY_HI)
        counts["origin_rows_in"] += int(keep.sum())
        if keep.any():
            pos = np.flatnonzero(keep)
            stops = np.asarray([str(rows[j][1]) for j in pos])
            dows, bands = rtdata._bands_vector(t_dep[pos])
            for sid in np.unique(stops):
                at_stop = stops == sid
                for dow in ("wd", "we"):
                    for band in ("night", "am_peak", "day", "pm_peak", "evening"):
                        vals = dd[pos[at_stop & (dows == dow) & (bands == band)]]
                        if not len(vals):
                            continue
                        counts["origin_strata"] += 1
                        counts["origin_strata_capped"] += int(len(vals) > per_stratum)
                        kept = _thin(vals, per_stratum, rng)
                        counts["origin_rows_out"] += len(kept)
                        ox.execute("INSERT INTO origin_samples VALUES (?,?,?,?,?,?,?)",
                                   (rk, str(sid), dow, band, int(len(vals)), int(len(kept)), _pack(kept)))
        if verbose and (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(routes)} routes, {counts['arrival_rows_out'] + counts['origin_rows_out']:,} "
                  f"samples kept, {time.time() - t0:.0f} s", flush=True)
    # ---- network pool: the readers' fallback for a route with under 30 observations
    allv = np.concatenate(pool_vals) if pool_vals else np.zeros(0)
    if len(allv):
        w = np.concatenate(pool_w); w /= w.sum()
        pool = rng.choice(allv, min(NETWORK_POOL_N, len(allv)), replace=False, p=w)
        ox.execute("INSERT INTO network_pool VALUES (?,?,?)", (counts["arrival_rows_in"], int(len(pool)), _pack(pool)))
    # ---- observed headways: what headway_stats() reads, per stratum (aim2/export_headways.py)
    hw = export_headways.write_tables(cx, ox, days=headway_days, verbose=verbose)
    src_meta = {"source": str(src_db),
                "source_mtime": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(src_db.stat().st_mtime))}
    cx.close()
    meta = {"built_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "per_stratum": per_stratum, "seed": seed,
            "dtype": DTYPE, "delay_window_s": f"{DELAY_LO}..{DELAY_HI}",
            "strata": "delay_samples: route_key x day type x band(t_arr), seq > 1; "
                      "origin_samples: route_key x stop_id x day type x band(t_dep), seq = 1",
            **src_meta, **counts, **hw}
    ox.executemany("INSERT INTO meta VALUES (?, ?)", ((k, str(v)) for k, v in meta.items()))
    ox.commit()
    ox.execute("VACUUM")
    ox.close()
    tmp.replace(out)
    meta["size_bytes"] = out.stat().st_size
    meta["seconds"] = round(time.time() - t0)
    if verbose:
        print(f"wrote {out} ({meta['size_bytes'] / 1e6:.1f} MB) in {meta['seconds']} s")
        print(f"  arrival samples {counts['arrival_rows_in']:,} -> {counts['arrival_rows_out']:,} "
              f"({counts['arrival_strata']:,} strata, {counts['arrival_strata_capped']:,} capped at {per_stratum})")
        print(f"  origin samples  {counts['origin_rows_in']:,} -> {counts['origin_rows_out']:,} "
              f"({counts['origin_strata']:,} strata, {counts['origin_strata_capped']:,} capped)")
        print(f"  headways        {hw['headway_stop_strata']:,} stop strata, {hw['headway_route_strata']:,} route strata "
              f"over the last {hw['headway_days']} days (since {hw['headway_since']})")
    return meta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Thin arrivals.db into delay_samples.db for the server bundle")
    ap.add_argument("--src", default=str(rtdata.ARRIVALS_DB), help=f"arrivals.db to read (default {rtdata.ARRIVALS_DB})")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help=f"output file (default {DEFAULT_OUT}, git-ignored)")
    ap.add_argument("--per-stratum", type=int, default=PER_STRATUM, help=f"samples kept per stratum (default {PER_STRATUM})")
    ap.add_argument("--seed", type=int, default=0, help="seed of the random sample (default 0)")
    ap.add_argument("--headway-days", type=int, default=export_headways.DEFAULT_DAYS,
                    help=f"service days behind the headway tables (default {export_headways.DEFAULT_DAYS})")
    ap.add_argument("--force", action="store_true", help="replace an existing output file")
    args = ap.parse_args(argv)
    out = Path(args.out)
    if out.exists() and not args.force:
        raise SystemExit(f"{out} exists; pass --force to replace it")
    out.parent.mkdir(parents=True, exist_ok=True)
    export(Path(args.src), out, per_stratum=args.per_stratum, seed=args.seed, headway_days=args.headway_days)
    return 0


if __name__ == "__main__":
    sys.exit(main())

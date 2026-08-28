"""
stability_study.py - close out Aim 1's two open items with data, not fiat.

    python stability_study.py --settle     # time-to-settle distribution
    python stability_study.py --define     # pick the formal stability definition

TIME-TO-SETTLE (--settle). Defined against observation rather than against the
prediction's own history: for each stop visit, the last moment the displayed
prediction was still more than SETTLE_TOL_S wrong about the arrival the vehicle
actually made. settle lead = observed arrival - that moment. A visit whose
prediction was never materially wrong "settled from first sight". This is the
metric §3.3 of the proposal promises, made computable by the geofence
reconstruction.

FORMAL DEFINITION (--define). Three candidate stability scores are computed
over the same 15-minute windows the live tool uses, at sampled historical
anchors, and judged by one criterion: how well does the score, known at time
t, rank the realised error of the predictions on display at time t?

    S1  share of visits whose prediction span stayed within 60 s   (the v0)
    S2  1 / (1 + revisions per tracked visit)
    S3  exp(-mean |revision| / 120 s)

The winner - by Spearman correlation with realised mean absolute error -
becomes the formal definition; the study output is the evidence line for the
descriptions.md change log.
"""

from __future__ import annotations

import argparse
import math
import sqlite3
import time

import numpy as np

from rtdata import ARRIVALS_DB, COLLECTOR_DB, SQL_ROUTE_KEY, band_for

SETTLE_TOL_S = 60


# ------------------------------------------------------------- time-to-settle

def settle() -> None:
    """Stream the prediction-vs-observed join and aggregate per visit in
    Python - the SQL GROUP BY over a 24M-row join sorts itself to death."""
    t0 = time.time()
    cx = sqlite3.connect(f"file:{COLLECTOR_DB}?mode=ro", uri=True, timeout=30)
    cx.execute("ATTACH DATABASE ? AS obs", (str(ARRIVALS_DB),))
    print("scanning every prediction against its observed arrival ...", flush=True)
    cur = cx.execute(f"""
        SELECT o.service_date, o.trip_id, o.seq, o.t_arr, s.obs_ts, s.pred_arrival
        FROM obs.observed o
        CROSS JOIN stu_rev AS s INDEXED BY ix_stu_trip
          ON s.trip_id = o.trip_id AND s.stop_seq = o.seq
         AND s.start_date = replace(o.service_date, '-', '')
        WHERE o.seq > 1
          AND s.pred_arrival - s.obs_ts BETWEEN 30 AND 3600""")
    # visit -> (t_arr, last obs_ts at which the prediction was materially wrong)
    visits: dict = {}
    n_rows = 0
    while True:
        chunk = cur.fetchmany(200_000)
        if not chunk:
            break
        n_rows += len(chunk)
        for sd, trip, seq, t_arr, ots, pred in chunk:
            key = (sd, trip, seq)
            bad = ots if abs(t_arr - pred) > SETTLE_TOL_S else None
            prev = visits.get(key)
            if prev is None:
                visits[key] = (t_arr, bad)
            elif bad is not None and (prev[1] is None or bad > prev[1]):
                visits[key] = (t_arr, bad)
        if n_rows % 4_000_000 < 200_000:
            print(f"  {n_rows/1e6:.0f}M rows, {len(visits)/1e6:.2f}M visits "
                  f"({time.time()-t0:.0f}s)", flush=True)
    cx.close()
    n = len(visits)
    clean = sum(1 for _, bad in visits.values() if bad is None)
    print(f"rows: {n_rows:,}  visits: {n:,}  |  accurate from first sight: "
          f"{clean:,} ({100*clean/n:.1f}%)")
    leads = sorted(t_arr - bad for t_arr, bad in visits.values()
                   if bad is not None and 0 <= t_arr - bad <= 3600)
    if leads:
        q = lambda p_: leads[int(p_ * (len(leads) - 1))]
        print(f"settle lead (s before observed arrival that the prediction was last "
              f">{SETTLE_TOL_S}s wrong):")
        print(f"  p10={q(.1):.0f}s  p50={q(.5):.0f}s  p90={q(.9):.0f}s   n={len(leads):,}")
        print(f"  i.e. half of all visits are still materially wrong "
              f"{q(.5)/60:.1f} min before the bus arrives")
    print(f"({time.time()-t0:.0f}s)", flush=True)


# --------------------------------------------------- formal definition study

WINDOW_S = 15 * 60


def _spearman(a, b) -> float:
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    ra -= ra.mean(); rb -= rb.mean()
    d = math.sqrt((ra * ra).sum() * (rb * rb).sum())
    return float((ra * rb).sum() / d) if d else 0.0


def define(n_anchors: int = 60, seed: int = 7) -> None:
    t0 = time.time()
    rng = np.random.default_rng(seed)
    arc = sqlite3.connect(f"file:{COLLECTOR_DB}?mode=ro", uri=True, timeout=30)
    obs = sqlite3.connect(f"file:{ARRIVALS_DB}?mode=ro", uri=True, timeout=30)
    lo, hi = arc.execute("SELECT MIN(obs_ts), MAX(obs_ts) FROM stu_rev").fetchone()

    # anchors: weekday daytime moments spread across the archive
    anchors = []
    while len(anchors) < n_anchors:
        ts = int(rng.uniform(lo + WINDOW_S, hi - 900))
        dow, band = band_for(ts)
        if dow == "wd" and band in ("am_peak", "day", "pm_peak"):
            anchors.append(ts)

    samples = []                        # (S1, S2, S3, realised mean |error|)
    for a_i, t_a in enumerate(anchors):
        rows = arc.execute(f"""
            SELECT {SQL_ROUTE_KEY} AS rk, trip_id, stop_seq, start_date,
                   obs_ts, pred_arrival
            FROM stu_rev INDEXED BY ix_stu_ts
            WHERE obs_ts BETWEEN ? AND ?""", (t_a - WINDOW_S, t_a)).fetchall()
        visits: dict = {}
        for rk, trip, seq, sd, ots, pred in rows:
            visits.setdefault((rk, trip, seq, sd), []).append((ots, pred))
        per_route: dict = {}
        for (rk, trip, seq, sd), series in visits.items():
            series.sort()
            preds = [p for _, p in series]
            span = max(preds) - min(preds)
            revs = sum(1 for x, y in zip(preds, preds[1:]) if x != y)
            mag = sum(abs(y - x) for x, y in zip(preds, preds[1:]))
            d = per_route.setdefault(rk, {"n": 0, "stable": 0, "revs": 0, "mag": 0.0,
                                          "current": {}})
            d["n"] += 1
            d["stable"] += span <= 60
            d["revs"] += revs
            d["mag"] += mag
            last_ots, last_pred = series[-1]
            if t_a - 120 <= last_ots and 60 <= last_pred - t_a <= 900:
                d["current"][(trip, seq, sd)] = last_pred

        # realised error of the on-display predictions, via observed arrivals
        for rk, d in per_route.items():
            if d["n"] < 5 or len(d["current"]) < 3:
                continue
            errs = []
            for (trip, seq, sd), pred in d["current"].items():
                dashed = f"{sd[:4]}-{sd[4:6]}-{sd[6:]}"      # PK is (service_date, trip_id, seq)
                row = obs.execute(
                    "SELECT t_arr FROM observed WHERE service_date=? AND trip_id=? AND seq=?",
                    (dashed, trip, seq)).fetchone()
                if row:
                    errs.append(abs(row[0] - pred))
            if len(errs) < 3:
                continue
            s1 = d["stable"] / d["n"]
            s2 = 1.0 / (1.0 + d["revs"] / d["n"])
            s3 = math.exp(-(d["mag"] / max(d["revs"], 1)) / 120.0) if d["revs"] else 1.0
            s4 = math.exp(-(d["mag"] / d["n"]) / 120.0)
            samples.append((s1, s2, s3, s4, float(np.mean(errs))))
        if (a_i + 1) % 5 == 0:
            print(f"  anchor {a_i+1}/{n_anchors}  samples so far: {len(samples)}", flush=True)

    arr = np.asarray(samples)
    print(f"\n(route, moment) samples with outcome: {len(arr):,}   ({time.time()-t0:.0f}s)")
    print("Spearman rho vs realised mean |error| (more negative = better ranking):")
    for i, name in enumerate(["S1 span-share (v0)", "S2 1/(1+revs)",
                              "S3 exp(-mag/rev)", "S4 exp(-mag/visit)"]):
        rho = _spearman(arr[:, i], arr[:, 4])
        print(f"  {name:22} rho = {rho:+.3f}")
    lo_e = arr[arr[:, 0] >= 0.8][:, 4]
    hi_e = arr[arr[:, 0] < 0.5][:, 4]
    if len(lo_e) and len(hi_e):
        print(f"\nS1 sanity: mean |error| when S1>=0.8: {lo_e.mean():.0f}s "
              f"vs S1<0.5: {hi_e.mean():.0f}s  (n={len(lo_e)}/{len(hi_e)})")
    arc.close(); obs.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--settle", action="store_true")
    ap.add_argument("--define", action="store_true")
    ap.add_argument("--anchors", type=int, default=60)
    args = ap.parse_args()
    if args.settle:
        settle()
    if args.define:
        define(args.anchors)
    if not (args.settle or args.define):
        ap.print_help()

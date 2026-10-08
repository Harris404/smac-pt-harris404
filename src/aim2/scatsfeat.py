"""
aim2/scatsfeat.py - Brisbane City Council SCATS intersection counts as per-sample traffic features.

    python aim2/scatsfeat.py --build              # data/aim2/scats_table.npz from traffic.db
    python aim2/scatsfeat.py --report 2026-09-15  # exposure and |y| by traffic state
    (loader) scatsfeat.load_scats(d)              # FIELDS per sample

What this joins. SCATS reports, per signalised intersection and minute, the degree of saturation
(share of the signal cycle a detector was occupied) and the measured flow. traffic_collect.py keeps
5-minute aggregates per intersection and approach lane; --build reduces them to one row per
intersection and 5-minute bin (mean saturation over lane-minutes, max saturation, mean per-lane flow
in vehicles per hour) and pairs every intersection with the stops within 500 m.

Causality. A bin [t, t+300) is only usable once our collector had fetched it: the portal exposes a
minute about two to three minutes after it ends and the collector polls every two minutes, so a bin
counts as available LAG_S after it closes. For a prediction published at obs_ts the window is the
three most recent available bins, i.e. traffic in roughly the 15 minutes before publication. The
"typical" level a sample is compared with is the median over EARLIER days only, matched on weekday
against weekend and on the quarter hour, so no sample sees its own day.

Why anomalies. The absolute level of congestion at a stop is a property of the stop, which the model
already carries through the stop's own encoding (the same lesson as aim2/roadevents.py). What can add
information is how today's traffic differs from that stop's usual traffic at this time, so every
level comes with its deviation from the typical value.

Backtest, 23 Sep 2026 (results/backtest-v1/tw_base and tw_scats, training from 6 Sep, folds ending
12 and 15 Sep, three test days each, kinfeat + demand + capacity as the base, 105 columns with the
eleven here): pinball .5 moves by -0.8% and -0.1% on the two folds over all samples, -0.8% and -0.2%
on the 36% of samples whose nearest intersection reported traffic, and -0.8% and -0.2% on the tenth
of those with the largest deviation from typical. Every test day moves in the same direction, by at
most 0.6 s. None of the eleven columns reaches the top eight by gain. The run with both this group
and the road events (tw_both) lands at -0.3% and -0.0%, so the two do not add and the -0.8% is not
even stable across runs that contain the same columns: run-to-run variation from bagging and feature
sampling is of the same size. A negative result at this scale of data; if it is revisited, on a
second term-time fortnight after the school holidays, it needs several seeds per configuration
before any difference under 1% means anything.
"""
from __future__ import annotations

import argparse
import sqlite3
import sys
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore", message="Mean of empty slice")
warnings.filterwarnings("ignore", message="All-NaN slice")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from aim2.dataset import OUT_DIR                                        # noqa: E402

TRAFFIC_DB = OUT_DIR.parent / "collector" / "traffic.db"
TABLE = OUT_DIR / "scats_table.npz"
VERSION = "scats-v1"
BIN_S = 300
LAG_S = 180                                   # portal delay plus our poll interval
NEAR_M, WIDE_M = 250.0, 500.0
TZ_S = 10 * 3600
FIELDS = ("sc_sat_5", "sc_sat_15", "sc_sat_max_15", "sc_flow_15", "sc_sat_anom_15", "sc_flow_anom_15",
          "sc_sat_500_15", "sc_sat_500_anom_15", "sc_n_sites_500", "sc_dist_m", "sc_known")


def build() -> None:
    t0 = time.time()
    cx = sqlite3.connect(f"file:{TRAFFIC_DB}?mode=ro", uri=True, timeout=120)
    sites = cx.execute("SELECT tsc, lat, lon FROM scats_sites WHERE lat IS NOT NULL ORDER BY tsc").fetchall()
    tsc = np.array([s[0] for s in sites], np.int64)
    slat = np.array([s[1] for s in sites], np.float64); slon = np.array([s[2] for s in sites], np.float64)
    col = {int(t): i for i, t in enumerate(tsc)}
    rows = cx.execute("""SELECT bin, tsc, SUM(ds_sum), SUM(n_ds), MAX(ds_max), SUM(rate_sum), SUM(n)
                         FROM scats5 GROUP BY bin, tsc""").fetchall()
    cx.close()
    bins = np.array([r[0] for r in rows], np.int64)
    start = int(bins.min() // BIN_S * BIN_S)
    n_bins = int((bins.max() - start) // BIN_S) + 1
    sat = np.full((n_bins, len(tsc)), np.nan, np.float32)
    sat_max = np.full((n_bins, len(tsc)), np.nan, np.float32)
    flow = np.full((n_bins, len(tsc)), np.nan, np.float32)
    skipped = 0
    for b, t, ds_sum, n_ds, ds_max, rate_sum, n in rows:
        j = col.get(int(t))
        if j is None:
            skipped += 1
            continue
        i = (int(b) - start) // BIN_S
        if n_ds:
            sat[i, j] = ds_sum / n_ds
            sat_max[i, j] = ds_max
        if n:
            flow[i, j] = rate_sum / n
    # typical level per local day, quarter hour and site: the median over EARLIER days of the same type
    day0 = (start + TZ_S) // 86400
    n_days = int((start + (n_bins - 1) * BIN_S + TZ_S) // 86400 - day0) + 1
    day_q = np.full((n_days, 96, len(tsc)), np.nan, np.float32)      # quarter-hour means per day
    day_qf = np.full((n_days, 96, len(tsc)), np.nan, np.float32)
    local = start + np.arange(n_bins) * BIN_S + TZ_S
    di = (local // 86400 - day0).astype(int); qi = ((local % 86400) // 900).astype(int)
    for k in range(n_days):
        for q in range(96):
            m = (di == k) & (qi == q)
            if m.any():
                with np.errstate(all="ignore"):
                    day_q[k, q] = np.nanmean(sat[m], axis=0)
                    day_qf[k, q] = np.nanmean(flow[m], axis=0)
    weekend = np.array([((day0 + k + 3) % 7) >= 5 for k in range(n_days)])   # epoch day 0 was a Thursday
    typ = np.full_like(day_q, np.nan); typf = np.full_like(day_qf, np.nan)
    for k in range(n_days):
        prior = np.flatnonzero((np.arange(n_days) < k) & (weekend == weekend[k]))
        if len(prior):
            with np.errstate(all="ignore"):
                typ[k] = np.nanmedian(day_q[prior], axis=0)
                typf[k] = np.nanmedian(day_qf[prior], axis=0)
    # stop pairs
    import json
    nodes = json.loads((OUT_DIR / "nodes.json").read_text())
    nlat = np.array([n["lat"] for n in nodes], np.float64); nlon = np.array([n["lon"] for n in nodes], np.float64)
    pn, ps, pd = [], [], []
    for j in range(len(tsc)):
        d = np.hypot((nlat - slat[j]) * 110540.0, (nlon - slon[j]) * 111320.0 * np.cos(np.radians(slat[j])))
        hit = np.flatnonzero(d <= WIDE_M)
        if len(hit):
            pn.append(hit.astype(np.int32)); ps.append(np.full(len(hit), j, np.int32)); pd.append(d[hit].astype(np.float32))
    np.savez_compressed(TABLE, version=VERSION, tsc=tsc, start=start, n_bins=n_bins, day0=day0,
                        sat=sat, sat_max=sat_max, flow=flow, typ_sat=typ, typ_flow=typf, weekend=weekend,
                        pair_node=np.concatenate(pn), pair_site=np.concatenate(ps), pair_dist=np.concatenate(pd),
                        n_nodes=len(nodes), built_at=int(time.time()))
    have = np.isfinite(sat).mean()
    print(f"{TABLE.name}: {len(tsc):,} intersections, {n_bins:,} bins from "
          f"{time.strftime('%Y-%m-%d %H:%M', time.localtime(start))} ({n_days} local days), {100 * have:.0f}% of bin-site "
          f"cells filled, {len(np.concatenate(pn)):,} stop-intersection pairs within {WIDE_M:.0f} m on "
          f"{len(np.unique(np.concatenate(pn))):,} stops; {skipped:,} rows for unknown sites skipped  ({time.time() - t0:.0f}s)")


def _table() -> dict:
    with np.load(TABLE, allow_pickle=False) as z:
        if str(z["version"]) != VERSION:
            raise ValueError("stale SCATS table; rebuild with python aim2/scatsfeat.py --build")
        return {k: z[k] for k in z.files}


def load_scats(d: dict) -> dict | None:
    if not TABLE.exists():
        return None
    t = _table()
    n = len(d["obs_ts"])
    out = {k: np.full(n, np.nan, np.float32) for k in FIELDS}
    out["sc_n_sites_500"][:] = 0.0; out["sc_known"][:] = 0.0
    obs = d["obs_ts"].astype(np.int64)
    node = d["node"].astype(np.int64)
    start, n_bins = int(t["start"]), int(t["n_bins"])
    last = (obs - LAG_S - start) // BIN_S - 1                    # newest bin closed and fetched by obs_ts
    local = obs + TZ_S
    dayi = (local // 86400 - int(t["day0"])).astype(np.int64)
    quarter = ((local % 86400) // 900).astype(np.int64)
    n_days = t["typ_sat"].shape[0]
    sat, sat_max, flow, typ, typf = t["sat"], t["sat_max"], t["flow"], t["typ_sat"], t["typ_flow"]

    def window(site_idx, last_idx):
        """(rows, sites, 3) values of the three newest available bins; NaN outside the table."""
        b = last_idx[:, None, None] - np.arange(2, -1, -1)[None, None, :]
        s = site_idx[None, :, None]
        ok = (b >= 0) & (b < n_bins)
        bb = np.clip(b, 0, n_bins - 1)
        return (np.where(ok, sat[bb, s], np.nan), np.where(ok, sat_max[bb, s], np.nan), np.where(ok, flow[bb, s], np.nan))

    by_node: dict[int, list] = {}
    for nd, s, dist in zip(t["pair_node"], t["pair_site"], t["pair_dist"]):
        by_node.setdefault(int(nd), []).append((int(s), float(dist)))
    order = np.argsort(node, kind="stable"); node_sorted = node[order]
    edges = np.searchsorted(node_sorted, np.arange(int(t["n_nodes"]) + 1))
    with np.errstate(all="ignore"):
        for nd, items in by_node.items():
            rows = order[edges[nd]:edges[nd + 1]]
            if not len(rows):
                continue
            items.sort(key=lambda x: x[1])
            sites = np.array([s for s, _ in items]); dist = np.array([x for _, x in items], np.float32)
            w_sat, w_max, w_flow = window(sites, last[rows])          # rows x sites x 3
            di = np.clip(dayi[rows], 0, n_days - 1); q = quarter[rows]
            typ_here = typ[di[:, None], q[:, None], sites[None, :]]   # rows x sites
            typf_here = typf[di[:, None], q[:, None], sites[None, :]]
            sat15 = np.nanmean(w_sat, axis=2); flow15 = np.nanmean(w_flow, axis=2); max15 = np.nanmax(w_max, axis=2)
            # nearest intersection within 250 m
            if dist[0] <= NEAR_M:
                out["sc_sat_5"][rows] = w_sat[:, 0, 2]
                out["sc_sat_15"][rows] = sat15[:, 0]
                out["sc_sat_max_15"][rows] = max15[:, 0]
                out["sc_flow_15"][rows] = flow15[:, 0]
                out["sc_sat_anom_15"][rows] = sat15[:, 0] - typ_here[:, 0]
                out["sc_flow_anom_15"][rows] = flow15[:, 0] - typf_here[:, 0]
                out["sc_dist_m"][rows] = dist[0]
            out["sc_sat_500_15"][rows] = np.nanmean(sat15, axis=1)
            out["sc_sat_500_anom_15"][rows] = np.nanmean(sat15 - typ_here, axis=1)
            out["sc_n_sites_500"][rows] = np.isfinite(sat15).sum(axis=1)
            out["sc_known"][rows] = np.isfinite(sat15).any(axis=1)
    return out


def report(day: str) -> int:
    from aim2 import data as D
    d = D.load_days([day])
    f = load_scats(d)
    if f is None:
        raise SystemExit("build the table first: python aim2/scatsfeat.py --build")
    y = np.abs(d["y"].astype(np.float64)); n = len(y)
    known = f["sc_known"] > 0
    print(f"{day}: {n:,} samples; traffic known within 500 m for {100 * known.mean():.1f}%, nearest intersection within 250 m "
          f"for {100 * np.isfinite(f['sc_sat_15']).mean():.1f}%")
    for name, col in (("saturation, last 15 min", "sc_sat_15"), ("saturation minus typical", "sc_sat_anom_15"),
                      ("flow minus typical, veh/h per lane", "sc_flow_anom_15")):
        v = f[col]; ok = np.isfinite(v)
        if ok.sum() < 1000:
            continue
        qs = np.quantile(v[ok], [0.1, 0.5, 0.9])
        lo, hi = v <= qs[0], v >= qs[2]
        print(f"  {name:36s} p10/p50/p90 {qs[0]:6.1f} {qs[1]:6.1f} {qs[2]:6.1f}   mean |y| bottom tenth {y[lo].mean():6.1f} s, "
              f"top tenth {y[hi].mean():6.1f} s, unknown {y[~ok].mean():6.1f} s")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--report", metavar="DAY")
    a = ap.parse_args()
    if a.build:
        build(); return 0
    if a.report:
        return report(a.report)
    ap.print_help(); return 1


if __name__ == "__main__":
    sys.exit(main())

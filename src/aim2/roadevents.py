"""
aim2/roadevents.py - QLDTraffic road events as per-sample exposure features.

    python aim2/roadevents.py --build              # data/aim2/roadevent_table.npz from traffic.db
    python aim2/roadevents.py --report 2026-09-15  # how many samples are exposed, and |y| by exposure
    (loader) roadevents.load_roadevents(d)         # FIELDS per sample

What this joins. Each residual sample is a prediction published at obs_ts for a stop (node) whose
scheduled arrival is at obs_ts + h - sched_dev. A road event is a point with a type, a declared
duration and a delay description. The join asks, for every sample: was an event of each kind live
near this stop when the prediction was published, how close, how fresh, and is it declared live
again by the time the bus is due.

Causality. An event may only enter a sample if the archive already held it: known_from is
first_seen, the moment our collector or the cloud recorder first saw it, never `published`, which
can precede collection. An event counts as live at time t when its declared start has passed and
neither its declared end nor an archived version we had seen by then has ended it. last_seen is
never used: it is hindsight. Since 17 Sep 2026 the past-one-hour feed gives archived versions their
own timestamps (qld_event_rev), so events that vanish early are cut off causally; before that date
only the declared end is available, which can overstate a short event's life.

How much there is, and what it looks like. Exposure is rare: on 15 Sep 0.9% of samples had a live
event within 200 m of the stop and 4.4% within 500 m, and 2,000 of 12,403 stops lie within 500 m of
any event collected since 6 Sep. Long roadworks, median life 1.3 hours but p90 257 hours, also make
exposure a near-constant property of a stop, which the model already carries through that stop's own
encoding, so a comparison inside one day has almost no contrast. Across the eleven days to 16 Sep the
same stop in the same hour carries a mean |y| 27.6 s higher (standard error 6.1) when a live event is
within 200 m, and 11.6 s higher (2.7) at 500 m, while the median cell moves only 8.0 s and 3.3 s: the
association sits in the tail, not in the middle. The largest mean errors belong to events whose
wording says long delays and to events first seen under 15 minutes ago, on a few thousand samples
each. --paired reproduces these numbers; the backtest with --roadevents decides whether any of it
survives the features already in the model.

Backtest, 23 Sep 2026 (results/backtest-v1/tw_base and tw_roadevents, training from 6 Sep, folds
ending 12 and 15 Sep, three test days each, kinfeat + demand + capacity as the base): adding the ten
columns moves pinball .5 by -0.4% and 0.0% on the two folds over all samples, and by -0.2% and -0.3%
on the samples with a live event within 200 m (125,952 and 15,679 of them), -0.6% and -0.1% within
500 m. No test day moves by more than 0.5 s. The association in the paired study does not survive
the features already in the model: the exposed stops' larger errors are carried by the stop's own
encoding, the time of day and the vehicle's live state, and what remains is within day-to-day noise.
A negative result for the proposal's disruption hypothesis at this scale of data.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from aim2.dataset import OUT_DIR                                        # noqa: E402

TRAFFIC_DB = OUT_DIR.parent / "collector" / "traffic.db"
TABLE = OUT_DIR / "roadevent_table.npz"
VERSION = "roadevents-v2"
NEAR_M, WIDE_M = 200.0, 500.0
FIELDS = ("ev_n_200", "ev_n_500", "ev_dist_m", "ev_age_s", "ev_delay_level", "ev_planned",
          "ev_unplanned_500", "ev_route_n", "ev_at_arr", "ev_fresh_15m")
PLANNED_TYPES = {"Roadworks", "Special event"}


def _epoch(text) -> float:
    if not text:
        return 0.0
    try:
        return float(datetime.fromisoformat(str(text)).timestamp())
    except ValueError:
        return 0.0


def delay_level(text) -> float:
    """The feed's delay wording as an ordinal: 0 none, 1 expected, 2 long."""
    s = (text or "").lower()
    if "long delays" in s:
        return 2.0
    if "no delays" in s:
        return 0.0
    if "delays expected" in s:
        return 1.0
    return np.nan


def build() -> None:
    """One row per event, plus every (event, stop) pair within 500 m."""
    t0 = time.time()
    cx = sqlite3.connect(f"file:{TRAFFIC_DB}?mode=ro", uri=True, timeout=60)
    rows = cx.execute("SELECT id, event_type, start, end, delay, lat, lon, first_seen, last_seen FROM qld_events "
                      "WHERE lat IS NOT NULL AND first_seen IS NOT NULL").fetchall()
    archived = dict(cx.execute("SELECT id, MIN(obs_ts) FROM qld_event_rev WHERE status = 'Archived' GROUP BY id"))
    cx.close()
    if not rows:
        raise SystemExit(f"no events with coordinates in {TRAFFIC_DB}")
    eid = np.array([str(r[0]) for r in rows])
    etype = np.array([r[1] or "" for r in rows])
    start = np.array([_epoch(r[2]) for r in rows], np.float64)
    end = np.array([_epoch(r[3]) for r in rows], np.float64)
    delay = np.array([delay_level(r[4]) for r in rows], np.float32)
    lat = np.array([r[5] for r in rows], np.float64)
    lon = np.array([r[6] for r in rows], np.float64)
    known = np.array([float(r[7]) for r in rows], np.float64)
    seen_to = np.array([float(r[8] or r[7]) for r in rows], np.float64)   # the feed carried it between these
    arch = np.array([float(archived.get(str(r[0]), 0)) for r in rows], np.float64)
    planned = np.array([1.0 if t in PLANNED_TYPES else 0.0 for t in etype], np.float32)
    start = np.where(start > 0, start, known)                     # no declared start: live from when we saw it

    nodes = json.loads((OUT_DIR / "nodes.json").read_text())
    nlat = np.array([n["lat"] for n in nodes], np.float64)
    nlon = np.array([n["lon"] for n in nodes], np.float64)
    pe, pn, pd = [], [], []
    for i in range(len(rows)):
        d = np.hypot((nlat - lat[i]) * 110540.0, (nlon - lon[i]) * 111320.0 * np.cos(np.radians(lat[i])))
        hit = np.flatnonzero(d <= WIDE_M)
        if len(hit):
            pe.append(np.full(len(hit), i, np.int32)); pn.append(hit.astype(np.int32)); pd.append(d[hit].astype(np.float32))
    pair_event = np.concatenate(pe) if pe else np.zeros(0, np.int32)
    pair_node = np.concatenate(pn) if pn else np.zeros(0, np.int32)
    pair_dist = np.concatenate(pd) if pd else np.zeros(0, np.float32)
    np.savez_compressed(TABLE, version=VERSION, id=eid, event_type=etype, start=start, end=end, delay=delay,
                        known=known, seen_to=seen_to, archived=arch, planned=planned, lat=lat, lon=lon,
                        pair_event=pair_event, pair_node=pair_node, pair_dist=pair_dist,
                        n_nodes=len(nodes), built_at=int(time.time()))
    print(f"{TABLE.name}: {len(rows):,} events, {len(pair_event):,} event-stop pairs within {WIDE_M:.0f} m "
          f"on {len(np.unique(pair_node)):,} of {len(nodes):,} stops  ({time.time() - t0:.0f}s)")


def _table() -> dict:
    with np.load(TABLE, allow_pickle=False) as z:
        if str(z["version"]) != VERSION:
            raise ValueError("stale road event table; rebuild with python aim2/roadevents.py --build")
        return {k: z[k] for k in z.files}


def load_roadevents(d: dict) -> dict | None:
    """FIELDS per sample, using only events the archive held when the prediction was published."""
    if not TABLE.exists():
        return None
    t = _table()
    n = len(d["obs_ts"])
    out = {k: np.zeros(n, np.float32) for k in FIELDS}
    for k in ("ev_dist_m", "ev_age_s", "ev_delay_level", "ev_planned"):
        out[k][:] = np.nan
    obs = d["obs_ts"].astype(np.float64)
    sched = obs + d["h"].astype(np.float64) - d["sched_dev"].astype(np.float64)
    node = d["node"].astype(np.int64)
    route = d["route"].astype(np.int64)
    start, end, known, arch, seen_to = t["start"], t["end"], t["known"], t["archived"], t["seen_to"]
    unplanned = t["planned"] < 0.5

    def live(ev, at, as_of):
        """Live at `at`, judged from what the archive held at `as_of`.

        The feed carried the event between known and seen_to, and a poll at as_of would have shown it,
        so presence is tested at as_of. Its declared window is tested at `at`, which may be the
        scheduled arrival, and an archived version counts only once we had seen it."""
        return ((known[ev] <= as_of) & (as_of <= seen_to[ev]) & (start[ev] <= at)
                & ((end[ev] <= 0) | (at <= end[ev]))
                & ((arch[ev] <= 0) | (as_of < arch[ev])))

    by_node: dict[int, list] = {}
    for ev, nd, dist in zip(t["pair_event"], t["pair_node"], t["pair_dist"]):
        by_node.setdefault(int(nd), []).append((int(ev), float(dist)))
    order = np.argsort(node, kind="stable")
    node_sorted = node[order]
    edges = np.searchsorted(node_sorted, np.arange(t["n_nodes"] + 1))
    for nd, items in by_node.items():
        rows = order[edges[nd]:edges[nd + 1]]
        if not len(rows):
            continue
        ev = np.array([i for i, _ in items]); dist = np.array([x for _, x in items], np.float32)
        at_obs = obs[rows][:, None]
        on = live(ev[None, :], at_obs, at_obs)                       # samples x events, live when published
        near = on & (dist[None, :] <= NEAR_M)
        out["ev_n_200"][rows] = near.sum(1)
        out["ev_n_500"][rows] = on.sum(1)
        out["ev_unplanned_500"][rows] = (on & unplanned[ev][None, :]).sum(1)
        out["ev_fresh_15m"][rows] = (on & (obs[rows][:, None] - known[ev][None, :] <= 900)).any(1)
        at_sched = sched[rows][:, None]
        out["ev_at_arr"][rows] = (live(ev[None, :], at_sched, at_obs) & (dist[None, :] <= NEAR_M)).any(1)
        has = near.any(1)
        if has.any():
            masked = np.where(near, dist[None, :], np.inf)
            pick = masked.argmin(1)
            sel = ev[pick]
            idx = rows[has]
            out["ev_dist_m"][idx] = masked[np.arange(len(rows)), pick][has]
            out["ev_age_s"][idx] = (obs[idx] - known[sel][has])
            out["ev_delay_level"][idx] = t["delay"][sel][has]
            out["ev_planned"][idx] = t["planned"][sel][has]

    # route level: any stop of the route with a live event within 200 m
    near_pairs = t["pair_dist"] <= NEAR_M
    node_events: dict[int, np.ndarray] = {}
    for nd in np.unique(t["pair_node"][near_pairs]):
        node_events[int(nd)] = t["pair_event"][near_pairs & (t["pair_node"] == nd)]
    route_events: dict[int, np.ndarray] = {}
    for r, nd in set(zip(route.tolist(), node.tolist())):
        if nd in node_events:
            route_events[r] = np.union1d(route_events.get(r, np.zeros(0, np.int32)), node_events[nd])
    for r, ev in route_events.items():
        rows = np.flatnonzero(route == r)
        at_obs = obs[rows][:, None]
        out["ev_route_n"][rows] = live(ev[None, :].astype(np.int64), at_obs, at_obs).sum(1)
    return out


def report(day: str) -> int:
    from aim2 import data as D
    d = D.load_days([day])
    f = load_roadevents(d)
    if f is None:
        raise SystemExit("build the table first: python aim2/roadevents.py --build")
    y = np.abs(d["y"].astype(np.float64))
    n = len(y)
    print(f"{day}: {n:,} samples")
    for name, mask in (("no event within 500 m", f["ev_n_500"] == 0),
                       ("event within 500 m", f["ev_n_500"] > 0),
                       ("event within 200 m", f["ev_n_200"] > 0),
                       ("unplanned within 500 m", f["ev_unplanned_500"] > 0),
                       ("event known under 15 min", f["ev_fresh_15m"] > 0),
                       ("live again at the scheduled arrival", f["ev_at_arr"] > 0),
                       ("a live event on the route", f["ev_route_n"] > 0)):
        k = int(mask.sum())
        if k:
            print(f"  {name:38s} {k:>9,}  {100 * k / n:5.1f}%   mean |y| {y[mask].mean():6.1f} s   "
                  f"p90 |y| {np.quantile(y[mask], 0.9):6.1f} s")
        else:
            print(f"  {name:38s} {k:>9,}")
    exposed = f["ev_n_500"] > 0
    key = d["node"].astype(np.int64) * 24 + (d["sod"].astype(np.int64) // 3600)
    uk, inv = np.unique(key, return_inverse=True)
    n_e = np.bincount(inv[exposed], minlength=len(uk)); s_e = np.bincount(inv[exposed], weights=y[exposed], minlength=len(uk))
    n_u = np.bincount(inv[~exposed], minlength=len(uk)); s_u = np.bincount(inv[~exposed], weights=y[~exposed], minlength=len(uk))
    both = (n_e >= 20) & (n_u >= 20)
    if both.any():                                   # the same stop in the same hour, with and without a live event
        diff = s_e[both] / n_e[both] - s_u[both] / n_u[both]
        w = np.minimum(n_e[both], n_u[both]).astype(float)
        print(f"  paired within stop and hour: exposed minus not {np.average(diff, weights=w):+6.1f} s "
              f"over {int(both.sum()):,} cells, {int(w.sum()):,} paired samples")
    ok = np.isfinite(f["ev_delay_level"])
    for lvl in (0.0, 1.0, 2.0):
        m = ok & (f["ev_delay_level"] == lvl)
        if m.sum():
            print(f"  nearest event says delay level {lvl:.0f}      {int(m.sum()):>9,}  mean |y| {y[m].mean():6.1f} s")
    return 0


def paired(days: list[str]) -> int:
    """The same stop in the same hour, on days with a live event nearby against days without one.

    Inside one day there is almost no contrast: an event that lasts for days makes exposure a fixed
    property of the stop, which the model already carries through the stop's own encoding. Across days
    events start and end, so this is where a real association would show."""
    from aim2 import data as D
    size = int(_table()["n_nodes"]) * 24
    acc = {r: [np.zeros(size), np.zeros(size), np.zeros(size), np.zeros(size)] for r in ("500 m", "200 m", "unplanned")}
    for day in days:
        d = D.load_days([day])
        f = load_roadevents(d)
        y = np.abs(d["y"].astype(np.float64))
        key = d["node"].astype(np.int64) * 24 + d["sod"].astype(np.int64) // 3600
        for name, ex in (("500 m", f["ev_n_500"] > 0), ("200 m", f["ev_n_200"] > 0),
                         ("unplanned", f["ev_unplanned_500"] > 0)):
            ce, se, cu, su = acc[name]
            ce += np.bincount(key[ex], minlength=size)
            se += np.bincount(key[ex], weights=y[ex], minlength=size)
            cu += np.bincount(key[~ex], minlength=size)
            su += np.bincount(key[~ex], weights=y[~ex], minlength=size)
        print(f"  {day}: {len(y):,} samples, exposed within 500 m {100 * (f['ev_n_500'] > 0).mean():4.1f}%", flush=True)
    print(f"paired across {len(days)} days, cells needing 50 samples on each side")
    for name, (ce, se, cu, su) in acc.items():
        both = (ce >= 50) & (cu >= 50)
        if not both.any():
            print(f"  {name:10s} no cell has both sides")
            continue
        diff = se[both] / ce[both] - su[both] / cu[both]
        w = np.minimum(ce[both], cu[both]).astype(float)
        mean = float(np.average(diff, weights=w))
        se_ = float(np.sqrt(np.average((diff - mean) ** 2, weights=w) / both.sum()))
        print(f"  {name:10s} {int(both.sum()):>5,} cells  exposed minus not {mean:+7.1f} s  "
              f"standard error {se_:5.1f} s  median cell {float(np.median(diff)):+7.1f} s")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--report", metavar="DAY")
    ap.add_argument("--paired", nargs="*", metavar="DAY",
                    help="the same stop and hour across days, with a live event against without")
    a = ap.parse_args()
    if a.build:
        build()
        return 0
    if a.report:
        return report(a.report)
    if a.paired is not None:
        from aim2 import data as D
        days = a.paired or [x for x in D.days_available() if x >= "2026-09-06"]
        return paired(days)
    ap.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())

"""
decision_study.py - decision usefulness of the served intervals (proposal, evaluation
design): three departure policies compared on making a deadline and on the waiting
they cost, replayed on the archive with everything the agent would have known.

    python decision_study.py --days 2026-09-02 2026-09-03 ... [--deadlines 20 40] [--per-cycle 120] [--step 20]

A scenario is (service day, decision moment t0, bus route, destination stop) with at
least two trips of the route published for that stop at t0, and a deadline
T = t0 + D minutes. Every policy picks the LATEST published trip it believes makes
the deadline at the destination:

    timetable   scheduled arrival <= T                      (what a paper timetable says)
    point       the operator's prediction at t0 <= T        (what every app shows)
    p50         prediction + model median <= T              (reference)
    p90         prediction + model p90 <= T                 (the served interval's advice)
    p90+ghost   p90, but a trip with no vehicle reporting a position at t0 is not trusted
                (prediction_basis != vehicle_tracked; 82% of such near predictions never
                became an observed arrival against 12% for tracked ones)

Model quantiles are the served model's (aim2/live.py replayed to t0 with the offline
release rules) calibrated with the density x horizon shifts frozen on the 28-29 Aug
calibration block - the same shifts the holdout was scored with, fitted before any of
these days. The outcome is the chosen trip's geofence-observed arrival at the stop; a
trip never observed there (a ghost, or a stop the geofence missed) puts the passenger
on the next observed bus of the route, and no bus within three hours is a miss.

Per policy and deadline: on-time share (arrival <= T), mean slack (T - arrival, the
waiting a cautious choice costs, over on-time journeys), mean lateness over late ones,
the share of chosen trips that never arrived, and the share of scenarios where the
policy found no trip at all. Comparisons use the common support (scenarios where every
policy had a candidate). Output: data/aim2/results/decision-v1/decision_<first>_<last>.json.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aim2 import live as LV, data as D                                            # noqa: E402
from aim2.dataset import OUT_DIR, H_MIN, H_MAX                                    # noqa: E402
from reconstruct import _midnight_epoch, SERVICE_DAY_CUTOVER                      # noqa: E402
import rtdata                                                                     # noqa: E402

RESULTS = OUT_DIR / "results" / "decision-v1"
POLICIES = ("timetable", "point", "p50", "p90", "p90+ghost")
TRACKED_S = 150            # a vehicle position within this many seconds = reporting (agents/public_transport.py)
NEXT_BUS_MAX_S = 3 * 3600


def cal_shifts() -> dict:
    """The density x horizon shifts frozen on the calibration block (holdout json)."""
    path = LV.OUT_DIR / "results" / "causal-v8" / D.SPLIT_VERSION / "bound-calibration-v1" / "holdout_2026-09-02_2026-09-06.json"
    j = json.loads(path.read_text())
    return {"shifts": j["models"]["lgbm"]["shifts"]["density_horizon"], "fitted_on": j["frozen_split"]["cal"], "file": path.name}


class Outcomes:
    """Observed arrivals from arrivals.db: the chosen trip's own, or the next bus of the route."""

    def __init__(self):
        self.ob = sqlite3.connect(f"file:{rtdata.ARRIVALS_DB}?mode=ro", uri=True, timeout=30)

    def arrival(self, service_date: str, trip: str, seq: int):
        for sd in (service_date,):
            row = self.ob.execute("SELECT t_arr FROM observed WHERE service_date = ? AND trip_id = ? AND seq = ?",
                                  (sd, trip, seq)).fetchone()
            if row:
                return float(row[0])
        return None

    def next_bus(self, route_key: str, stop_id: str, after: float):
        row = self.ob.execute("""
            SELECT MIN(t_arr) FROM observed INDEXED BY ob_route_stop
            WHERE route_key = ? AND stop_id = ? AND seq > 1 AND t_arr > ? AND t_arr <= ?""",
            (route_key, stop_id, after, after + NEXT_BUS_MAX_S)).fetchone()
        return float(row[0]) if row and row[0] is not None else None


def choose(cands: list[dict], key: str, T: float, skip_untracked: bool = False):
    best = None
    for c in cands:
        if skip_untracked and not c["tracked"]:
            continue
        v = c[key]
        if v is None or v > T:
            continue
        if best is None or v > best[key]:
            best = c
    return best


def main(a) -> None:
    t0_all = time.time()
    RESULTS.mkdir(parents=True, exist_ok=True)
    results, tag = LV.deployed()
    model = LV.LiveModel(results, tag); model.threads = a.threads
    shifts = cal_shifts()
    state = LV.LiveState(model, visits="replay", fixes="next_cycle", warm_h=48)
    nodes = {s: i for i, s in enumerate(model.node_ids)}
    outcomes = Outcomes()
    rng = np.random.default_rng(0)
    rows_out = []                          # one record per scenario x deadline x policy
    n_scen = n_rows = n_fallback = 0
    for day in a.days:
        mid = _midnight_epoch(day); lo = mid + SERVICE_DAY_CUTOVER * 3600
        t_day = time.time()
        for minute in range(a.start * 60, a.end * 60, a.step):
            t0 = mid + minute * 60
            cyc = state.cx.execute("SELECT MIN(obs_ts) FROM stu_rev INDEXED BY ix_stu_ts WHERE obs_ts >= ? AND obs_ts < ?",
                                   (t0, t0 + 600)).fetchone()[0]
            if cyc is None:
                continue
            state.refresh(cyc, stu_until=cyc - 1)
            snap = state.cx.execute("""
                SELECT trip_id, route_id, start_date, stop_id, stop_seq, pred_arrival, delay FROM stu_rev INDEXED BY ix_stu_ts
                WHERE obs_ts = ? AND stop_seq > 1 AND pred_arrival - obs_ts BETWEEN ? AND ?""", (cyc, H_MIN, H_MAX)).fetchall()
            tracked = {t for t, in state.cx.execute(
                "SELECT DISTINCT trip_id FROM vpos INDEXED BY ix_vpos_ts WHERE obs_ts >= ? AND obs_ts <= ? AND trip_id != ''",
                (cyc - TRACKED_S, cyc))}
            groups: dict[tuple, list] = {}
            for trip, rid, sd, sid, seq, pred, delay in snap:
                rk = rid.split("-", 1)[0].upper()
                if rk not in state.bus or sid not in nodes:
                    continue
                groups.setdefault((rk, sid), []).append((trip, sd, seq, pred, delay))
            keys = [k for k, v in groups.items() if len({t for t, *_ in v}) >= 2]
            if not keys:
                continue
            pick = rng.choice(len(keys), min(a.per_cycle, len(keys)), replace=False)
            feats, meta_rows = [], []
            scen = []
            for i in pick:
                rk, sid = keys[i]
                cands = []
                for trip, sd, seq, pred, delay in groups[(rk, sid)]:
                    stops = state.stops_of(trip)
                    if not stops:
                        continue
                    sched = next((s[4] for s in stops if s[0] == seq), None)
                    if sched is None:
                        continue
                    sd_iso = f"{sd[:4]}-{sd[4:6]}-{sd[6:]}" if sd and len(sd) == 8 else day
                    sched_abs = _midnight_epoch(sd_iso) + sched
                    c = {"trip": trip, "service_date": sd_iso, "seq": int(seq), "pred": float(pred), "sched": float(sched_abs),
                         "tracked": trip in tracked, "h": float(pred - cyc), "q": None}
                    row = {"trip_id": trip, "route_key": rk, "stop_id": sid, "stop_seq": seq, "pred_arrival": pred, "delay_s": delay}
                    x, m = state.features(row, float(cyc))
                    if x is None:
                        lk = rtdata.residual_quantiles(rk, pred, c["h"])
                        if lk:
                            c["q"] = (lk["q10"], lk["q50"], lk["q90"]); c["source"] = "lookup"
                        n_fallback += 1
                    else:
                        feats.append(x); meta_rows.append((c, m))
                    cands.append(c)
                if len({c["trip"] for c in cands}) >= 2:
                    scen.append((rk, sid, cands))
            if feats:
                q10, q50, q90 = model.predict(np.asarray(feats, np.float32))
                for (c, m), a10, a50, a90 in zip(meta_rows, q10, q50, q90):
                    lo_, hi_, _ = LV.apply_shift(float(a10), float(a50), float(a90), LV.group_of(m["stratum"], m["hband"]), shifts)
                    c["q"] = (lo_, float(a50), hi_); c["source"] = "model"
            for rk, sid, cands in scen:
                for c in cands:
                    if c["q"] is None:
                        c["p50"] = c["p90"] = None
                    else:
                        c["p50"] = c["pred"] + c["q"][1]; c["p90"] = c["pred"] + c["q"][2]
                    c["timetable"] = c["sched"]; c["point"] = c["pred"]
                    c["arr"] = outcomes.arrival(c["service_date"], c["trip"], c["seq"])
                n_scen += 1
                for Dm in a.deadlines:
                    T = cyc + Dm * 60
                    for pol in POLICIES:
                        key = {"timetable": "timetable", "point": "point", "p50": "p50", "p90": "p90", "p90+ghost": "p90"}[pol]
                        c = choose(cands, key, T, skip_untracked=(pol == "p90+ghost"))
                        rec = {"day": day, "t0": int(cyc), "route": rk, "stop": sid, "deadline_min": Dm, "policy": pol}
                        if c is None:
                            rec.update({"feasible": False}); rows_out.append(rec); continue
                        realised, ghost = c["arr"], False
                        if realised is None:
                            ghost = True
                            realised = outcomes.next_bus(rk, sid, c["sched"])
                        rec.update({"feasible": True, "trip": c["trip"], "h": c["h"], "tracked": c["tracked"], "ghost": ghost,
                                    "source": c.get("source"), "chosen_estimate": c[key], "realised": realised,
                                    "on_time": realised is not None and realised <= T,
                                    "slack_s": (T - realised) if realised is not None else None})
                        rows_out.append(rec); n_rows += 1
            print(f"  {day} {minute//60:02d}:{minute%60:02d} scenarios {len(scen)} (total {n_scen}); fallback rows {n_fallback}  ({time.time()-t_day:.0f}s)", flush=True)
    stem = RESULTS / f"decision_{a.days[0]}_{a.days[-1]}"
    save_records(rows_out, stem.with_name(stem.name + "_records.csv.gz"))
    unverifiable = unverifiable_routes()
    summary = {"all_routes": summarise(rows_out, a.deadlines),
               "verifiable_routes": summarise(rows_out, a.deadlines, exclude_routes=unverifiable)}
    out = {"days": a.days, "deadlines_min": a.deadlines, "step_min": a.step, "per_cycle": a.per_cycle,
           "policies": POLICIES, "shifts": {"file": shifts["file"], "fitted_on": shifts["fitted_on"]},
           "model": {"run_id": model.run_id, "results": str(results)}, "n_scenarios": n_scen, "n_choices": n_rows,
           "fallback_rows": n_fallback, "unverifiable_routes": sorted(unverifiable),
           "summary": summary, "seconds": round(time.time() - t0_all),
           "conventions": {"all_routes": "every sampled route; a chosen trip never observed at the stop puts the passenger on the next observed bus",
                           "verifiable_routes": "routes whose positions map onto the stop geofences (ghost_study.py: unobserved share <= 50%) - "
                                                "there a never-observed trip is closer to a true no-show"}}
    path = stem.with_suffix(".json")
    path.write_text(json.dumps(out, indent=1, default=float))
    for conv, summ in summary.items():
        print(f"\n#### {conv}")
        print_summary(summ, a.deadlines)
    print(f"wrote {path}  ({time.time()-t0_all:.0f}s)")


def unverifiable_routes() -> set:
    """Routes ghost_study.py marked unverifiable (reconstruction blind spots), from rt_stats.db."""
    if not rtdata.STATS_DB.exists():
        return set()
    cx = sqlite3.connect(f"file:{rtdata.STATS_DB}?mode=ro", uri=True)
    try:
        return {rk for rk, in cx.execute("SELECT rk FROM ghost_routes WHERE verifiable = 0")}
    except sqlite3.Error:
        return set()
    finally:
        cx.close()


RECORD_FIELDS = ("day", "t0", "route", "stop", "deadline_min", "policy", "feasible", "trip", "h", "tracked", "ghost",
                 "source", "chosen_estimate", "realised", "on_time", "slack_s")


def save_records(rows, path: Path) -> None:
    import csv, gzip
    with gzip.open(path, "wt", newline="") as fh:
        w = csv.writer(fh); w.writerow(RECORD_FIELDS)
        for r in rows:
            w.writerow([r.get(k, "") if r.get(k) is not None else "" for k in RECORD_FIELDS])


def load_records(path: Path) -> list[dict]:
    import csv, gzip
    out = []
    with gzip.open(path, "rt", newline="") as fh:
        for r in csv.DictReader(fh):
            rec = dict(r)
            rec["t0"] = int(r["t0"]); rec["deadline_min"] = int(r["deadline_min"])
            rec["feasible"] = r["feasible"] == "True"
            if rec["feasible"]:
                rec["h"] = float(r["h"]); rec["tracked"] = r["tracked"] == "True"; rec["ghost"] = r["ghost"] == "True"
                rec["realised"] = float(r["realised"]) if r["realised"] else None
                rec["on_time"] = r["on_time"] == "True"
                rec["slack_s"] = float(r["slack_s"]) if r["slack_s"] else None
            out.append(rec)
    return out


def summarise(rows, deadlines, exclude_routes=None) -> dict:
    exclude_routes = exclude_routes or set()
    out = {}
    for Dm in deadlines:
        by_scen: dict[tuple, dict] = {}
        for r in rows:
            if r["deadline_min"] != Dm or r["route"] in exclude_routes:
                continue
            by_scen.setdefault((r["day"], r["t0"], r["route"], r["stop"]), {})[r["policy"]] = r
        common = [s for s in by_scen.values() if all(s.get(p, {}).get("feasible") for p in POLICIES)]
        d = {"n_scenarios": len(by_scen), "n_common_support": len(common), "policies": {}}
        for pol in POLICIES:
            allr = [s[pol] for s in by_scen.values() if pol in s]
            recs = [s[pol] for s in common]
            on = [r for r in recs if r["on_time"]]
            late = [r for r in recs if not r["on_time"] and r["realised"] is not None]
            d["policies"][pol] = {
                "infeasible_share": round(sum(1 for r in allr if not r["feasible"]) / max(len(allr), 1), 4),
                "n": len(recs),
                "on_time_share": round(len(on) / max(len(recs), 1), 4),
                "mean_slack_s": round(float(np.mean([r["slack_s"] for r in on])), 1) if on else None,
                "mean_lateness_s": round(float(np.mean([-r["slack_s"] for r in late])), 1) if late else None,
                "never_arrived_share": round(sum(1 for r in recs if r["realised"] is None) / max(len(recs), 1), 4),
                "chosen_ghost_share": round(sum(1 for r in recs if r["ghost"]) / max(len(recs), 1), 4),
                "chosen_untracked_share": round(sum(1 for r in recs if not r["tracked"]) / max(len(recs), 1), 4),
                "mean_horizon_s": round(float(np.mean([r["h"] for r in recs])), 0) if recs else None,
                "by_day": {},
            }
            for day in sorted({r["day"] for r in recs}):
                dr = [r for r in recs if r["day"] == day]
                d["policies"][pol]["by_day"][day] = round(sum(1 for r in dr if r["on_time"]) / len(dr), 4)
        out[str(Dm)] = d
    return out


def print_summary(summary, deadlines) -> None:
    for Dm in deadlines:
        d = summary[str(Dm)]
        print(f"\n== deadline t0 + {Dm} min: {d['n_scenarios']} scenarios, common support {d['n_common_support']} ==")
        print(f"  {'policy':10s} {'on-time':>8s} {'slack':>7s} {'late by':>8s} {'ghost':>6s} {'untrk':>6s} {'infeas':>7s} {'h':>5s}")
        for pol, s in d["policies"].items():
            print(f"  {pol:10s} {s['on_time_share']:8.3f} {s['mean_slack_s'] or 0:7.0f} {s['mean_lateness_s'] or 0:8.0f} "
                  f"{s['chosen_ghost_share']:6.3f} {s['chosen_untracked_share']:6.3f} {s['infeasible_share']:7.3f} {s['mean_horizon_s'] or 0:5.0f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--days", nargs="+", required=True)
    ap.add_argument("--deadlines", nargs="+", type=int, default=[20, 40])
    ap.add_argument("--per-cycle", type=int, default=120)
    ap.add_argument("--step", type=int, default=20, help="minutes between decision moments")
    ap.add_argument("--start", type=int, default=6); ap.add_argument("--end", type=int, default=20)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--resummarise", default=None, help="records .csv.gz of a finished run: print both conventions again")
    args = ap.parse_args()
    if args.resummarise:
        recs = load_records(Path(args.resummarise)); unv = unverifiable_routes()
        for conv, ex in (("all_routes", set()), ("verifiable_routes", unv)):
            print(f"\n#### {conv}"); print_summary(summarise(recs, args.deadlines, ex), args.deadlines)
    else:
        main(args)

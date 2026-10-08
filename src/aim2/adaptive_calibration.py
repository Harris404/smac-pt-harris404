"""
aim2/adaptive_calibration.py - can calibration follow a bad day as it unfolds?

    python aim2/adaptive_calibration.py [--days 2026-08-30 ... 2026-09-09] [--min-group 300]

The served intervals are calibrated by density x horizon CQR shifts refitted every
night on the two newest complete days. On the rail-closure Saturday 5 Sep those shifts
left the 80% interval at 77% coverage: the regime was not in the window. The disruption
flags the feature set carries (kinfeat: rail_closure_day, alert counts, cancellations)
do not isolate such a day - rail_closure_day fires on half the rows of ordinary weekdays
too - so this study tests the other route: refit within the day from arrivals already
observed, and score every hour with what was known at its start.

Schemes, all on the deployed model's raw quantiles (frozen LightGBM v8):
  window     production: shifts fitted on the two preceding days, applied all day
  intraday   hour H uses shifts fitted on today's rows whose arrival was observed before
             H (a row issued at 08:30 is calibrated with what 08:00 knew), per density x
             horizon group when at least --min-group such rows exist, else that group's
             window shift
  blend      the window rows plus today's known rows counted three times, refitted hourly
Per day: pair-weighted PICP, width and pinball .1+.9 for each scheme; per hour for the
worst days. Output: data/aim2/results/adaptive-cal-v1/adaptive_<first>_<last>.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date as _date, timedelta
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from aim2 import data as D, metrics as M, mondrian as C, live as LV, holdout as HO      # noqa: E402
from aim2.dataset import OUT_DIR                                                        # noqa: E402
from reconstruct import _midnight_epoch                                                 # noqa: E402

RESULTS = OUT_DIR / "results" / "adaptive-cal-v1"
BUNDLE = OUT_DIR / "results" / "causal-v8" / D.SPLIT_VERSION / "bound-calibration-v1"
FIELDS = ("y", "q10", "q50", "q90", "obs_ts", "h", "hband", "node", "route", "seq", "sched_dev", "dow")


def load_predictions(days: list[str], strata: np.ndarray) -> dict[str, dict]:
    """Raw deployed-model quantiles per day from whichever file holds them."""
    out: dict[str, dict] = {}
    def keep(day, d, q10, q50, q90, covered=None):
        m = np.ones(len(d["y"]), bool) if covered is None else np.asarray(covered, bool)
        rec = {k: np.asarray(d[k])[m] for k in FIELDS if k in d}
        rec["q10"], rec["q50"], rec["q90"] = q10[m], q50[m], q90[m]
        rec["days"] = [day]
        rec["w"] = HO.pair_weights({**{k: rec[k] for k in ("node", "route", "seq", "sched_dev", "obs_ts", "h")}, "day": np.zeros(len(rec["y"]), np.int16), "days": [day]})
        rec["label"] = C.combine_groups(strata[rec["node"]], rec["hband"])
        rec["arr"] = rec["obs_ts"].astype(np.float64) + rec["h"] + rec["y"]        # when the label became known
        out[day] = rec
    split_days = {s: D.split_days(s) for s in ("cal", "test")}
    for split in ("cal", "test"):
        wanted = [d for d in split_days[split] if d in days]
        if not wanted:
            continue
        d = D.load_days(split_days[split])
        with np.load(BUNDLE / f"lgbm_{split}_pred.npz", allow_pickle=False) as z:
            q10, q50, q90 = z["q10"], z["q50"], z["q90"]
        for i, day in enumerate(split_days[split]):
            if day in days:
                m = d["day"] == i
                keep(day, {k: np.asarray(d[k])[m] for k in FIELDS if k in d}, q10[m], q50[m], q90[m])
    for day in days:
        if day in out:
            continue
        for path in (BUNDLE / f"holdout_pred_lgbm_{day}.npz", LV.LIVE_DIR / f"pred_lgbm_{day}.npz"):
            if path.exists():
                d = D.load_days([day])
                with np.load(path, allow_pickle=False) as z:
                    keep(day, d, z["q10"], z["q50"], z["q90"], z["covered"] if "covered" in z.files else None)
                break
        else:
            print(f"  no raw predictions for {day}; skipped")
    return out


def group_shifts(y, q10, q90, labels, min_group: int, fallback: dict) -> dict:
    """Per-group conformal shifts with a per-group fallback instead of the global one."""
    out = {}
    for lab, name in C.DH_GROUPS:
        m = labels == lab
        if int(m.sum()) >= min_group:
            lo, hi = M.conformal_widths(y[m], q10[m], q90[m])
            out[name] = {"q10_down": float(lo), "q90_up": float(hi), "n_cal": int(m.sum()), "score_n": int(m.sum()),
                         "source": name, "fallback_reason": None}
        else:
            out[name] = {**fallback[name], "fallback_reason": "intraday_rows_below_min_group"}
    out["global"] = fallback["global"]; out["unseen"] = fallback["unseen"]
    return out


def apply(q10, q50, q90, labels, shifts):
    lo, med, hi, _ = C.apply_mondrian(q10, q50, q90, labels, shifts, C.DH_GROUPS)
    return lo, med, hi


def summarise(rec, lo, hi, mask=None) -> dict:
    mask = np.ones(len(rec["y"]), bool) if mask is None else mask
    s = HO.summarise(rec["y"], lo, rec["q50"], hi, mask, rec["w"])
    return {k: s[k] for k in ("n", "PICP", "MPIL_s", "pinball_0.1", "pinball_0.9") if k in s}


def main(a) -> None:
    t0 = time.time()
    RESULTS.mkdir(parents=True, exist_ok=True)
    results, tag = LV.deployed()
    model = LV.LiveModel(results, tag)
    first = _date.fromisoformat(a.days[0]) - timedelta(days=2)
    need = sorted({(first + timedelta(days=i)).isoformat() for i in range((_date.fromisoformat(a.days[-1]) - first).days + 1)})
    recs = load_predictions(need, model.strata)
    print(f"model run {model.run_id[:8]}; predictions for {sorted(recs)}  ({time.time()-t0:.0f}s)", flush=True)
    out = {"model_run": model.run_id, "min_group": a.min_group, "days": {}, "hourly": {}}
    for day in a.days:
        if day not in recs:
            continue
        prev = [d for d in sorted(recs) if d < day][-2:]
        if len(prev) < 2:
            print(f"  {day}: fewer than two preceding days with predictions; skipped"); continue
        win = {k: np.concatenate([recs[p][k] for p in prev]) for k in ("y", "q10", "q90", "label")}
        w_shifts = C.mondrian_shifts(win["y"], win["q10"], win["q90"], win["label"], C.DH_GROUPS)
        r = recs[day]
        lo_w, _, hi_w = apply(r["q10"], r["q50"], r["q90"], r["label"], w_shifts)
        lo_a, hi_a = r["q10"].copy(), r["q90"].copy()
        lo_b, hi_b = r["q10"].copy(), r["q90"].copy()
        mid = _midnight_epoch(day)
        hourly = []
        for H in range(3, 27):
            h0, h1 = mid + H * 3600, mid + (H + 1) * 3600
            issued = (r["obs_ts"] >= h0) & (r["obs_ts"] < h1)
            if not issued.any():
                continue
            known = r["arr"] <= h0 - 60
            if known.sum() >= a.min_group:
                s_a = group_shifts(r["y"][known], r["q10"][known], r["q90"][known], r["label"][known], a.min_group, w_shifts)
                lo, _, hi = apply(r["q10"][issued], r["q50"][issued], r["q90"][issued], r["label"][issued], s_a)
                lo_a[issued], hi_a[issued] = lo, hi
                yb = np.concatenate([win["y"]] + [r["y"][known]] * 3); q10b = np.concatenate([win["q10"]] + [r["q10"][known]] * 3)
                q90b = np.concatenate([win["q90"]] + [r["q90"][known]] * 3); lb = np.concatenate([win["label"]] + [r["label"][known]] * 3)
                s_b = C.mondrian_shifts(yb, q10b, q90b, lb, C.DH_GROUPS)
                lo, _, hi = apply(r["q10"][issued], r["q50"][issued], r["q90"][issued], r["label"][issued], s_b)
                lo_b[issued], hi_b[issued] = lo, hi
                adapted = int(sum(1 for _, name in C.DH_GROUPS if s_a[name]["fallback_reason"] is None))
            else:
                lo_a[issued], hi_a[issued] = lo_w[issued], hi_w[issued]
                lo_b[issued], hi_b[issued] = lo_w[issued], hi_w[issued]
                adapted = 0
            hourly.append({"hour": H, "n_issued": int(issued.sum()), "n_known": int(known.sum()), "groups_adapted": adapted,
                           "window": summarise(r, lo_w, hi_w, issued), "intraday": summarise(r, lo_a, hi_a, issued),
                           "blend": summarise(r, lo_b, hi_b, issued)})
        out["days"][day] = {"window_days": prev, "raw": summarise(r, r["q10"], r["q90"]), "window": summarise(r, lo_w, hi_w),
                            "intraday": summarise(r, lo_a, hi_a), "blend": summarise(r, lo_b, hi_b)}
        out["hourly"][day] = hourly
        o = out["days"][day]
        print(f"  {day} ({prev[0][5:]}/{prev[1][5:]}): raw PICP {o['raw']['PICP']:.3f} | window {o['window']['PICP']:.3f} w={o['window']['MPIL_s']:.0f} "
              f"| intraday {o['intraday']['PICP']:.3f} w={o['intraday']['MPIL_s']:.0f} | blend {o['blend']['PICP']:.3f} w={o['blend']['MPIL_s']:.0f}", flush=True)
    path = RESULTS / f"adaptive_{a.days[0]}_{a.days[-1]}.json"
    path.write_text(json.dumps(out, indent=1, default=float))
    print(f"wrote {path}  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--days", nargs="+", default=[(_date(2026, 8, 30) + timedelta(days=i)).isoformat() for i in range(11)])
    ap.add_argument("--min-group", type=int, default=300)
    main(ap.parse_args())

"""
aim2/traffic_compare.py - compare backtest runs on the whole test set and on the samples the traffic
sources actually touch.

    python aim2/traffic_compare.py --tags tw_base tw_roadevents tw_scats tw_both

A road event within 200 m touches under 1% of samples and SCATS covers about half, so a network-wide
pinball hides what the features do where they apply. For every fold this reads the run's saved
quantiles ({tag}_{fold}_pred.npz), rebuilds the test days in the same order, and scores each run on
the same subsets: everything, samples with a live event within 200 m and within 500 m, samples
whose nearest intersection reported traffic, and the tenth of those whose saturation deviated most
from its typical level. Revision-weighted and pair-weighted, as in the backtest itself.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from aim2 import data as D, holdout as Hd, roadevents as RE, scatsfeat as SC   # noqa: E402
from aim2.dataset import OUT_DIR                                             # noqa: E402

OUT = OUT_DIR / "results" / "backtest-v1"


def test_frame(test_days: list[str]) -> tuple[dict, dict]:
    parts, masks = [], {"event 200 m": [], "event 500 m": [], "traffic known": [], "traffic anomaly top 10%": []}
    for day in test_days:
        d = D.load_days([day])
        rv, sc = RE.load_roadevents(d), SC.load_scats(d)
        masks["event 200 m"].append(rv["ev_n_200"] > 0)
        masks["event 500 m"].append(rv["ev_n_500"] > 0)
        known = np.isfinite(sc["sc_sat_anom_15"])
        masks["traffic known"].append(known)
        dev = np.abs(sc["sc_sat_anom_15"])
        cut = np.nanquantile(dev[known], 0.9) if known.any() else np.inf
        masks["traffic anomaly top 10%"].append(known & (dev >= cut))
        parts.append(d)
    te = {k: np.concatenate([p[k] for p in parts]) for k in ("node", "route", "obs_ts", "h", "y", "seq", "sched_dev")}
    te["day"] = np.concatenate([np.full(len(p["y"]), i, np.int16) for i, p in enumerate(parts)])
    return te, {k: np.concatenate(v) for k, v in masks.items()}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--tags", nargs="+", default=["tw_base", "tw_roadevents", "tw_scats", "tw_both"])
    a = ap.parse_args()
    runs = {t: json.loads((OUT / f"{t}.json").read_text()) for t in a.tags if (OUT / f"{t}.json").exists()}
    base = a.tags[0]
    # a run's JSON appears only when all its folds are done; the per-fold prediction files come first
    folds = sorted(p.name[len(base) + 1:-9] for p in OUT.glob(f"{base}_*_pred.npz"))
    if not folds:
        raise SystemExit("no finished folds yet")
    for fold in folds:
        with np.load(OUT / f"{base}_{fold}_pred.npz", allow_pickle=False) as z:
            test_days = [str(d) for d in z["days"]]
        info = {"test_days": test_days}
        te, masks = test_frame(test_days)
        w_pair = Hd.pair_weights(te)
        y = te["y"].astype(np.float64)
        print(f"\nfold {fold}: test {info['test_days']}, {len(y):,} samples; subset sizes " +
              ", ".join(f"{k} {int(m.sum()):,}" for k, m in masks.items()))
        header = f"  {'run':14s} " + " ".join(f"{k:>24s}" for k in ("all", *masks))
        print(header + "      (pinball .5, revision-weighted / pair-weighted; % against " + base + ")")
        ref = {}
        for tag in a.tags:
            path = OUT / f"{tag}_{fold}_pred.npz"
            if not path.exists():
                print(f"  {tag:14s} not finished")
                continue
            with np.load(path, allow_pickle=False) as z:
                q10, q50, q90 = z["q10"], z["q50"], z["q90"]
            if len(q50) != len(y):
                print(f"  {tag:14s} prediction length {len(q50):,} does not match the test frame {len(y):,}")
                continue
            cells = []
            for name in ("all", *masks):
                m = np.ones(len(y), bool) if name == "all" else masks[name]
                if m.sum() < 100:
                    cells.append("n/a"); continue
                r = Hd.summarise(y, q10, q50, q90, m)["pinball_0.5"]
                p = Hd.summarise(y, q10, q50, q90, m, w_pair)["pinball_0.5"]
                ref.setdefault(name, (r, p))
                dr, dp = 100 * (r / ref[name][0] - 1), 100 * (p / ref[name][1] - 1)
                cells.append(f"{r:6.1f}/{p:6.1f} {dr:+5.1f}%/{dp:+5.1f}%")
            print(f"  {tag:14s} " + " ".join(f"{c:>24s}" for c in cells))
        by_day = {t: {d: v["pinball_0.5"] for d, v in f["model"]["revision_weighted"]["by_day"].items()}
                  for t in runs for f in runs[t]["folds"] if f["fold"] == fold}
        if by_day:
            days = list(next(iter(by_day.values())))
            print("  by test day (revision-weighted pinball .5): " + "; ".join(
                f"{d}: " + ", ".join(f"{t} {by_day[t][d]:.1f}" for t in by_day if d in by_day[t]) for d in days))
    return 0


if __name__ == "__main__":
    sys.exit(main())

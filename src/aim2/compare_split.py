"""
aim2/compare_split.py - the full Aim 2 evaluation table for one split, every model on the same test rows.

    AIM2_SPLIT=v2 python aim2/compare_split.py --tags lgbm stgcn_v11_s0_nograph [stgcn_v11_s0_path]

Reads each model's saved test predictions (raw quantiles, and the density x horizon Mondrian-calibrated
quantiles when mondrian.py has run) and scores them exactly as the frozen protocol does: pinball at .1,
.5 and .9, MAE at the median, PICP and MPIL of the 80% interval, the one-sided coverages below q10 and
q90; overall, by stop-density stratum, by horizon band and by test day; revision-weighted (every
published revision once) and pair-weighted (every trip-stop pair once). The operator's own prediction
(a residual of zero) is the baseline on every table; the lookup baseline's aggregates come from
lgbm.json. Writes comparison.md next to the result files.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from aim2 import data as D, holdout as Hd, lgbm as L   # noqa: E402

RESULTS = L.RESULTS
NAMES = {"lgbm": "LightGBM", "stgcn_v11_s0_nograph": "STGCN no graph", "stgcn_v11_s0_path": "STGCN graph + path"}
COLS = [("pinball_0.1", "pin .1"), ("pinball_0.5", "pin .5"), ("pinball_0.9", "pin .9"), ("MAE_median_s", "MAE s"),
        ("PICP", "PICP"), ("MPIL_s", "MPIL s"), ("cov_below_q10", "cov<q10"), ("cov_below_q90", "cov<q90")]


def fmt(r: dict) -> str:
    return " | ".join(f"{r[k]:.3f}" if k.startswith(("PICP", "cov")) else f"{r[k]:.1f}" for k, _ in COLS)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--tags", nargs="+", default=["lgbm", "stgcn_v11_s0_nograph"])
    a = ap.parse_args()
    days = D.experiment_days()
    te = D.load_days(days["test"]); y = te["y"].astype(np.float64); te["day"] = te["day"].astype(np.int64)
    n_nodes = len(json.loads((D.OUT_DIR / "nodes.json").read_text()))
    strata, sinfo = D.density_strata(days["train"], n_nodes)
    st = strata[te["node"]]
    w_pair = Hd.pair_weights(te)
    models = {"operator's own prediction": (np.zeros(len(y)),) * 3}
    for tag in a.tags:
        raw = RESULTS / f"{tag}_test_pred.npz"
        if not raw.exists():
            print(f"{tag}: no test predictions yet"); continue
        with np.load(raw, allow_pickle=False) as z:
            models[f"{NAMES.get(tag, tag)}, raw"] = tuple(z[k].astype(np.float64) for k in ("q10", "q50", "q90"))
        cal = RESULTS / f"mondrian_dh_{tag}_test_pred.npz"
        if cal.exists():
            with np.load(cal, allow_pickle=False) as z:
                q = tuple(z[k].astype(np.float64) for k in ("q10", "q50", "q90"))
                if "row_index" in z.files and not np.array_equal(z["row_index"], np.arange(len(y))):
                    idx = z["row_index"]; full = tuple(np.full(len(y), np.nan) for _ in range(3))
                    for f_, q_ in zip(full, q): f_[idx] = q_
                    q = full
            models[f"{NAMES.get(tag, tag)}, density x horizon CQR"] = q
    subsets = {"overall": np.ones(len(y), bool)}
    for i, name in enumerate(("sparse", "medium", "dense")):
        subsets[name] = st == i
    for i, (_, _, name) in enumerate(D.H_BANDS):
        subsets[name] = te["hband"] == i
    for i, d in enumerate(days["test"]):
        subsets[d] = te["day"] == i
    lines = [f"# Aim 2 evaluation on split {D.SPLIT_VERSION}", "",
             f"Test days {days['test'][0]} to {days['test'][-1]}: {len(y):,} revisions, {int(round(w_pair.sum())):,} trip-stop pairs. "
             f"Training {days['train'][0]} to {days['train'][-1]} ({len(days['train'])} days), validation {', '.join(days['val'])}, "
             f"calibration {', '.join(days['cal'])}. Density cuts (visits per day): {[round(c, 1) for c in sinfo['cuts_visits_per_day']]}.", ""]
    lj = RESULTS / "lgbm.json"
    if lj.exists():
        lk = json.loads(lj.read_text()).get("lookup", {}).get("overall")
        if lk:
            lines += ["Lookup baseline (route x day type x band x horizon), revision-weighted, overall: " + fmt(lk), ""]
    for weight_name, w in (("revision-weighted", None), ("pair-weighted", w_pair)):
        lines += [f"## {weight_name}", ""]
        for subset, m in subsets.items():
            lines += [f"### {subset} (n={int(m.sum()):,})", "", "| model | " + " | ".join(h for _, h in COLS) + " |",
                      "|---|" + "---|" * len(COLS)]
            for name, (q10, q50, q90) in models.items():
                ok = m & np.isfinite(q50)
                if ok.sum() < 100:
                    continue
                r = Hd.summarise(y, q10, q50, q90, ok, w)
                lines.append(f"| {name} | {fmt(r)} |")
            lines.append("")
    out = RESULTS / "comparison.md"
    out.write_text("\n".join(lines))
    print("\n".join(lines[:4]))
    for sec in ("### overall", "### sparse", "### dense", "### 30-60m"):
        i = lines.index(next(l for l in lines if l.startswith(sec)))
        print("\n".join(lines[i:i + 3 + len(models)]))
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

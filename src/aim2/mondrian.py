"""Group-wise (Mondrian) CQR on version-bound forecasts from already frozen models.

    python aim2/mondrian.py --lgbm --stgcn stgcn_v6 --stgcn stgcn_v6_nograph [--by density_horizon]

Grouping schemes: ``density`` = the stop's observation-density tercile (3 groups,
artifacts mondrian_<tag>.*); ``density_horizon`` = density x horizon band
(12 groups, artifacts mondrian_dh_<tag>.*). The served quantiles are consumed
per horizon, and a density-only shift left 0-5 min over-covered (.85) and
30-60 min under-covered (.77), so the finer scheme is the default.

No model, training prior or graph is reconstructed here. Both calibration and
test forecasts must come from the same complete training artifact bundle.
Historical comparisons motivated this experiment; they are not fresh holdouts.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from aim2 import artifacts as A, data as D, metrics as M, lgbm as L  # noqa: E402
from aim2.dataset import OUT_DIR                                    # noqa: E402

RESULTS = L.RESULTS
GROUPS = ((0, "sparse"), (1, "medium"), (2, "dense"))
HB_NAMES = tuple(b[2] for b in D.H_BANDS)
DH_GROUPS = tuple((lab * len(HB_NAMES) + i, f"{name}·{hb}")
                  for lab, name in GROUPS for i, hb in enumerate(HB_NAMES))
SCHEMES = {"density": GROUPS, "density_horizon": DH_GROUPS}
MIN_GROUP = 2000
COUNT_FIELDS = ("pre_anchor_crossed_n", "lower_anchored_n", "upper_anchored_n", "zero_width_n", "n")


def _groups(groups, n):
    groups = np.asarray(groups)
    if groups.shape != (n,) or groups.dtype.kind not in "iu":
        raise ValueError("Groups must be row-aligned integer labels")
    return groups


def scheme_of(table) -> str:
    for name, t in SCHEMES.items():
        if tuple(t) == tuple(table):
            return name
    return "custom"


def combine_groups(strata_rows, hband_rows) -> np.ndarray:
    """density x horizon label = stratum * n_bands + band; an unseen stratum (-1) stays -1."""
    s, h = np.asarray(strata_rows), np.asarray(hband_rows)
    if s.shape != h.shape:
        raise ValueError("Strata and horizon labels must be row-aligned")
    if h.size and (h.min() < 0 or h.max() >= len(HB_NAMES)):
        raise ValueError("Horizon band label out of range")
    out = s.astype(np.int64) * len(HB_NAMES) + h.astype(np.int64)
    out[s < 0] = -1
    return out


def mondrian_shifts(y, q10, q90, groups, table=GROUPS) -> dict:
    y, q10, q90 = M._vectors(y, q10, q90)
    groups = _groups(groups, len(y))
    g_lo, g_hi = M.conformal_widths(y, q10, q90)
    out = {"global": {"q10_down": g_lo, "q90_up": g_hi, "n_cal": len(y),
                      "score_n": len(y), "source": "global", "fallback_reason": None}}
    for lab, name in table:
        mask = groups == lab
        n = int(mask.sum())
        if n >= MIN_GROUP:
            lo, hi = M.conformal_widths(y[mask], q10[mask], q90[mask])
            source, reason, score_n = name, None, n
        else:
            lo, hi = g_lo, g_hi
            source, reason, score_n = "global", "calibration_rows_below_min_group", len(y)
        out[name] = {"q10_down": lo, "q90_up": hi, "n_cal": n, "score_n": score_n,
                     "source": source, "fallback_reason": reason}
    out["unseen"] = {**out["global"],
                     "n_cal": int((~np.isin(groups, [lab for lab, _ in table])).sum()),
                     "fallback_reason": "unseen_group"}
    return out


def apply_mondrian(q10, q50, q90, groups, shifts, table=GROUPS):
    # Always allocate float outputs: integer seconds must not truncate shifts.
    q10, q50, q90 = M._vectors(q10, q50, q90)
    M._ordered(q10, q50, q90)
    groups = _groups(groups, len(q50))
    lo, hi = q10.copy(), q90.copy()
    info = {"method": f"{scheme_of(table)}-group signed one-sided CQR with median anchoring",
            "by_group": {}, "fallback_n": 0, "unknown_group_n": 0,
            **{k: 0 for k in COUNT_FIELDS}}
    masks = [(name, groups == lab, shifts[name]) for lab, name in table]
    unknown = ~np.isin(groups, [lab for lab, _ in table])
    masks.append(("unseen", unknown, shifts.get("unseen", shifts["global"])))
    for name, mask, shift in masks:
        l_, _, h_, counts = M.apply_conformal(q10[mask], q50[mask], q90[mask],
                                             shift["q10_down"], shift["q90_up"])
        lo[mask], hi[mask] = l_, h_
        reason = "unseen_group" if name == "unseen" else shift["fallback_reason"]
        info["by_group"][name] = {**counts, "source": shift["source"],
                                   "fallback_reason": reason, "n_cal": shift["n_cal"],
                                   "score_n": shift.get("score_n", shift["n_cal"])}
        for key in COUNT_FIELDS:
            info[key] += counts[key]
        if reason is not None:
            info["fallback_n"] += counts["n"]
    info["unknown_group_n"] = int(unknown.sum())
    return lo, q50.copy(), hi, info


def three_reports(name, y, raw, groups, hband, hb_names, day, day_names, shifts,
                  table=GROUPS, strata=None):
    """`groups` are the calibration labels; `strata` (default: the groups themselves)
    are the density labels the by_density block is reported on."""
    groups = _groups(groups, len(y))
    strata = groups if strata is None else _groups(strata, len(y))
    q10, q50, q90 = raw
    r_raw = M.report(name, y, q10, q50, q90, strata, hband, hb_names, day, day_names)
    global_shift = shifts["global"]
    lo, med, hi, global_info = M.apply_conformal(q10, q50, q90,
                                                global_shift["q10_down"], global_shift["q90_up"])
    r_glob = M.report(name + " + CQR (global; median-anchored)", y, lo, med, hi,
                      strata, hband, hb_names, day, day_names)
    r_glob["calibration_output"] = global_info
    lo, med, hi, info = apply_mondrian(q10, q50, q90, groups, shifts, table)
    label = {"density": "per density", "density_horizon": "per density x horizon"}.get(
        scheme_of(table), "per group")
    r_mond = M.report(name + f" + Mondrian CQR ({label}; median-anchored)", y, lo, med, hi,
                      strata, hband, hb_names, day, day_names)
    r_mond["calibration_output"] = info
    unknown = ~np.isin(groups, [lab for lab, _ in table])
    r_mond["by_density"]["unseen"] = M.summarise(y, lo, med, hi, unknown)
    r_mond["by_group"] = {gname: M.summarise(y, lo, med, hi, groups == lab) for lab, gname in table}
    return {"raw": r_raw, "cqr_global": r_glob, "cqr_mondrian": r_mond, "shifts": shifts,
            "scheme": scheme_of(table)}


def _print_groups(by_group: dict) -> None:
    print("  -- calibrated, per calibration group --")
    for k, s in by_group.items():
        if s.get("n", 0) == 0:
            print(f"  {k:16} n=0")
            continue
        print(f"  {k:16} n={s['n']:>9,}  PICP={s['PICP']:.3f}  MPIL={s['MPIL_s']:6.0f}s  "
              f"cov<q10={s['cov_below_q10']:.3f} cov<q90={s['cov_below_q90']:.3f}")


def run_one(tag, days, node_ids, route_ids, scheme="density_horizon"):
    table = SCHEMES[scheme]
    bundle, context = A.load_bundle(RESULTS, tag, days, node_ids, route_ids)
    strata = context["strata"]
    if strata.shape != (len(node_ids),) or not np.isin(strata, [-1, 0, 1, 2]).all():
        raise ValueError("Invalid frozen density strata")

    def labels(d):
        s = strata[d["node"]]
        return s if scheme == "density" else combine_groups(s, d["hband"])

    cal = D.load_days(days["cal"])
    cal_raw, ccov = A.load_predictions(RESULTS, bundle, "cal", cal)
    shifts = mondrian_shifts(cal["y"][ccov], cal_raw[0][ccov], cal_raw[2][ccov],
                             labels(cal)[ccov], table)
    calibration = {"days": days["cal"], "samples_total": len(ccov), "samples_used": int(ccov.sum())}
    del cal, cal_raw, ccov

    # Shifts are now fixed. Test targets can only influence the scores below.
    te = D.load_days(days["test"])
    raw, covered = A.load_predictions(RESULTS, bundle, "test", te)
    name = "LightGBM" if bundle["kind"] == "lgbm" else "STGCN " + tag
    te_groups = labels(te)[covered]
    report = three_reports(name, te["y"][covered], tuple(q[covered] for q in raw),
                           te_groups, te["hband"][covered], list(HB_NAMES),
                           te["day"][covered], days["test"], shifts, table,
                           strata[te["node"]][covered])
    report.update(artifact_version=A.VERSION, run_id=bundle["run_id"], days=days,
                  protocol=bundle["protocol"], min_group=MIN_GROUP, calibration=calibration,
                  scheme=scheme, groups=[gname for _, gname in table],
                  source_bundle_sha256=A.file_digest(RESULTS / f"{tag}_bundle.json"),
                  test_rows_used=int(covered.sum()), test_rows_total=len(covered))
    # Persist exact, ordered outputs with their source-run and row alignment.
    lo, med, hi, _ = apply_mondrian(*(q[covered] for q in raw), te_groups, shifts, table)
    prefix = "mondrian" if scheme == "density" else "mondrian_dh"
    np.savez_compressed(RESULTS / f"{prefix}_{tag}_test_pred.npz", q10=lo, q50=med, q90=hi,
                        row_index=np.flatnonzero(covered), run_id=bundle["run_id"],
                        dataset_sha256=bundle["predictions"]["test"]["dataset_sha256"])
    (RESULTS / f"{prefix}_{tag}.json").write_text(json.dumps(report, indent=1, allow_nan=False))
    for key in ("raw", "cqr_global", "cqr_mondrian"):
        M.print_report(report[key])
    if scheme != "density":
        _print_groups(report["cqr_mondrian"]["by_group"])
    return report


def main(args):
    tags = (["lgbm"] if args.lgbm else []) + (args.stgcn or [])
    if not tags or len(tags) != len(set(tags)):
        raise ValueError("Select at least one distinct model tag")
    for tag in tags:
        A.checked_tag(tag)
    days = D.experiment_days()
    node_ids = [n["stop_id"] for n in json.loads((OUT_DIR / "nodes.json").read_text())]
    route_ids = json.loads((OUT_DIR / "routes.json").read_text())
    # No torch/LightGBM runtime imports are needed to calibrate cached forecasts.
    for tag in tags:
        run_one(tag, days, node_ids, route_ids, args.by)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lgbm", action="store_true")
    ap.add_argument("--stgcn", action="append", help="bound result tag, e.g. stgcn_v6")
    ap.add_argument("--by", choices=sorted(SCHEMES), default="density_horizon",
                    help="calibration grouping scheme (default: density_horizon)")
    main(ap.parse_args())

"""
aim2/neighbour_diag.py - where does the graph help or hurt? The graph model against the no-graph model,
grouped by how much neighbourhood information the graph convolution could actually draw on.

    AIM2_SPLIT=v2 python aim2/neighbour_diag.py

For every test sample the stop's graph neighbours (route, spatial and transfer relations, as the STGCN
saw them) are counted in two ways: the static degree, and the number of neighbours whose feed carried
any activity in the twelve 5-minute bins before the prediction was published, which is exactly the
window the network's temporal convolution reads. Pinball loss at the median is then compared per group
for the graph + path model, the no-graph model and LightGBM, so that a mechanism ("the graph adds noise
where the neighbourhood is quiet, information where it is busy") becomes a measurable claim.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from aim2 import data as D, holdout as Hd, lgbm as L   # noqa: E402

RESULTS = L.RESULTS
P = 12
TAGS = {"no graph": "stgcn_v11_s0_nograph", "graph + path": "stgcn_v11_s0_path", "LightGBM": "lgbm"}


def pin50(y, q50):
    d = y - q50
    return np.maximum(0.5 * d, -0.5 * d)


def main() -> int:
    days = D.experiment_days()["test"]
    d = D.load_days(days); y = d["y"].astype(np.float64); d["day"] = d["day"].astype(np.int64)
    w_pair = Hd.pair_weights(d)
    ctx = np.load(RESULTS / "stgcn_v11_s0_path_context.npz", allow_pickle=False)
    N = int(ctx["graph_n"]); strata = ctx["strata"]
    edges = np.concatenate([ctx["graph_route"], ctx["graph_spatial"], ctx["graph_transfer"]])
    edges = edges[edges[:, 0] != edges[:, 1]]
    A = sp.coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(N, N)).tocsr()
    A = ((A + A.T) > 0).astype(np.float32)                         # undirected union, binary
    degree = np.asarray(A.sum(1)).ravel()
    losses = {}
    for name, tag in TAGS.items():
        with np.load(RESULTS / f"{tag}_test_pred.npz", allow_pickle=False) as z:
            losses[name] = pin50(y, z["q50"].astype(np.float64))
    # neighbours with feed activity in the P bins before the sample's bin, per test day
    active = np.zeros(len(y), np.int32)
    for i, day in enumerate(days):
        with np.load(D.OUT_DIR / f"history_{day}.npz", allow_pickle=False) as z:
            count = z["count"]                                        # (T, N) revisions published per bin
        T = count.shape[0]
        busy = (count > 0).astype(np.float32)
        recent = np.zeros_like(busy)
        for t in range(T):                                            # any activity in bins t-P .. t-1
            recent[t] = busy[max(0, t - P):t].max(0) if t > 0 else 0
        nb = (sp.csr_matrix(recent) @ A.T).toarray()                 # (T, N): active neighbours per stop and bin
        rows = np.flatnonzero(d["day"] == i)
        t = np.clip(d["bin"][rows].astype(np.int64), 0, T - 1)
        active[rows] = nb[t, d["node"][rows].astype(np.int64)]
    st = strata[d["node"].astype(np.int64)]
    print(f"test days {days}: {len(y):,} samples; graph edges {int(A.nnz // 2):,}; stop degree median {np.median(degree):.0f}, "
          f"p90 {np.quantile(degree, .9):.0f}; active neighbours per sample: median {np.median(active):.0f}, "
          f"share with none {100 * (active == 0).mean():.1f}%")
    groups = [("0", active == 0), ("1-2", (active >= 1) & (active <= 2)), ("3-5", (active >= 3) & (active <= 5)),
              ("6-10", (active >= 6) & (active <= 10)), ("11-20", (active >= 11) & (active <= 20)), ("21+", active >= 21)]
    deg = degree[d["node"].astype(np.int64)]
    dgroups = [("degree 1-2", deg <= 2), ("degree 3-4", (deg >= 3) & (deg <= 4)), ("degree 5-8", (deg >= 5) & (deg <= 8)),
               ("degree 9+", deg >= 9)]
    lines = [f"# Graph against no graph by neighbourhood activity ({D.SPLIT_VERSION}, test {days[0]}..{days[-1]})", "",
             "Active neighbours = graph neighbours with any published revision in the 12 bins before the sample. "
             "Pinball .5 in seconds, revision-weighted; the pair-weighted difference is given alongside.", "",
             "| group | samples | share | no graph | graph + path | graph vs no graph | pair-weighted | LightGBM | graph vs LightGBM |",
             "|---|---|---|---|---|---|---|---|---|"]
    out = {}
    def row(label, m):
        n = int(m.sum())
        if n < 1000:
            return
        ng, gp, lg = (losses[k][m].mean() for k in ("no graph", "graph + path", "LightGBM"))
        wp = w_pair[m]
        ng_p = np.sum(wp * losses["no graph"][m]) / wp.sum(); gp_p = np.sum(wp * losses["graph + path"][m]) / wp.sum()
        out[label] = {"n": n, "no_graph": ng, "graph_path": gp, "lgbm": lg, "graph_vs_nograph_pct": 100 * (gp / ng - 1),
                      "graph_vs_nograph_pair_pct": 100 * (gp_p / ng_p - 1), "graph_vs_lgbm_pct": 100 * (gp / lg - 1)}
        lines.append(f"| {label} | {n:,} | {100 * n / len(y):.1f}% | {ng:.1f} | {gp:.1f} | {100 * (gp / ng - 1):+.1f}% | "
                     f"{100 * (gp_p / ng_p - 1):+.1f}% | {lg:.1f} | {100 * (gp / lg - 1):+.1f}% |")
    for label, m in groups:
        row(f"active neighbours {label}", m)
    lines.append("| | | | | | | | | |")
    for label, m in dgroups:
        row(label, m)
    lines.append("| | | | | | | | | |")
    for si, sname in enumerate(("sparse", "medium", "dense")):
        for label, m in (("none active", active == 0), ("1-5 active", (active >= 1) & (active <= 5)), ("6+ active", active >= 6)):
            row(f"{sname} stops, {label}", m & (st == si))
    lines.append("| | | | | | | | | |")
    for hi, hname in enumerate(("0-5m", "5-15m", "15-30m", "30-60m")):
        for label, m in (("none active", active == 0), ("6+ active", active >= 6)):
            row(f"{hname}, {label}", m & (d["hband"] == hi))
    (RESULTS / "neighbour_diag.md").write_text("\n".join(lines) + "\n")
    (RESULTS / "neighbour_diag.json").write_text(json.dumps(out, indent=1))
    print("\n".join(lines[4:]))
    print(f"\nwrote {RESULTS / 'neighbour_diag.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Train/validation-only neighbour-signal screening, NOT a STGCN benchmark.

Fixed-budget LightGBM quantile feature ablations, identical sampled rows/seeds.
Only raw published-history fields are read from v2/v3/v4 caches; the old
observed-arrival fields are NEVER read. Whole bins are conservatively released
after the first collector-cycle start at/after their end. No test-day datasets,
early stopping, CQR or hyperparameter search. Leave the last training day as
an embargo before validation. Results are exploratory, not causal propagation
proof or an estimate of full-data STGCN performance.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from aim2 import data as D, history as H, lgbm as L, metrics as M
from reconstruct import GTFS_DB, _midnight_epoch

RELATIONS = ("route", "spatial", "transfer", "upstream", "downstream")
VARIANTS = {"own": (), "route": ("route",), "route_spatial": ("route", "spatial"),
            "all": ("route", "spatial", "transfer"), "upstream": ("upstream",),
            "downstream": ("downstream",)}
RAW = ("count", "delay_count", "delay_mean", "hmean",
       "route_count", "route_delay_count", "route_delay_mean")
VERSIONS = {"raw-feed-history-v2", "raw-feed-history-v3-observed", H.FEATURE_VERSION}


def adjacency(n, edges, symmetric=True):
    """A[receiver, source]; input directed edges are source -> receiver."""
    edges = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    source, dest = edges.T
    if symmetric:
        source, dest = np.r_[source, dest], np.r_[dest, source]
    a = csr_matrix((np.ones(len(source), np.float32), (dest, source)), shape=(n, n))
    a.setdiag(0); a.eliminate_zeros(); a.data[:] = 1
    return a


def graph(nodes, routes):
    idx = {n["stop_id"]: i for i, n in enumerate(nodes)}
    with np.load(H.OUT_DIR / "adjacency.npz", allow_pickle=False) as z:
        edges = {r: z[r].copy() for r in RELATIONS[:3]}
    allowed = set(map(tuple, edges["route"].tolist()))
    directed = set()
    with sqlite3.connect(f"file:{GTFS_DB}?mode=ro", uri=True) as gx:
        bus = {t for t, r in gx.execute("SELECT trip_id, route_id FROM trips")
               if r.split("-", 1)[0].upper() in routes}
        previous_trip = previous_stop = None
        for trip, _, stop in gx.execute("SELECT trip_id, seq, stop_id FROM stop_times ORDER BY trip_id, seq"):
            if trip not in bus:
                continue
            if trip == previous_trip and previous_stop in idx and stop in idx:
                u, v = idx[previous_stop], idx[stop]
                if u != v and (min(u, v), max(u, v)) in allowed:
                    directed.add((u, v))
            previous_trip, previous_stop = trip, stop
    mats = {r: adjacency(len(nodes), e) for r, e in edges.items()}
    mats["upstream"] = adjacency(len(nodes), sorted(directed), False)
    mats["downstream"] = mats["upstream"].T.tocsr()
    info = {r: {"directed_messages": int(a.nnz), "nodes_with_neighbors": int((a.getnnz(axis=1) > 0).sum()),
                "mean_degree": float(a.getnnz(axis=1).mean())} for r, a in mats.items()}
    info["route_transfer_overlap_edges"] = len(allowed & set(map(tuple, edges["transfer"].tolist())))
    info["route_reciprocal_directed_edges"] = sum((v, u) in directed for u, v in directed)
    info["geometry_is_not_road_or_causal_ground_truth"] = True
    return mats, info


def release_bins(raw, cycles, midnight):
    """Do not backdate a completed aggregate to its constituent poll starts."""
    t = raw["count"].shape[0]
    end = midnight + (np.arange(t) + 1) * H.BIN_S
    i = np.searchsorted(cycles, end, side="left")
    valid = i < len(cycles)
    dest = np.zeros(t, int)
    dest[valid] = (cycles[i[valid]] - midnight) // H.BIN_S
    valid &= (dest >= 0) & (dest < t)
    out = {}
    sums = {"delay_mean": ("delay_count", raw["delay_mean"] * raw["delay_count"]),
            "hmean": ("count", raw["hmean"] * raw["count"]),
            "route_delay_mean": ("route_delay_count", raw["route_delay_mean"] * raw["route_delay_count"])}
    for key, value in raw.items():
        out[key] = np.zeros_like(value)
        source = sums[key][1] if key in sums else value
        np.add.at(out[key], dest[valid], source[valid])
    for key, (denom, _) in sums.items():
        out[key] /= np.maximum(out[denom], 1)
    return out


def raw_history(day, nodes, routes):
    path = H.OUT_DIR / f"history_{day}.npz"
    with np.load(path, allow_pickle=False) as z:
        if (str(z["feature_version"]) not in VERSIONS or str(z["date"]) != day
                or not np.array_equal(z["node_ids"], [n["stop_id"] for n in nodes])
                or not np.array_equal(z["route_ids"], routes)):
            raise ValueError(f"Unrecognised or mismatched raw-history cache: {path}")
        # Allowlist is intentional. Do NOT load/copy z['obs_count'], even in v4.
        raw = {k: z[k].copy() for k in RAW}
    mid = _midnight_epoch(day)
    with sqlite3.connect(f"file:{H.COLLECTOR_DB}?mode=ro", uri=True) as cx:
        cycles = np.array([r[0] for r in cx.execute(
            "SELECT DISTINCT obs_ts FROM poll_log WHERE obs_ts >= ? AND obs_ts < ? ORDER BY obs_ts",
            (mid, mid + 28 * 3600))], dtype=np.int64)
    g = release_bins(raw, cycles, mid)
    for key in H.FIELDS:
        if key not in g:
            g[key] = np.zeros((H.T, len(routes) if key.startswith("route_") else len(nodes)), np.float32)
    return {**{k: a[None] for k, a in g.items()}, "T": H.T}


def neighbor_features(d, g, mats):
    """Previous 1/3/6 completed availability bins; no labels/current bin."""
    n = g["delay_count"][0]
    s = g["delay_mean"][0] * n
    cn, cs = [np.concatenate([np.zeros_like(a[:1]), np.cumsum(a, axis=0)]) for a in (n, s)]
    b, node = d["bin"], d["node"]
    times = np.arange(len(n))
    out = {}
    for k in (1, 3, 6):
        count = cn[times] - cn[np.maximum(times - k, 0)]
        total = cs[times] - cs[np.maximum(times - k, 0)]
        for rel, a in mats.items():
            nn = a.dot(count.T).T
            ss = a.dot(total.T).T
            active = a.dot((count > 0).astype(np.float32).T).T
            degree = a.getnnz(axis=1)
            prefix = f"{rel}_{k}_"
            nc, sums = nn[b, node], ss[b, node]
            out[prefix + "count"] = nc
            out[prefix + "mean"] = np.where(nc > 0, sums / np.maximum(nc, 1), np.nan)
            out[prefix + "active"] = active[b, node]
            out[prefix + "fraction"] = active[b, node] / np.maximum(degree[node], 1)
    return out


def sample(day, cap):
    d = D.load_days([day])
    original_n = len(d["y"])
    rng = np.random.default_rng(int(day.replace("-", "")))
    idx = np.sort(rng.choice(original_n, min(cap, original_n), replace=False))
    out = {k: v[idx] for k, v in d.items() if isinstance(v, np.ndarray)}
    out["source_row"] = idx
    return out, original_n


def coverage_stats(d, features, strata):
    # Report both revision-weighted and unique stop/time-cell availability.
    key = (d["day"].astype(np.int64) * H.T + d["bin"]) * len(strata) + d["node"]
    _, unique = np.unique(key, return_index=True)
    result = {}
    for rel in RELATIONS:
        result[rel] = {}
        for k in (1, 3, 6):
            has = features[f"{rel}_{k}_count"] > 0
            own = features[f"lag{k}_delay_n"] > 0
            groups = {}
            for label, value in (("all", None), ("sparse", 0), ("medium", 1), ("dense", 2)):
                mask = np.ones(len(has), bool) if value is None else strata[d["node"]] == value
                lack = mask & ~own
                selected = unique[mask[unique]]
                groups[label] = {"n": int(mask.sum()), "own_available": float(own[mask].mean()),
                    "neighbor_available": float(has[mask].mean()), "own_missing_n": int(lack.sum()),
                    "neighbor_available_when_own_missing": float(has[lack].mean()) if lack.any() else None,
                    "unique_cells_n": len(selected), "unique_cell_neighbor_available": float(has[selected].mean())}
            result[rel][str(k * 5) + "m"] = groups
    return result


def run(args):
    import lightgbm as lgb
    started = time.time()
    # Use only train/val from the shared protocol; never open cal or test.
    original_train, val_days = D.split_days("train"), D.split_days("val")
    train_days = original_train[:-1]  # full service-day embargo before validation
    if not train_days or not val_days:
        raise ValueError("Need training and validation dates")
    days = train_days + val_days
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = H.OUT_DIR / "diagnostics" / f"neighbor_signal_{run_id}"
    output.mkdir(parents=True, exist_ok=False)
    nodes = json.loads((H.OUT_DIR / "nodes.json").read_text())
    routes = json.loads((H.OUT_DIR / "routes.json").read_text())
    print(f"output: {output}", flush=True)
    mats, graph_info = graph(nodes, set(routes))
    strata, density_info = D.density_strata(train_days, len(nodes))
    data_parts, feature_parts, populations = [], [], {}
    for i, day in enumerate(days):
        d, original_n = sample(day, args.train_per_day if day in train_days else args.val_per_day)
        g = raw_history(day, nodes, routes)
        f = {k: v for k, v in L.lag_features(d, g, len(nodes), len(routes)).items()
             if not k.startswith(("olag", "rolag"))}
        f.update(neighbor_features(d, g, mats))
        d["day"] = np.full(len(d["y"]), i, np.int16)
        data_parts.append(d); feature_parts.append(f); populations[day] = original_n
        print(f"{day}: {len(d['y']):,}/{original_n:,} rows; features ready ({time.time()-started:.0f}s)", flush=True)
        del g
    d = {k: np.concatenate([p[k] for p in data_parts]) for k in data_parts[0]}
    f = {k: np.concatenate([p[k] for p in feature_parts]) for k in feature_parts[0]}
    del data_parts, feature_parts
    train = d["day"] < len(train_days); val = ~train
    tr = {k: v[train] for k, v in d.items()}
    va = {k: v[val] for k, v in d.items()}
    nm, ns, _, rm = L.target_encoding(tr, len(nodes), len(routes))
    density = np.maximum(strata + 1, 0).astype(np.float32)
    own = {k: v for k, v in f.items() if not k.startswith(tuple(r + "_" for r in RELATIONS))}
    base, base_names = L.build_matrix(d, own, nm, ns, density, rm)
    extra_names = [k for k in f if k not in own]
    extra = np.column_stack([f[k] for k in extra_names]).astype(np.float32)
    x = np.column_stack([base, extra]); names = base_names + extra_names
    del base, extra
    st = strata[va["node"]]
    availability = coverage_stats(va, {k: v[val] for k, v in f.items()}, strata)
    cfg = dict(objective="quantile", learning_rate=.05, num_leaves=31, min_data_in_leaf=100,
               feature_fraction=1., bagging_fraction=.8, bagging_freq=1, max_bin=127,
               num_threads=args.threads, verbose=-1)
    reports, predictions = {}, {}
    for variant, rels in VARIANTS.items():
        columns = [i for i, name in enumerate(names) if i < len(base_names)
                   or name.startswith(tuple(r + "_" for r in rels))]
        feature_names = [names[i] for i in columns]
        xt, xv = x[train][:, columns], x[val][:, columns]
        cat = [feature_names.index(k) for k in ("route", "hband", "dow")]
        reports[variant] = []
        for seed in args.seeds:
            pred = []
            for alpha in M.ALPHAS:
                dataset = lgb.Dataset(xt, tr["y"], feature_name=feature_names, categorical_feature=cat)
                model = lgb.train({**cfg, "alpha": alpha, "seed": seed, "bagging_seed": seed},
                                  dataset, num_boost_round=args.rounds)
                pred.append(model.predict(xv, num_threads=args.threads))
            # Keep the independently trained median unchanged when ordering raw heads.
            p50 = pred[1]; p10 = np.minimum(pred[0], p50); p90 = np.maximum(pred[2], p50)
            r = M.report(variant, va["y"], p10, p50, p90, st, va["hband"],
                         [b[2] for b in D.H_BANDS], va["day"], days)
            r.update(seed=seed, n_features=len(columns), n_trees_per_quantile=args.rounds)
            reports[variant].append(r)
            predictions[f"{variant}_seed{seed}"] = np.column_stack([p10, p50, p90]).astype(np.float32)
            print(f"{variant} seed={seed} MAE={r['overall']['MAE_median_s']} "
                  f"PICP={r['overall']['PICP']} ({time.time()-started:.0f}s)", flush=True)
    # Paired improvements use identical rows and matching seeds, per validation day.
    paired = {}
    for variant in VARIANTS:
        if variant == "own":
            continue
        paired[variant] = []
        for seed in args.seeds:
            a, b = predictions[f"own_seed{seed}"], predictions[f"{variant}_seed{seed}"]
            for i, day in enumerate(days):
                mask = va["day"] == i
                if mask.any():
                    gain = np.abs(va["y"][mask] - a[mask, 1]) - np.abs(va["y"][mask] - b[mask, 1])
                    paired[variant].append({"seed": seed, "day": day, "MAE_gain_s": float(gain.mean())})
    base_pred = np.mean([predictions[f"own_seed{s}"][:, 1] for s in args.seeds], axis=0)
    correlations = {}
    for rel in RELATIONS:
        values = f[f"{rel}_3_mean"][val]
        mask = np.isfinite(values)
        correlations[rel] = {"n": int(mask.sum())}
        for label, target in (("official_residual", va["y"]),
                              ("remaining_residual", va["y"] - base_pred)):
            r = (float(np.corrcoef(values[mask], target[mask])[0, 1])
                 if mask.sum() > 1 and np.std(values[mask]) > 0 and np.std(target[mask]) > 0 else None)
            correlations[rel][label + "_pearson_r"] = r
    hashes = {name: hashlib.sha256((H.OUT_DIR / name).read_bytes()).hexdigest()
              for name in ("adjacency.npz", "nodes.json", "routes.json")}
    result = {"kind": "exploratory LightGBM neighbor-feature ablation; NOT STGCN",
        "train_days": train_days, "embargo_days": original_train[-1:], "validation_days": val_days,
        "split_version": D.SPLIT_VERSION, "calibration_used": False, "test_used": False,
        "history": "raw published feed only; whole-bin conservative next-cycle release",
        "observed_arrival_features_used": False, "config": vars(args), "population_by_day": populations,
        "training_rows": int(train.sum()), "validation_rows": int(val.sum()), "input_hashes": hashes,
        "graph": graph_info, "density": density_info, "availability": availability,
        "official_point_MAE_s": float(np.abs(va["y"]).mean()), "reports": reports,
        "paired_day_gains": paired, "descriptive_correlations": correlations,
        "limits": ["Only two validation days: no reliable across-day significance claim.",
                   "Quantile endpoints ordered around unchanged median; no CQR used.",
                   "Neighbor association does not establish physical delay propagation.",
                   "Strata and priors use training only; evaluation retains original label-selection filters.",
                   "Raw poll-start aggregates released conservatively; no exact ingestion timestamps.",
                   "Direction comes from a static GTFS index, not actual shared-road ground truth."],
        "elapsed_s": time.time() - started}
    (output / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    np.savez_compressed(output / "predictions.npz", **predictions, y=va["y"], day=va["day"],
                        node=va["node"], route=va["route"], bin=va["bin"], strata=st,
                        source_row=va["source_row"], validation_day_names=days)
    np.savez_compressed(output / "training_sample.npz", day=tr["day"], source_row=tr["source_row"])
    print(f"complete: {output / 'results.json'}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train-per-day", type=int, default=25000)
    ap.add_argument("--val-per-day", type=int, default=50000)
    ap.add_argument("--rounds", type=int, default=120)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--threads", type=int, default=2)
    run(ap.parse_args())

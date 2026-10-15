"""
aim2/mlp_tabular.py - the same feature matrix as LightGBM, learned by a plain MLP.

    AIM2_SPLIT=v2 python aim2/mlp_tabular.py --sample-frac 0.15 --train-cap 6000000 --tag mlp_tab
    AIM2_SPLIT=v2 python aim2/mlp_tabular.py ... --neighbours --tag mlp_tab_nb

    AIM2_SPLIT=v2 python aim2/mlp_tabular.py ... --node-emb 16 --graph-hops 0 --tag mlp_node16
    AIM2_SPLIT=v2 python aim2/mlp_tabular.py ... --node-emb 16 --graph-hops 2 --tag mlp_graph16

Purpose: tell "trees versus a neural network on identical inputs" apart from "graph versus no
graph". --node-emb adds a learned vector per stop (stop identity, no graph); --graph-hops adds
that vector propagated over the normalised stop graph (route, spatial and transfer relations,
one and two hops), i.e. a graph embedding on top of the identical per-trip inputs, so the graph
architecture is tested without the grid and window machinery of the STGCN. The rows are the ones lgbm.py trains on (same seeded thinning, same cap), the columns are
the same (optionally with the graph-neighbour aggregates), and one network with monotone outputs
learns the 0.1 / 0.5 / 0.9 quantiles under the pinball loss, early-stopped on the validation days,
then shifted with conformal widths from the calibration block and scored and saved exactly like
the other models, so compare_split.py can read it by tag. If this network trails LightGBM by the
same margin as the STGCN does, the gap belongs to the learner family, not to the grid or the graph.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from aim2 import data as D                     # noqa: E402
from aim2 import metrics as M                  # noqa: E402
from aim2 import kinfeat as K, weather as W    # noqa: E402
from aim2 import artifacts as A                # noqa: E402
from aim2 import lgbm as L                     # noqa: E402
from aim2.dataset import OUT_DIR               # noqa: E402

RESULTS = L.RESULTS
CATEGORICAL = ("route", "hband", "dow")


def prepare(train_cap: int, sample_frac: float, neighbours: bool, eval_frac: float = 1.0) -> dict:
    """Mirror lgbm.main up to the feature matrices: identical rows, identical columns."""
    t0 = time.time()
    nodes = json.loads((OUT_DIR / "nodes.json").read_text()); n_nodes = len(nodes)
    routes = json.loads((OUT_DIR / "routes.json").read_text()); n_routes = len(routes)
    days = D.experiment_days()
    print("days:", days, flush=True)
    sets = {s: D.load_days(days[s]) for s in ("train", "val")}
    pre_caches = {}
    if sample_frac < 1.0:
        keep = np.random.default_rng(1).random(len(sets["train"]["y"])) < sample_frac
        pre_caches["train"] = D.thinned_caches(sets["train"], keep, n_nodes, n_routes)
        sets["train"] = D.thin_rows(sets["train"], keep)
        print(f"  training samples thinned to {sample_frac:.2f}: {int(keep.sum()):,}", flush=True)
    strata, sinfo = D.density_strata(days["train"], n_nodes)
    density = np.zeros(n_nodes, np.float32)
    density[strata >= 0] = strata[strata >= 0] + 1
    node_mean, node_std, node_n, route_mean = L.target_encoding(sets["train"], n_nodes, n_routes)
    A_nb = L.neighbour_matrix(n_nodes) if neighbours else None
    flags = {}

    def features(d, caches=None):
        g = D.load_history(d["days"], n_nodes, n_routes)
        lag = L.lag_features(d, g, n_nodes, n_routes)
        if A_nb is not None:
            lag.update(L.neighbour_features(d, g, A_nb, lag))
        if caches is not None:
            tf, kf = caches
        else:
            tf = D.load_tripfeat(d, n_nodes, n_routes)
            kf = K.load_kinfeat(d)
        wx = W.load_weather(d)
        flags.update(trip=tf is not None, kinfeat=kf is not None, weather=wx is not None)
        return L.build_matrix(d, lag, node_mean, node_std, density, route_mean, tf, kf, wx)

    feats, names = {}, None
    for s in sets:
        feats[s], names = features(sets[s], pre_caches.get(s))
    print(f"features {len(names)} ({time.time() - t0:.0f}s)", flush=True)
    rng = np.random.default_rng(0)
    tr_idx = rng.choice(len(sets["train"]["y"]), min(train_cap, len(sets["train"]["y"])), replace=False)
    va_idx = rng.choice(len(sets["val"]["y"]), min(1_000_000, len(sets["val"]["y"])), replace=False)
    return dict(n_nodes=n_nodes, n_routes=n_routes, nodes=nodes, routes=routes, days=days, sets=sets,
                strata=strata, sinfo=sinfo, density=density, node_mean=node_mean, node_std=node_std,
                route_mean=route_mean, names=names, features=features, flags=flags,
                Xtr=feats["train"][tr_idx], ytr=sets["train"]["y"][tr_idx].astype(np.float32),
                Xva=feats["val"][va_idx], yva=sets["val"]["y"][va_idx].astype(np.float32),
                ntr=sets["train"]["node"][tr_idx].astype(np.int64), nva=sets["val"]["node"][va_idx].astype(np.int64),
                eval_frac=eval_frac)


class Standardiser:
    """Train-set mean/std per numeric column; NaN -> 0 after scaling plus a missing indicator for
    every column that has gaps in training. Categorical columns are passed through as integer ids."""

    def __init__(self, X: np.ndarray, names: list[str]):
        self.names = names
        self.cat_idx = [names.index(c) for c in CATEGORICAL]
        self.num_idx = np.asarray([i for i in range(len(names)) if i not in self.cat_idx])
        num = X[:, self.num_idx].astype(np.float64)
        self.mean = np.nanmean(num, axis=0); self.std = np.nanstd(num, axis=0) + 1e-6
        self.mean = np.where(np.isfinite(self.mean), self.mean, 0.0)
        self.std = np.where(np.isfinite(self.std) & (self.std > 0), self.std, 1.0)
        self.miss_idx = np.flatnonzero(np.isnan(num).any(axis=0))        # relative to num_idx
        self.n_in = len(self.num_idx) + len(self.miss_idx)

    def transform(self, X: np.ndarray):
        num = X[:, self.num_idx].astype(np.float32)
        miss = np.isnan(num[:, self.miss_idx]).astype(np.float32)
        z = (num - self.mean.astype(np.float32)) / self.std.astype(np.float32)
        z = np.where(np.isnan(z), 0.0, z)
        z = np.clip(z, -8, 8)
        cats = X[:, self.cat_idx].astype(np.int64)
        return np.concatenate([z, miss], axis=1), cats


def graph_tables(n_nodes: int, hops: int, k1: int = 32, k2: int = 48):
    """Padded neighbour tables of the symmetrically normalised stop graph, A_hat = D^-1/2 (A + I) D^-1/2,
    for one hop and (A_hat^2) two hops: index [n_nodes, K] and weight [n_nodes, K], zero-padded, the
    K largest weights kept per row. Gathers on these run on any device, unlike sparse matmul."""
    import scipy.sparse as sp
    A = L.neighbour_matrix(n_nodes).astype(np.float64)
    A = A + sp.identity(n_nodes, format="csr")
    d = np.asarray(A.sum(1)).ravel()
    Dh = sp.diags(1.0 / np.sqrt(d))
    A1 = (Dh @ A @ Dh).tocsr()
    mats = [A1] if hops == 1 else [A1, (A1 @ A1).tocsr()]
    tables = []
    for M, K in zip(mats, (k1, k2)):
        idx = np.zeros((n_nodes, K), np.int64); w = np.zeros((n_nodes, K), np.float32)
        for i in range(n_nodes):
            lo, hi = M.indptr[i], M.indptr[i + 1]
            cols, vals = M.indices[lo:hi], M.data[lo:hi]
            if len(vals) > K:
                top = np.argpartition(-vals, K)[:K]; cols, vals = cols[top], vals[top]
            idx[i, :len(cols)] = cols; w[i, :len(vals)] = vals
        tables.append((idx, w))
    return tables


def build_model(n_in: int, n_routes: int, width: int, dropout: float, n_nodes: int = 0, node_emb: int = 0,
                graph: list | None = None):
    import torch
    from torch import nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb_route = nn.Embedding(n_routes + 1, 12)
            self.emb_hband = nn.Embedding(8, 3)
            self.emb_dow = nn.Embedding(8, 3)
            d = n_in + 12 + 3 + 3
            self.node_emb = nn.Embedding(n_nodes, node_emb) if node_emb else None
            self.hops = []
            if node_emb and graph:
                for h, (idx, w) in enumerate(graph):
                    self.register_buffer(f"nb_idx{h}", torch.from_numpy(idx))
                    self.register_buffer(f"nb_w{h}", torch.from_numpy(w))
                    self.hops.append(h)
            if node_emb:
                d += node_emb * (1 + len(self.hops))
                self.emb_drop = nn.Dropout(dropout)
            self.body = nn.Sequential(nn.Linear(d, width), nn.GELU(), nn.Dropout(dropout),
                                      nn.Linear(width, width), nn.GELU(), nn.Dropout(dropout),
                                      nn.Linear(width, width // 2), nn.GELU(),
                                      nn.Linear(width // 2, 3))

        def forward(self, x, cats, nodes=None):
            parts = [x, self.emb_route(cats[:, 0].clamp(0, n_routes)), self.emb_hband(cats[:, 1].clamp(0, 7)),
                     self.emb_dow(cats[:, 2].clamp(0, 7))]
            if self.node_emb is not None:
                parts.append(self.emb_drop(self.node_emb(nodes)))
                for h in self.hops:                              # graph-propagated stop embedding, h+1 hops
                    idx = getattr(self, f"nb_idx{h}")[nodes]      # [B, K]
                    w = getattr(self, f"nb_w{h}")[nodes]          # [B, K]
                    parts.append(self.emb_drop((self.node_emb(idx) * w.unsqueeze(-1)).sum(1)))
            e = torch.cat(parts, dim=1)
            o = self.body(e)
            q10 = o[:, 0]
            q50 = q10 + torch.nn.functional.softplus(o[:, 1])
            q90 = q50 + torch.nn.functional.softplus(o[:, 2])
            return torch.stack([q10, q50, q90], dim=1)

    net = Net()
    with torch.no_grad():                      # start with a sensible spread: q10 = -150 s, q50 = q10 + 150, q90 = q50 + 150
        last = net.body[-1]
        last.bias[:] = torch.tensor([-150.0, 150.0, 150.0])
    return net


def pinball_loss(pred, y):
    import torch
    losses = []
    for j, a in enumerate(M.ALPHAS):
        d = y - pred[:, j]
        losses.append(torch.maximum(a * d, (a - 1) * d).mean())
    return sum(losses)


def predict(model, std, X: np.ndarray, device, nodes=None, batch: int = 262_144) -> tuple[np.ndarray, ...]:
    import torch
    out = np.empty((len(X), 3), np.float32)
    model.eval()
    with torch.no_grad():
        for i in range(0, len(X), batch):
            z, cats = std.transform(X[i:i + batch])
            nb = None if nodes is None else torch.from_numpy(np.asarray(nodes[i:i + batch], np.int64)).to(device)
            p = model(torch.from_numpy(z).to(device), torch.from_numpy(cats).to(device), nb)
            out[i:i + batch] = p.float().cpu().numpy()
    return out[:, 0], out[:, 1], out[:, 2]


def main(a) -> None:
    import torch
    t0 = time.time()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    device = torch.device("mps" if torch.backends.mps.is_available() and not a.cpu else "cpu")
    print(f"device {device}", flush=True)
    P = prepare(a.train_cap, a.sample_frac, a.neighbours, a.eval_frac)
    names, days = P["names"], P["days"]
    std = Standardiser(P["Xtr"], names)
    print(f"inputs: {len(std.num_idx)} numeric + {len(std.miss_idx)} missing indicators + 3 categorical "
          f"({P['Xtr'].shape[0]:,} training rows, {len(P['yva']):,} validation rows)", flush=True)
    graph = graph_tables(P["n_nodes"], a.graph_hops) if (a.node_emb and a.graph_hops) else None
    if graph:
        print("graph tables: " + ", ".join(f"{h + 1}-hop K={g[0].shape[1]} (mean nonzero {float((g[1] > 0).sum(1).mean()):.1f})"
                                          for h, g in enumerate(graph)), flush=True)
    model = build_model(std.n_in, P["n_routes"], a.width, a.dropout, P["n_nodes"], a.node_emb, graph).to(device)
    use_nodes = bool(a.node_emb)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=1)
    Xtr, ytr, Xva, yva = P["Xtr"], P["ytr"], P["Xva"], P["yva"]
    ntr, nva = (P["ntr"], P["nva"]) if use_nodes else (None, None)
    n = len(ytr); order = np.arange(n)
    best, best_state, bad, history = float("inf"), None, 0, []
    RESULTS.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, a.epochs + 1):
        model.train(); t1 = time.time(); np.random.shuffle(order); tot = 0.0; nb = 0
        for i in range(0, n, a.batch):
            idx = order[i:i + a.batch]
            z, cats = std.transform(Xtr[idx])
            xb = torch.from_numpy(z).to(device); cb = torch.from_numpy(cats).to(device)
            yb = torch.from_numpy(ytr[idx]).to(device)
            nodes_b = torch.from_numpy(ntr[idx]).to(device) if use_nodes else None
            opt.zero_grad(set_to_none=True)
            loss = pinball_loss(model(xb, cb, nodes_b), yb)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
            tot += loss.detach().item() * len(idx); nb += len(idx)
        q10, q50, q90 = predict(model, std, Xva, device, nva)
        val = sum(M.pinball(yva, q, al) for q, al in zip((q10, q50, q90), M.ALPHAS))
        val50 = M.pinball(yva, q50, 0.5)
        sched.step(val)
        history.append({"epoch": epoch, "train_loss": tot / nb, "val_pinball_sum": float(val), "val_pin50": float(val50),
                        "lr": opt.param_groups[0]["lr"], "seconds": time.time() - t1})
        improved = val < best - 1e-3
        print(f"  epoch {epoch:2d}  train {tot / nb:7.3f}  val sum {val:7.3f}  val pin.5 {val50:6.2f}  "
              f"lr {opt.param_groups[0]['lr']:.1e}  ({time.time() - t1:.0f}s){'  *' if improved else ''}", flush=True)
        if improved:
            best, bad = val, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= a.patience:
                break
    model.load_state_dict(best_state)
    best_epoch = min(history, key=lambda h: h["val_pinball_sum"])["epoch"]
    torch.save({"state_dict": best_state, "names": names, "mean": std.mean, "std": std.std,
                "miss_idx": std.miss_idx, "width": a.width, "dropout": a.dropout,
                "node_emb": a.node_emb, "graph_hops": a.graph_hops}, RESULTS / f"{a.tag}.pt")
    print(f"best epoch {best_epoch} (val sum {best:.3f}); frozen ({time.time() - t0:.0f}s)", flush=True)

    bundle = A.begin(RESULTS, a.tag, "mlp", days, [f"{a.tag}.pt"],
                     {"node_ids": [nd["stop_id"] for nd in P["nodes"]], "route_ids": P["routes"],
                      "strata": P["strata"], "node_mean": P["node_mean"], "node_std": P["node_std"],
                      "route_mean": P["route_mean"], "density": P["density"]},
                     {"features": names, "neighbours": a.neighbours, "trip_features": P["flags"].get("trip"),
                      "kinfeat": P["flags"].get("kinfeat"), "weather": P["flags"].get("weather"),
                      "width": a.width, "dropout": a.dropout, "lr": a.lr, "batch": a.batch,
                      "node_emb": a.node_emb, "graph_hops": a.graph_hops, "seed": a.seed,
                      "best_epoch": best_epoch, "history": history, "sample_frac": a.sample_frac,
                      "implementation_sha256": A.file_digest(Path(__file__))},
                     P["sets"]["train"], P["sets"]["val"])
    del Xtr, ytr, Xva, yva, ntr, nva

    def quantiles(d, caches=None):
        x, current = P["features"](d, caches)
        if current != names:
            raise ValueError("Held-out features differ from the frozen schema")
        q10, q50, q90 = predict(model, std, x, device, d["node"] if use_nodes else None)
        return q10, np.maximum(q50, q10), np.maximum(q90, np.maximum(q50, q10))

    def maybe_thin(d):
        """Smoke runs only (never for a reported result): thin the rows and their per-sample caches together."""
        if a.eval_frac < 1.0:
            keep = np.random.default_rng(5).random(len(d["y"])) < a.eval_frac
            caches = D.thinned_caches(d, keep, P["n_nodes"], P["n_routes"])
            return D.thin_rows(d, keep), caches
        return d, None

    cal, cal_caches = maybe_thin(D.load_days(days["cal"]))
    cq10, cq50, cq90 = quantiles(cal, cal_caches)
    d_lo, d_hi = M.conformal_widths(cal["y"], cq10, cq90)
    if a.eval_frac >= 1.0:
        A.save_predictions(RESULTS, bundle, "cal", cal, (cq10, cq50, cq90))
    print(f"calibration: {len(cal['y']):,} samples, shifts {d_lo:.3f}/{d_hi:.3f}s", flush=True)
    del cal, cq10, cq50, cq90
    te, te_caches = maybe_thin(D.load_days(days["test"]))
    q10, q50, q90 = quantiles(te, te_caches)
    hb_names = [b[2] for b in D.H_BANDS]
    st = P["strata"][te["node"]]
    label = ("MLP on the LightGBM matrix" + (" + graph-neighbour columns" if a.neighbours else "")
             + (f" + stop embedding {a.node_emb}" if a.node_emb else "") + (f" propagated {a.graph_hops} hops" if a.node_emb and a.graph_hops else ""))
    r_raw = M.report(label, te["y"], q10, q50, q90, st, te["hband"], hb_names, te["day"], days["test"])
    c10, c50, c90, cinfo = M.apply_conformal(q10, q50, q90, d_lo, d_hi)
    r_cqr = M.report(label + " + CQR", te["y"], c10, c50, c90, st, te["hband"], hb_names, te["day"], days["test"])
    r_cqr["conformal_shift_s"] = {"q10_down": d_lo, "q90_up": d_hi}
    (RESULTS / f"{a.tag}.json").write_text(json.dumps(
        {"mlp": r_raw, "mlp_cqr": r_cqr, "strata": P["sinfo"], "days": days, "features": names,
         "neighbours": a.neighbours, "sample_frac": a.sample_frac, "train_cap": a.train_cap,
         "node_emb": a.node_emb, "graph_hops": a.graph_hops, "seed": a.seed,
         "best_epoch": best_epoch, "history": history, "eval_frac": a.eval_frac,
         "artifact_version": A.VERSION, "run_id": bundle["run_id"], "feature_version": D.FEATURE_VERSION},
        indent=1))
    M.print_report(r_raw); M.print_report(r_cqr)
    if a.eval_frac >= 1.0:
        A.save_predictions(RESULTS, bundle, "test", te, (q10, q50, q90), q10_cqr=c10, q50_cqr=c50, q90_cqr=c90)
        A.finish(RESULTS, bundle)
    print(f"done ({time.time() - t0:.0f}s) -> {RESULTS / (a.tag + '.json')}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--train-cap", type=int, default=6_000_000)
    ap.add_argument("--sample-frac", type=float, default=1.0)
    ap.add_argument("--neighbours", action="store_true")
    ap.add_argument("--tag", default="mlp_tab")
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--batch", type=int, default=16384)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--node-emb", type=int, default=0, help="learned vector per stop (0 = off)")
    ap.add_argument("--graph-hops", type=int, default=0, choices=(0, 1, 2),
                    help="also feed the stop vector propagated over the normalised stop graph (needs --node-emb)")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--eval-frac", type=float, default=1.0, help="smoke runs only: thin cal/test rows; no artifact is saved")
    main(ap.parse_args())

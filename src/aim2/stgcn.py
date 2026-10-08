"""
aim2/stgcn.py - the primary Aim 2 model: a Spatio-Temporal Graph Convolutional
Network (Yu et al. 2018) with the single adjacency replaced by the three
relations of aim2/graph.py and a per-sample quantile head.

    python aim2/stgcn.py [--epochs 6] [--P 12] [--channels 32] [--device cpu]

Input, per five-minute bin and stop node: mean published delay and count of
raw feed revisions issued in that bin, mean horizon, availability masks, plus static node
channels (training-period mean/std residual, density) and time-of-day
channels. Two ST-Conv blocks (temporal gated conv -> multi-relational graph
conv -> temporal gated conv) over the last P bins give one embedding per
node; the head combines it with the same per-sample features the LightGBM
control sees (horizon, operator delay, timetable deviation, sequence, time)
and emits q10 / q50 / q90 trained with pinball loss on every sample issued
in the *next* bin. History is built independently of realised labels by
history.py, including visits without reconstructed arrivals. Both models
predict from the same observed feed history; only the
graph model can look sideways.

Ablation switch: --no-graph zeroes the neighbour relations (self only), the
cleanest test of whether spatial structure is doing anything.

--path (v8) adds a PATH head: the graph the bus actually traverses. For each
of the trip's last four confirmed upstream stops (tripfeat v3) a token is
formed from that stop's current spatio-temporal embedding and this trip's
schedule deviation, age and stop-gap there; additive attention queried by
the target-stop embedding and the sample features pools them. Neighbourhood
averaging delivers "the stops around here"; the path head delivers "this
bus, where it has just been" (ConSTGAT / Google Maps ETA style route graphs).

Convergence runs, 23-26 Sep 2026 (results/causal-v8/independent-cal-v2/, AIM2_SPLIT=v2: 24 training
days, four term-time weekdays held out, 17.6M revisions, single seed). Trained until validation
settled (plateau schedule, patience 5, 2,000 windows an epoch): no graph best at epoch 23 of 28,
graph + path at epoch 30 of 35. Test pinball .5, revision-weighted: no graph 66.8, graph + path
66.8, LightGBM 63.2; pair-weighted 56.0, 55.8, 52.8. By density the graph is 1.2% worse at sparse
stops and level elsewhere; by horizon it is 2% better under 15 minutes and 1.6% worse beyond 30. So
the v1 finding holds with three times the data and full convergence: the graph adds nothing overall,
does not favour sparse stops, and LightGBM keeps a 5-6% lead. Full tables: compare_split.py.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from aim2 import data as D                     # noqa: E402
from aim2 import metrics as M                  # noqa: E402
from aim2 import artifacts as A                # noqa: E402
from aim2.dataset import OUT_DIR               # noqa: E402
from aim2.lgbm import target_encoding          # noqa: E402
from aim2 import kinfeat as K, weather as W    # noqa: E402

RESULTS = OUT_DIR / "results" / "causal-v8" / D.SPLIT_VERSION / A.VERSION
MASK_CH = 3          # index of the activity-mask channel in input_grid()
ADAPTIVE_RANK = 10   # Graph WaveNet's E1 E2^T, kept low-rank: never materialised as N x N
Y_SCALE = 100.0
ALPHAS = torch.tensor(M.ALPHAS)


# --------------------------------------------------------------------- graph

def normalised_adjacency(n: int, pairs: np.ndarray, self_loop: bool) -> torch.Tensor:
    """D^-1/2 (A [+ I]) D^-1/2 as a sparse CSR tensor."""
    if len(pairs):
        r = np.concatenate([pairs[:, 0], pairs[:, 1]]); c = np.concatenate([pairs[:, 1], pairs[:, 0]])
    else:
        r = c = np.zeros(0, np.int64)
    if self_loop:
        r = np.concatenate([r, np.arange(n)]); c = np.concatenate([c, np.arange(n)])
    v = np.ones(len(r), np.float32)
    deg = np.bincount(r, weights=v, minlength=n).astype(np.float32)
    with np.errstate(divide="ignore"):
        dinv = np.where(deg > 0, deg ** -0.5, 0.0)
    v = v * dinv[r] * dinv[c]
    idx = torch.tensor(np.vstack([r, c]), dtype=torch.long)
    return torch.sparse_coo_tensor(idx, torch.tensor(v), (n, n)).coalesce().to_sparse_csr()


def transition_matrix(n: int, directed: np.ndarray, reverse: bool) -> torch.Tensor:
    """Row-normalised P[receiver, source] over directed edges source -> receiver
    (reverse=True flips them), as a COO tensor. P @ X aggregates the sources."""
    e = np.asarray(directed, np.int64).reshape(-1, 2)
    src, dst = (e[:, 1], e[:, 0]) if reverse else (e[:, 0], e[:, 1])
    deg = np.bincount(dst, minlength=n).astype(np.float32)
    v = (1.0 / np.maximum(deg[dst], 1)).astype(np.float32)
    idx = torch.tensor(np.vstack([dst, src]), dtype=torch.long)
    return torch.sparse_coo_tensor(idx, torch.tensor(v), (n, n)).coalesce()


def build_adjacencies(n, adj, no_graph=False, k_hops=2, device="cpu"):
    """Single relation contract for fitting and checkpoint reconstruction.

    Zero hops or absent directed edges preserve the historical undirected
    route fallback. No-graph is self only. Relation order is checkpoint state.
    """
    if k_hops < 0:
        raise ValueError("k_hops must be nonnegative")
    names = ["self"]
    adjs = [normalised_adjacency(n, np.empty((0, 2), np.int32), True)]
    if not no_graph:
        if "route_directed" in adj and k_hops > 0:
            for name, reverse in (("route_up", False), ("route_down", True)):
                transition = transition_matrix(n, adj["route_directed"], reverse)
                power = transition
                for k in range(1, k_hops + 1):
                    names.append(f"{name}{k}"); adjs.append(power.to_sparse_csr())
                    if k < k_hops:
                        power = torch.sparse.mm(power, transition).coalesce()
        else:
            names.append("route"); adjs.append(normalised_adjacency(n, adj["route"], False))
        for name in ("spatial", "transfer"):
            names.append(name); adjs.append(normalised_adjacency(n, adj[name], False))
    return names, [matrix.to(device) for matrix in adjs]


# --------------------------------------------------------------------- model

class TemporalConv(nn.Module):
    """Gated 1-D convolution along time on [B, C, T, N] (GLU), 'valid' padding."""
    def __init__(self, c_in, c_out, kt=3):
        super().__init__()
        self.conv = nn.Conv2d(c_in, 2 * c_out, (kt, 1))
        self.res = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()
        self.kt = kt

    def forward(self, x):
        res = self.res(x)[:, :, self.kt - 1:, :]
        p, q = self.conv(x).chunk(2, dim=1)
        return (p + res) * torch.sigmoid(q)


class MultiRelGraphConv(nn.Module):
    """sum_r A_r X W_r over the relations, MASK-AWARE for neighbour relations:

        out_i = ( sum_j A_ij m_j x_j ) / ( sum_j A_ij m_j + eps )

    A stop sees a bus every few minutes to half an hour, so in any five-minute
    bin most neighbours are inactive (zero vectors). Plain averaging dilutes
    the few active neighbours into noise - road sensors in the STGCN papers
    never have this problem. `masked[r]` says whether relation r is
    normalised by active-neighbour mass (False for the self relation).

    Optional low-rank adaptive relation (Graph WaveNet's E1 E2^T): computed
    as E1 (E2^T (m * x)) so the N x N matrix is never formed; normalised by
    |E1| (|E2|^T m). The learned factors are saved with the checkpoint.
    """
    def __init__(self, c_in, c_out, adjs: list[torch.Tensor], masked=None, adaptive=False,
                 n_nodes=None, rank=ADAPTIVE_RANK):
        super().__init__()
        self.adjs = adjs
        self.masked = list(masked) if masked is not None else [False] * len(adjs)
        self.W = nn.ModuleList([nn.Linear(c_in, c_out, bias=False) for _ in adjs])
        self.b = nn.Parameter(torch.zeros(c_out))
        self.adaptive = bool(adaptive)
        if self.adaptive:
            self.E1 = nn.Parameter(torch.randn(n_nodes, rank) * 0.1)
            self.E2 = nn.Parameter(torch.randn(n_nodes, rank) * 0.1)
            self.W_adp = nn.Linear(c_in, c_out, bias=False)

    def forward(self, x, mask=None):             # x: [B, C, T, N]; mask: [B, T, N] or None
        B, C, T, N = x.shape
        xs = x.permute(3, 0, 2, 1).reshape(N, B * T, C)             # [N, B*T, C]
        if mask is None:
            m = torch.ones(N, B * T, dtype=x.dtype, device=x.device)
        else:
            m = mask.permute(2, 0, 1).reshape(N, B * T).to(x.dtype)
        xm = (xs * m.unsqueeze(-1)).reshape(N, B * T * C)          # inactive nodes contribute nothing
        flat = xs.reshape(N, B * T * C)
        out = 0
        for A, W, use_mask in zip(self.adjs, self.W, self.masked):
            if use_mask:
                num = torch.sparse.mm(A, xm).reshape(N, B * T, C)
                den = torch.sparse.mm(A, m).reshape(N, B * T, 1)
                ax = (num / (den + 1e-3)).reshape(N, B, T, C)
            else:
                ax = torch.sparse.mm(A, flat).reshape(N, B, T, C)
            out = out + W(ax)
        if self.adaptive:
            z = self.E2.t() @ xm                                    # [rank, B*T*C]
            num = (self.E1 @ z).reshape(N, B * T, C)
            den = (self.E1.abs() @ (self.E2.abs().t() @ m)).reshape(N, B * T, 1)
            out = out + self.W_adp((num / (den + 1.0)).reshape(N, B, T, C))
        out = out + self.b
        return F.relu(out.permute(1, 3, 2, 0))                     # [B, C', T, N]


class STBlock(nn.Module):
    """Temporal gated conv -> graph conv -> temporal gated conv. With
    c_mid < c this is the paper's 64-16-64 bottleneck: the graph convolution
    works in a narrow space, which regularises it and cuts its cost."""
    def __init__(self, c_in, c, adjs, masked=None, adaptive=False, n_nodes=None, c_mid=None):
        super().__init__()
        c_mid = c_mid or c
        self.t1 = TemporalConv(c_in, c)
        self.g = MultiRelGraphConv(c, c_mid, adjs, masked, adaptive, n_nodes)
        self.t2 = TemporalConv(c_mid, c)
        self.ln = nn.LayerNorm(c)

    def forward(self, x, mask=None):
        h = self.t1(x)
        if mask is not None:                     # 'valid' temporal conv shrank T: keep the latest steps
            mask = mask[:, -h.shape[2]:, :]
        x = self.t2(self.g(h, mask))
        return self.ln(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class STGCN(nn.Module):
    def __init__(self, c_in, c, adjs, n_sample_feats, n_routes, route_dim=8,
                 masked=None, adaptive=False, n_nodes=None, bottleneck=0,
                 path=False, path_k=4, path_dim=32):
        super().__init__()
        self.b1 = STBlock(c_in, c, adjs, masked, adaptive, n_nodes, bottleneck or None)
        self.b2 = STBlock(c, c, adjs, masked, adaptive, n_nodes, bottleneck or None)
        # route identity: the control's second-strongest feature; without it
        # the graph model was being compared with one hand tied (round 1)
        self.route_emb = nn.Embedding(n_routes, route_dim)
        self.path, self.path_k = bool(path), int(path_k)
        base = c + route_dim + n_sample_feats
        if self.path:
            # v8 path head: token per upstream stop = [its ST embedding now, this trip's
            # deviation / log-age / stop-gap there]; additive attention with a query from
            # the target embedding + sample features; absent stops are masked out and a
            # sample with no confirmed upstream stop gets a zero context + flag.
            self.path_tok = nn.Linear(c + 3, path_dim)
            self.path_q = nn.Linear(base, path_dim)
            self.path_att = nn.Linear(path_dim, 1)
            base += path_dim + 1
        self.head = nn.Sequential(nn.Linear(base, 96), nn.ReLU(), nn.Linear(96, 3))

    def embed(self, x, mask=None):               # x: [B, C_in, P, N] -> [B, N, c]
        if mask is None:
            mask = x[:, MASK_CH]                 # activity mask channel of the input grid
        h = self.b2(self.b1(x, mask), mask)      # [B, c, P-8, N]
        return h[:, :, -1, :].permute(0, 2, 1)

    def path_context(self, emb, win_of_sample, base, path_nodes, path_feats):
        valid = path_nodes >= 0                                                      # [S, K]
        u = emb[win_of_sample[:, None].expand_as(path_nodes), path_nodes.clamp(min=0)]   # [S, K, c]
        tok = torch.tanh(self.path_tok(torch.cat([u, path_feats], dim=-1)))         # [S, K, d]
        q = torch.tanh(self.path_q(base))                                            # [S, d]
        score = self.path_att(tok * q[:, None, :]).squeeze(-1).masked_fill(~valid, -1e4)
        alpha = torch.softmax(score, dim=-1) * valid.to(tok.dtype)                   # all-absent row -> 0
        ctx = (alpha.unsqueeze(-1) * tok).sum(1)                                     # [S, d]
        return torch.cat([ctx, valid.any(1, keepdim=True).to(tok.dtype)], dim=1)

    def forward(self, x, win_of_sample, node_of_sample, sample_feats, route_of_sample,
                path_nodes=None, path_feats=None, mask=None):
        emb = self.embed(x, mask)                                       # [B, N, c]
        e = emb[win_of_sample, node_of_sample]                          # [S, c]
        r = self.route_emb(route_of_sample)                             # [S, route_dim]
        base = torch.cat([e, r, sample_feats], dim=1)
        if self.path:
            if path_nodes is None or path_feats is None:
                raise ValueError("The path head needs path_nodes and path_feats (tripfeat v3)")
            base = torch.cat([base, self.path_context(emb, win_of_sample, base, path_nodes, path_feats)], dim=1)
        return self.head(base)                                          # [S, 3]


def pinball(pred, y):
    d = y[:, None] - pred
    return torch.mean(torch.maximum(ALPHAS * d, (ALPHAS - 1) * d))


# ------------------------------------------------------------------ features

def input_grid(d: dict, g: dict, node_static: np.ndarray) -> np.ndarray:
    """[day, T, N, C_in] float32."""
    n_days, T, N = g["count"].shape
    mask = (g["count"] > 0).astype(np.float32)
    has_delay = (g["delay_count"] > 0).astype(np.float32)
    has_obs = (g["obs_count"] > 0).astype(np.float32)
    has_rev = (g["rev_count"] > 0).astype(np.float32)
    # bins since this stop was last active (capped at 12 = one hour), 1.0 if never
    idx = np.arange(T, dtype=np.float32)[None, :, None]
    last = np.where(mask > 0, idx, -np.inf)
    last = np.maximum.accumulate(last, axis=1)
    tsince = np.where(np.isfinite(last), np.minimum(idx - last, 12.0) / 12.0, 1.0).astype(np.float32)
    ch = [g["delay_mean"] / Y_SCALE, np.log1p(g["count"]),
          g["hmean"] / 600.0 * mask, mask, has_delay,
          # Causally confirmed schedule deviation available by the bin's end.
          g["obs_delay_mean"] / Y_SCALE * has_obs, np.log1p(g["obs_count"]), has_obs,
          # v5: how predictions at this stop are being revised (Aim 1 as a node signal)
          g["rev_step_mean"] / Y_SCALE * has_rev, g["rev_abs_mean"] / Y_SCALE * has_rev,
          np.log1p(g["rev_count"]), has_rev, tsince]
    x = np.stack(ch, axis=-1)                                           # [day, T, N, 13]
    static = np.broadcast_to(node_static, (n_days, T, N, node_static.shape[1]))
    t = np.arange(T) * D.BIN_S
    tod = np.stack([np.sin(2 * np.pi * t / 86400), np.cos(2 * np.pi * t / 86400)], -1)   # [T, 2]
    tod = np.broadcast_to(tod[None, :, None, :], (n_days, T, N, 2))
    wk = np.asarray([1.0 if __import__("datetime").date.fromisoformat(dd).weekday() >= 5 else 0.0
                     for dd in d["days"]], np.float32)
    wk = np.broadcast_to(wk[:, None, None, None], (n_days, T, N, 1))
    return np.concatenate([x, static, tod, wk], axis=-1).astype(np.float32)


# v8 kinfeat/weather scaling for the neural head: (divisor, clip); every column gets a
# presence mask so an unknown value (NaN -> 0) is distinguishable from a real zero
KIN_SCALE = {"veh_seen": (1, 1), "fix_age_s": (600, 3), "dist_rem_m": (10000, 3), "stops_rem": (50, 3), "speed_mps": (35, 1),
             "at_stop": (1, 1), "kin_eta_gap_s": (3600, 1), "chain_known": (1, 1), "prev_dev_s": (100, 36), "prev_done": (1, 1),
             "prev_stops_rem": (50, 3), "layover_s": (3600, 3), "chain_slack_s": (3600, 3), "alerts_2h": (5, 3),
             "alert_noservice_2h": (5, 3), "alert_reduced_2h": (5, 3), "alert_delay_2h": (5, 3), "cancel_today": (10, 3),
             "route_dropout_30m": (1, 1), "replacement_share_today": (1, 1), "rail_alert_2h": (5, 3), "rail_closure_day": (1, 1)}
WX_SCALE = {"rain_1h_mm": (10, 3), "rain_3h_mm": (20, 3), "temp_c": (40, 1)}


def sample_feats(d: dict, tf: dict | None = None, kf: dict | None = None, wx: dict | None = None) -> np.ndarray:
    delay = np.where(d["delay"] == -99999, 0.0, d["delay"]).astype(np.float32)
    has_delay = (d["delay"] != -99999).astype(np.float32)
    hb = np.eye(4, dtype=np.float32)[d["hband"]]
    sod = d["sod"].astype(np.float32)
    cols = [d["h"] / 600.0, hb, delay / Y_SCALE, has_delay, d["sched_dev"] / Y_SCALE,
            d["seq"] / 50.0, np.sin(2 * np.pi * sod / 86400), np.cos(2 * np.pi * sod / 86400),
            (d["dow"] >= 5).astype(np.float32)]
    if tf is not None:
        # the same causal per-trip features the control gets (aim2/tripfeat.py)
        def f(k, scale=1.0):
            v = tf[k].astype(np.float32); m = np.isfinite(v)
            return np.where(m, v / scale, 0.0).astype(np.float32), m.astype(np.float32)
        up, up_m = f("up_minus_delay", Y_SCALE); updev, _ = f("up_dev", Y_SCALE)
        upage, _ = f("up_age"); upgap, _ = f("up_gap")
        rn, _ = f("rev_n"); rd, _ = f("rev_drift", Y_SCALE); rm, _ = f("rev_maxstep", Y_SCALE); ra, _ = f("rev_age")
        hr, hr_m = f("hw_ratio")
        cols += [up, updev, np.log1p(np.maximum(upage, 0)) / 10.0, upgap / 10.0, up_m,
                 rn / 5.0, rd, rm, np.log1p(np.maximum(ra, 0)) / 10.0,
                 np.clip(hr, 0, 3), hr_m]
        if "up_op_err" in tf:                 # tripfeat v2
            oe, oe_m = f("up_op_err", Y_SCALE); ol, ol_m = f("up_op_err_last", Y_SCALE)
            gb, gb_m = f("gap_behind", 600.0); ga, ga_m = f("gap_ahead", 600.0)
            rp, _ = f("route_pos"); nr, _ = f("n_routes_stop"); st, _ = f("stop_is_station")
            cols += [oe, oe_m, ol, ol_m, np.clip(gb, 0, 3), gb_m, np.clip(ga, 0, 3), ga_m,
                     rp, np.log1p(nr) / 3.0, st]
        if "path_dev2" in tf:                 # tripfeat v3: 2nd..4th upstream confirmations as scalars (both models)
            for k in range(2, D.PATH_K + 1):
                pd_, pm = f(f"path_dev{k}", Y_SCALE); pa, _ = f(f"path_age{k}"); pg, _ = f(f"path_gap{k}")
                cols += [pd_, np.log1p(np.maximum(pa, 0)) / 10.0, pg / 10.0, pm]
    for src, scale in ((kf, KIN_SCALE), (wx, WX_SCALE)):
        if src is None:
            continue
        for k, (div, clip) in scale.items():          # v8: fixed column order = the scale dict
            v = src[k].astype(np.float32); m = np.isfinite(v)
            cols += [np.where(m, np.clip(v / div, -clip, clip), 0.0).astype(np.float32), m.astype(np.float32)]
    return np.column_stack(cols).astype(np.float32)


def path_tensors(d: dict, tf: dict | None, k: int = D.PATH_K):
    """Path-head inputs, row-aligned with `d`: [S, K] int16 node index of the trip's
    K most recent confirmed upstream stops (closest first; -1 = none) and [S, K, 3]
    fp16 token scalars (deviation there / 100, log1p(age s) / 10, stops between / 10)."""
    S = len(d["y"])
    if tf is None or "path_node1" not in tf:
        return torch.full((S, k), -1, dtype=torch.int16), torch.zeros((S, k, 3), dtype=torch.float16)
    nodes = np.stack([tf[f"path_node{j}"] for j in range(1, k + 1)], 1)
    valid = np.isfinite(nodes)
    dev = np.stack([tf["up_dev"]] + [tf[f"path_dev{j}"] for j in range(2, k + 1)], 1)
    age = np.stack([tf["up_age"]] + [tf[f"path_age{j}"] for j in range(2, k + 1)], 1)
    gap = np.stack([tf["up_gap"]] + [tf[f"path_gap{j}"] for j in range(2, k + 1)], 1)
    fin = lambda a: np.where(np.isfinite(a), a, 0.0)
    dev = np.clip(fin(dev), -3600.0, 3600.0)            # cross-day schedule artefacts (|dev| ~ 86,400 s) must not saturate the tokens
    feats = np.stack([dev / Y_SCALE, np.log1p(np.maximum(fin(age), 0)) / 10.0, fin(gap) / 10.0], -1)
    feats[~valid] = 0.0
    return (torch.from_numpy(np.where(valid, nodes, -1).astype(np.int16)),
            torch.from_numpy(feats.astype(np.float16)))


def windows(d: dict, T: int, P: int):
    """Sample offsets per (day, target bin): sorted index + start/end per key."""
    key = d["day"].astype(np.int64) * T + np.clip(d["bin"], 0, T - 1)
    order = np.argsort(key, kind="stable")
    uniq, start = np.unique(key[order], return_index=True)
    end = np.append(start[1:], len(order))
    wins = [(int(k // T), int(k % T), int(s), int(e)) for k, s, e in zip(uniq, start, end)
            if (k % T) >= P]                     # target bin t+1 needs P bins before it
    return order, wins


# ------------------------------------------------------------------ training

def run(args) -> None:
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    t0 = time.time()
    RESULTS.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)
    nodes = json.loads((OUT_DIR / "nodes.json").read_text()); N = len(nodes)
    routes = json.loads((OUT_DIR / "routes.json").read_text()); n_routes = len(routes)
    with np.load(OUT_DIR / "adjacency.npz") as z:
        adj = {k: z[k] for k in z.files}
    trip_flag = {"on": False}
    # Relations. Route edges are DIRECTED diffusion (DCRNN / Graph WaveNet):
    # forward = information flowing from upstream stops to this one, backward
    # = from downstream, each with its own weight, K hops each. Shared-road
    # and transfer relations stay symmetric.
    rel_names, adjs = build_adjacencies(N, adj, args.no_graph, getattr(args, "k_hops", 2), dev)
    masked = [name != "self" for name in rel_names]
    adaptive = (not args.no_graph) and bool(getattr(args, "adaptive", True))
    if adaptive:
        rel_names.append(f"adaptive(rank{ADAPTIVE_RANK})")
    print("relations:", rel_names, "| mask-aware neighbour averaging", flush=True)

    days = D.experiment_days()
    sets = {s: D.load_days(days[s]) for s in ("train", "val")}
    pre_caches = {}
    if getattr(args, "sample_frac", 1.0) < 1.0:
        # a seeded random thinning of the TRAINING samples only: with three times the days of the v1
        # split, this keeps an epoch and the resident feature tensors the size the machine can hold,
        # while every day's history grid and every validation, calibration and test sample stay whole.
        # The per-sample caches are read day by day against the full day and thinned with the same mask.
        keep = np.random.default_rng(args.seed + 1).random(len(sets["train"]["y"])) < args.sample_frac
        pre_caches["train"] = D.thinned_caches(sets["train"], keep, N, n_routes)
        sets["train"] = D.thin_rows(sets["train"], keep)
        print(f"training samples thinned to {args.sample_frac:.2f}: {int(keep.sum()):,} of {len(keep):,}", flush=True)
    strata, sinfo = D.density_strata(days["train"], N)
    node_mean, node_std, _, _ = target_encoding(sets["train"], N, n_routes)
    node_static = np.column_stack([node_mean / Y_SCALE, node_std / Y_SCALE,
                                   np.clip(strata, 0, 2) / 2.0]).astype(np.float32)
    P = args.P
    X, feats, orders, wins = {}, {}, {}, {}
    y, node_t, route_t = {}, {}, {}
    path_n, path_f = {}, {}

    norm = {}

    def fit_norm():
        """Per-channel z-score statistics from the TRAINING split only.
        Binary channels (masks, flags) are left untouched so the activity
        mask the graph convolution reads stays 0/1."""
        xt = X["train"]
        sub = xt[:, ::4, ::7, :].float().reshape(-1, xt.shape[-1])
        mu, sd = sub.mean(0), sub.std(0)
        binary = ((sub == 0) | (sub == 1)).all(0)
        mu[binary] = 0.0; sd[binary] = 1.0; sd[sd < 1e-6] = 1.0
        ft = feats["train"]
        fmu, fsd = ft.mean(0), ft.std(0)
        fb = ((ft == 0) | (ft == 1)).all(0)
        fmu[fb] = 0.0; fsd[fb] = 1.0; fsd[fsd < 1e-6] = 1.0
        norm["grid"] = (mu, sd); norm["feat"] = (fmu, fsd)

    def apply_norm(s):
        mu, sd = norm["grid"]
        for d_ in range(X[s].shape[0]):                          # day by day: fp16 store, fp32 maths
            X[s][d_] = ((X[s][d_].float() - mu) / sd).half()
        fmu, fsd = norm["feat"]
        feats[s] = (feats[s] - fmu) / fsd

    def prepare(s):
        if s not in sets:
            sets[s] = D.load_days(days[s])
        g = D.load_history(days[s], N, n_routes)
        X[s] = torch.from_numpy(input_grid(sets[s], g, node_static)).half()   # [day, T, N, C] fp16 store
        if s in pre_caches:
            tf, kf = pre_caches[s]
        else:
            tf = D.load_tripfeat(sets[s], N, n_routes)
            kf = K.load_kinfeat(sets[s])
        trip_flag["on"] = tf is not None
        wx = W.load_weather(sets[s])
        trip_flag["kinfeat"] = kf is not None; trip_flag["weather"] = wx is not None
        feats[s] = torch.from_numpy(sample_feats(sets[s], tf, kf, wx))
        path_n[s], path_f[s] = path_tensors(sets[s], tf)
        orders[s], wins[s] = windows(sets[s], g["T"], P)
        if args.smoke:
            wins[s] = wins[s][:: max(1, len(wins[s]) // 24)][:24]
        if not wins[s]:
            raise ValueError(f"No usable {s} windows for P={P}; no split fallback")
        y[s] = torch.from_numpy(sets[s]["y"] / Y_SCALE)
        node_t[s] = torch.from_numpy(sets[s]["node"].astype(np.int64))
        route_t[s] = torch.from_numpy(sets[s]["route"].astype(np.int64))
        if getattr(args, "standardise", False):
            if s == "train":
                fit_norm()
            apply_norm(s)

    for s in ("train", "val"):
        prepare(s)
    sample_dim = feats["train"].shape[1]
    if feats["val"].shape[1] != sample_dim:
        raise ValueError("Validation features differ from the frozen STGCN schema")
    C_in = X["train"].shape[-1]
    print(f"nodes {N:,}  C_in {C_in}  P {P}  windows train/val "
          f"{len(wins['train'])}/{len(wins['val'])}  ({time.time()-t0:.0f}s)", flush=True)

    model = STGCN(C_in, args.channels, adjs, feats["train"].shape[1], n_routes,
                  masked=masked, adaptive=adaptive, n_nodes=N,
                  bottleneck=getattr(args, "bottleneck", 0),
                  path=bool(getattr(args, "path", False)), path_k=D.PATH_K,
                  path_dim=int(getattr(args, "path_dim", 32))).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    plateau = bool(getattr(args, "plateau", False))
    sched = (torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2, min_lr=args.lr * 0.02) if plateau
             else torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.05))

    def batch(s, ws):
        xs, wos, nos, fs, ys, ros, pns, pfs, idxs = [], [], [], [], [], [], [], [], []
        for i, (d, t, a, b) in enumerate(ws):
            xs.append(X[s][d, t - P:t])                                  # bins t-P .. t-1 -> target bin t
            idx = torch.from_numpy(orders[s][a:b])
            if len(idx) > args.max_samples:
                idx = idx[torch.randperm(len(idx))[:args.max_samples]]
            idxs.append(idx)
            wos.append(torch.full((len(idx),), i, dtype=torch.long)); nos.append(node_t[s][idx])
            fs.append(feats[s][idx]); ys.append(y[s][idx]); ros.append(route_t[s][idx])
            pns.append(path_n[s][idx]); pfs.append(path_f[s][idx])
        x = torch.stack(xs).permute(0, 3, 1, 2).float().to(dev)         # [B, C, P, N]
        return (x, torch.cat(wos).to(dev), torch.cat(nos).to(dev), torch.cat(fs).to(dev),
                torch.cat(ys).to(dev), torch.cat(ros).to(dev),
                torch.cat(pns).long().to(dev), torch.cat(pfs).float().to(dev), idxs)

    def evaluate(s, collect=False):
        was_training = model.training
        model.eval(); tot = n = 0
        pred = np.zeros((len(y[s]), 3), np.float32) if collect else None
        with torch.no_grad():
            for i in range(0, len(wins[s]), args.batch):
                ws = wins[s][i:i + args.batch]
                x, wo, no, f, yy, ro, pn, pf, idxs = batch(s, ws) if not collect else batch_full(s, ws)
                out = model(x, wo, no, f, ro, pn, pf)
                if not collect:
                    tot += pinball(out, yy).item() * len(yy); n += len(yy)
                if collect:
                    pred[torch.cat(idxs).numpy()] = out.cpu().numpy()
        model.train(was_training)
        return tot / max(n, 1), pred

    def batch_full(s, ws):                       # no sample cap at evaluation time
        cap, args.max_samples = args.max_samples, 10 ** 9
        try:
            return batch(s, ws)
        finally:
            args.max_samples = cap

    best, best_state, best_epoch, bad = float("inf"), None, None, 0
    rng = np.random.default_rng(0)
    per_epoch = int(getattr(args, "windows_per_epoch", 0) or 0)
    for ep in range(args.epochs):
        t1 = time.time(); order = rng.permutation(len(wins["train"])); tot = n = 0; skipped = 0
        if per_epoch and per_epoch < len(order):
            order = order[:per_epoch]                 # a fresh random subset of the training windows each epoch
        for i in range(0, len(order), args.batch):
            ws = [wins["train"][j] for j in order[i:i + args.batch]]
            x, wo, no, f, yy, ro, pn, pf, _ = batch("train", ws)
            loss = pinball(model(x, wo, no, f, ro, pn, pf), yy)
            if not torch.isfinite(loss):             # v9: a non-finite batch is skipped, never stepped into the weights
                skipped += 1; opt.zero_grad(); continue
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
            tot += loss.item() * len(yy); n += len(yy)
        va, _ = evaluate("val")
        print(f"epoch {ep+1}: train pinball {tot/max(n,1)*Y_SCALE:.2f}s  val {va*Y_SCALE:.2f}s  "
              f"lr {opt.param_groups[0]['lr']:.2e}  ({time.time()-t1:.0f}s)" + (f"  skipped {skipped} non-finite batches" if skipped else ""), flush=True)
        sched.step(va) if plateau else sched.step()
        if va < best - 1e-4:
            best, bad = va, 0
            best_epoch = ep + 1
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                break
    if best_state is None:
        raise ValueError("No finite validation-selected model; cannot calibrate")
    model.load_state_dict(best_state)
    model.eval()
    model.requires_grad_(False)
    tag = ((args.tag or "stgcn") + ("_nograph" if args.no_graph else "")
           + ("_path" if getattr(args, "path", False) else "") + ("_smoke" if args.smoke else ""))
    torch.save(best_state, RESULTS / f"{tag}.pt")
    bundle = A.begin(RESULTS, tag, "stgcn", days, [f"{tag}.pt"],
                     {"node_ids": [n["stop_id"] for n in nodes], "route_ids": routes,
                      "strata": strata, "node_static": node_static,
                      **{f"graph_{k}": v for k, v in adj.items()}},
                     {"config": dict(vars(args)), "relations": rel_names,
                      "trip_features": trip_flag["on"], "sample_dim": sample_dim,
                      "kinfeat": bool(trip_flag.get("kinfeat")), "weather": bool(trip_flag.get("weather")),
                      "path_head": bool(getattr(args, "path", False)),
                      "c_in": C_in, "best_epoch": best_epoch,
                      "implementation_sha256": A.file_digest(Path(__file__))},
                     sets["train"], sets["val"])

    # Restore/freeze the validation-selected checkpoint BEFORE opening cal.
    # Collect all eligible rows: the training/validation sample cap is not used.
    prepare("cal")
    if feats["cal"].shape[1] != sample_dim:
        raise ValueError("Calibration features differ from the frozen STGCN schema")
    _, cpred = evaluate("cal", collect=True)
    cpred *= Y_SCALE
    cal = sets["cal"]; ccov = np.zeros(len(cal["y"]), bool)
    for (_, _, a, b) in wins["cal"]:
        ccov[orders["cal"][a:b]] = True
    cq10 = cpred[:, 0]; cq50 = np.maximum(cpred[:, 1], cq10); cq90 = np.maximum(cpred[:, 2], cq50)
    d_lo, d_hi = M.conformal_widths(cal["y"][ccov], cq10[ccov], cq90[ccov])
    A.save_predictions(RESULTS, bundle, "cal", cal, (cq10, cq50, cq90), ccov)
    calibration = {"split": "cal", "days": days["cal"],
                   "samples_total": len(ccov), "samples_used": int(ccov.sum()),
                   "windows_used": len(wins["cal"]), "smoke_subset": bool(args.smoke)}
    print(f"calibration: {ccov.sum():,}/{len(ccov):,} samples, "
          f"shifts {d_lo:.3f}/{d_hi:.3f}s", flush=True)

    # No test labels were opened before the shifts were fixed.
    prepare("test")
    if feats["test"].shape[1] != sample_dim:
        raise ValueError("Test features differ from the frozen STGCN schema")
    _, pred = evaluate("test", collect=True)
    pred *= Y_SCALE
    q10 = pred[:, 0]; q50 = np.maximum(pred[:, 1], q10); q90 = np.maximum(pred[:, 2], q50)
    te = sets["test"]
    covered = np.zeros(len(te["y"]), bool)
    for (_, _, a, b) in wins["test"]:
        covered[orders["test"][a:b]] = True
    hb_names = [b[2] for b in D.H_BANDS]
    st = strata[te["node"]]
    r = M.report(f"STGCN{' (no graph)' if args.no_graph else ' (route+spatial+transfer)'}"
                 f"{' + path head' if getattr(args, 'path', False) else ''}",
                 te["y"][covered], q10[covered], q50[covered], q90[covered], st[covered],
                 te["hband"][covered], hb_names, te["day"][covered], days["test"])
    c10, c50, c90, cinfo = M.apply_conformal(q10[covered], q50[covered], q90[covered], d_lo, d_hi)
    r_cqr = M.report(r["model"] + " + CQR (median-anchored; held-out-calibrated)", te["y"][covered], c10, c50,
                     c90, st[covered], te["hband"][covered], hb_names,
                     te["day"][covered], days["test"])
    r_cqr["conformal_shift_s"] = {"q10_down": d_lo, "q90_up": d_hi}
    r_cqr["calibration_output"] = cinfo
    r_cqr["calibration"] = calibration
    r["cqr"] = r_cqr
    r["test_samples_covered"] = int(covered.sum()); r["test_samples_total"] = int(len(covered))
    r["config"] = vars(args)
    r["best_epoch"] = best_epoch
    r["validation_pinball_s"] = best * Y_SCALE
    r["evaluation_protocol"] = D.evaluation_protocol()
    r["artifact_version"] = A.VERSION
    r["run_id"] = bundle["run_id"]
    r["feature_version"] = D.FEATURE_VERSION
    r["trip_features"] = trip_flag["on"]
    r["relations"] = rel_names
    r["mask_aware"] = True
    r["bottleneck"] = int(getattr(args, "bottleneck", 0))
    r["standardised"] = bool(getattr(args, "standardise", False))
    r["adaptive_rank"] = ADAPTIVE_RANK if adaptive else 0
    r["path_head"] = bool(getattr(args, "path", False))
    r["kinfeat"] = bool(trip_flag.get("kinfeat")); r["weather"] = bool(trip_flag.get("weather"))
    r["history_source"] = "raw stu_rev + causal GPS prefix replay; completed bins only"
    r["days"] = days
    (RESULTS / f"{tag}.json").write_text(json.dumps(r, indent=1))
    A.save_predictions(RESULTS, bundle, "test", te, (q10, q50, q90), covered,
                       q10_cqr=c10, q50_cqr=c50, q90_cqr=c90, cqr_row_index=np.flatnonzero(covered))
    A.finish(RESULTS, bundle)
    M.print_report(r); M.print_report(r_cqr)
    print(f"done ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--P", type=int, default=12)
    ap.add_argument("--channels", type=int, default=32)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--max-samples", type=int, default=20000, help="per window, training only")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--no-graph", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="24 windows per split, to shake out bugs")
    ap.add_argument("--tag", default="", help="results file prefix, e.g. stgcn_v2")
    ap.add_argument("--k-hops", type=int, default=2, help="diffusion steps along directed route edges")
    ap.add_argument("--no-adaptive", dest="adaptive", action="store_false",
                    help="drop the low-rank adaptive relation (graph variant only)")
    ap.add_argument("--bottleneck", type=int, default=0,
                    help="graph-conv width inside each ST block (paper: 16 for 64-16-64); 0 = no bottleneck")
    ap.add_argument("--standardise", action="store_true",
                    help="z-score grid channels and sample features with training-split statistics")
    ap.add_argument("--path", action="store_true",
                    help="v8 path head: attention over the trip's last 4 confirmed upstream stops "
                         "(their ST embeddings + this trip's deviation there); needs tripfeat v3")
    ap.add_argument("--path-dim", type=int, default=32, help="path token / context width")
    ap.add_argument("--sample-frac", type=float, default=1.0,
                    help="seeded thinning of the training samples, for splits with many training days")
    ap.add_argument("--windows-per-epoch", type=int, default=0,
                    help="train on a fresh random subset of this many training windows each epoch (0 = all); the "
                         "graph convolution's cost is per window, so this bounds an epoch when there are many days")
    ap.add_argument("--plateau", action="store_true",
                    help="halve the learning rate when validation stalls for 2 epochs instead of the cosine schedule; "
                         "with a high --epochs cap and --patience this trains until the loss settles")
    run(ap.parse_args())

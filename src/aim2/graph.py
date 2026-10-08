"""
aim2/graph.py - the three stop-to-stop relations of the Aim 2 graph.

    python aim2/graph.py

Nodes are the bus stops in data/aim2/nodes.json. Three adjacencies, each a
sparse symmetric 0/1 matrix saved to data/aim2/adjacency.npz:

    A_route     consecutive stops on any bus trip pattern in the GTFS index
                (delay travels along the route with the vehicle)
    A_spatial   stops within SPATIAL_M of each other that A_route does not
                already join AND whose bus traffic runs the same way (mean
                pattern heading within 60 degrees): the same side of the same
                road. The first version joined both sides of the street; the
                opposite direction's delays carried almost no signal (r=0.16)
    A_transfer  stops between SPATIAL_M and TRANSFER_M apart (walking range:
                the interchange relation of Liu et al. 2025)

The thresholds are choices, reported as such: 150 m and 400 m.
"""
from __future__ import annotations

import json
import math
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from router import GTFS_DB            # noqa: E402
from aim2.dataset import OUT_DIR, bus_route_keys   # noqa: E402

SPATIAL_M = 150.0
TRANSFER_M = 400.0


def build() -> None:
    t0 = time.time()
    nodes = json.loads((OUT_DIR / "nodes.json").read_text())
    idx = {n["stop_id"]: i for i, n in enumerate(nodes)}
    n = len(nodes)
    lat = np.asarray([x["lat"] for x in nodes]); lon = np.asarray([x["lon"] for x in nodes])

    # A_route: consecutive stops of bus trips
    bus = bus_route_keys()
    gx = sqlite3.connect(f"file:{GTFS_DB}?mode=ro", uri=True)
    bus_trips = {t for t, rid in gx.execute("SELECT trip_id, route_id FROM trips")
                 if rid.split("-", 1)[0].upper() in bus}
    kx = 111_320.0 * math.cos(math.radians(float(lat.mean())))
    x = (lon - lon.min()) * kx; y = (lat - lat.min()) * 110_540.0
    pairs = set()
    directed = set()                               # upstream -> downstream, as the bus travels
    heading = np.zeros((n, 2))                     # summed unit vectors of travel through each stop
    prev_trip, prev_stop = None, None
    for trip, seq, stop in gx.execute("SELECT trip_id, seq, stop_id FROM stop_times ORDER BY trip_id, seq"):
        if trip not in bus_trips:
            continue
        if trip == prev_trip and prev_stop in idx and stop in idx and prev_stop != stop:
            a, b = idx[prev_stop], idx[stop]
            pairs.add((min(a, b), max(a, b)))
            directed.add((a, b))
            v = np.array([x[b] - x[a], y[b] - y[a]]); nv = np.hypot(*v)
            if nv > 0:
                heading[a] += v / nv; heading[b] += v / nv
        prev_trip, prev_stop = trip, stop
    gx.close()
    route_pairs = np.asarray(sorted(pairs), np.int32)
    route_directed = np.asarray(sorted(directed), np.int32).reshape(-1, 2)
    hn = np.hypot(heading[:, 0], heading[:, 1])
    unit = heading / np.maximum(hn, 1e-9)[:, None]
    print(f"A_route: {len(route_pairs):,} edges ({time.time()-t0:.0f}s)", flush=True)

    # geographic neighbours via a 400 m grid
    cell = TRANSFER_M
    grid: dict[tuple[int, int], list[int]] = {}
    for i in range(n):
        grid.setdefault((int(x[i] // cell), int(y[i] // cell)), []).append(i)
    sp, tr = set(), set()
    route_set = set(map(tuple, route_pairs.tolist()))
    for (cx, cy), members in grid.items():
        cand = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                cand += grid.get((cx + dx, cy + dy), [])
        cand = np.asarray(cand)
        for i in members:
            d = np.hypot(x[cand] - x[i], y[cand] - y[i])
            for j, dist in zip(cand[(d <= TRANSFER_M) & (cand > i)], d[(d <= TRANSFER_M) & (cand > i)]):
                key = (int(i), int(j))
                if dist <= SPATIAL_M:
                    same_way = hn[i] > 0 and hn[j] > 0 and float(unit[i] @ unit[j]) >= 0.5
                    if key not in route_set and same_way:
                        sp.add(key)
                else:
                    tr.add(key)
    spatial_pairs = np.asarray(sorted(sp), np.int32).reshape(-1, 2)
    transfer_pairs = np.asarray(sorted(tr), np.int32).reshape(-1, 2)
    print(f"A_spatial (<= {SPATIAL_M:.0f} m, same heading, not on-route): {len(spatial_pairs):,} edges; "
          f"A_transfer ({SPATIAL_M:.0f}-{TRANSFER_M:.0f} m): {len(transfer_pairs):,} edges", flush=True)
    np.savez_compressed(OUT_DIR / "adjacency.npz", n=n, route=route_pairs,
                        route_directed=route_directed,
                        spatial=spatial_pairs, transfer=transfer_pairs)
    print(f"A_route directed (upstream -> downstream): {len(route_directed):,} edges")
    deg = np.zeros(n, int)
    for arr in (route_pairs, spatial_pairs, transfer_pairs):
        np.add.at(deg, arr[:, 0], 1); np.add.at(deg, arr[:, 1], 1)
    print(f"nodes {n:,}; isolated {int((deg == 0).sum()):,}; mean degree {deg.mean():.1f}; "
          f"-> {OUT_DIR / 'adjacency.npz'}  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    build()

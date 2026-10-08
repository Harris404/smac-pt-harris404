"""
aim2/capacity.py - Translink's Service Capacity Tracker as a static crowding level.

    python aim2/capacity.py --build      # data/aim2/capacity_table.npz from data/qld-open-data/capacity/*.csv
    (loader) capacity.load_capacity(d)   # CAPACITY_FIELDS per sample

The open-data dashboard extract (Queensland Government, updated 2026-07) gives, per
route x direction x day type x stop x 15-minute slot, an ordinal availability level
based on Translink's historical loadings: Space available (0), Some space available
(1), Limited space available (2). Stops are directional, so the table is keyed by
(route key, stop id, day type 0-6 with 6 = Sunday/public holiday, quarter 0-95).

Per sample: cap_level at the quarter of the SCHEDULED arrival at the stop,
cap_level_2h = max level within +-4 quarters (the crowding regime around it),
cap_known = 1 when the route/stop/day is in the tracker. NaN/0 otherwise.
"""
from __future__ import annotations

import argparse
import csv
import glob
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from aim2.dataset import OUT_DIR, bus_route_keys            # noqa: E402
import json                                                  # noqa: E402

CAP_DIR = OUT_DIR.parent / "qld-open-data" / "capacity"
TABLE = OUT_DIR / "capacity_table.npz"
VERSION = "capacity-v1"
CAPACITY_FIELDS = ("cap_level", "cap_level_2h", "cap_known")
LEVELS = {"space available": 0, "some space available": 1, "limited space available": 2, "no space available": 3}
DAY_TYPES = {"monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3, "friday": 4, "saturday": 5, "sunday/public holiday": 6, "sunday": 6}
STOP_RE = re.compile(r"Stop ID:\s*([A-Za-z0-9]+)")


def quarter_of(text: str) -> int | None:
    m = re.match(r"\s*(\d{1,2}):(\d{2})\s*([AP]M)", text.strip(), re.I)
    if not m:
        return None
    h, mi, ap = int(m.group(1)), int(m.group(2)), m.group(3).upper()
    h = h % 12 + (12 if ap == "PM" else 0)
    return h * 4 + mi // 15


def build() -> Path:
    t0 = time.time()
    bus = bus_route_keys()
    keys, vals = [], []
    n_rows = n_bad = 0
    for f in sorted(glob.glob(str(CAP_DIR / "*.csv"))):
        with open(f, newline="", encoding="utf-8-sig", errors="replace") as fh:     # a few stop names are not valid UTF-8
            rd = csv.DictReader(fh)
            cols = {c.lower(): c for c in rd.fieldnames}
            for r in rd:
                n_rows += 1
                rk = r[cols["route"]].strip().upper()
                m = STOP_RE.search(r[cols["stop"]] or ""); q = quarter_of(r[cols["stop_quarter_hour"]] or "")
                lvl = LEVELS.get((r[cols["availability"]] or "").strip().lower()); dt = DAY_TYPES.get((r[cols["day_type"]] or "").strip().lower())
                if rk not in bus or not m or q is None or lvl is None or dt is None:
                    n_bad += 1; continue
                keys.append((rk, m.group(1), dt, q)); vals.append(lvl)
        print(f"  {Path(f).name}: {n_rows:,} rows so far, unusable {n_bad:,} ({time.time()-t0:.0f}s)", flush=True)
    routes = np.array([k[0] for k in keys]); stops = np.array([k[1] for k in keys])
    dts = np.array([k[2] for k in keys], np.int8); qs = np.array([k[3] for k in keys], np.int16); lv = np.array(vals, np.int8)
    order = np.lexsort((qs, dts, stops, routes))
    np.savez_compressed(TABLE, route=routes[order], stop=stops[order], day_type=dts[order], quarter=qs[order], level=lv[order], version=VERSION)
    print(f"{TABLE.name}: {len(keys):,} cells; level shares {np.bincount(lv, minlength=4) / max(len(lv), 1)}  ({time.time()-t0:.0f}s)")
    return TABLE


def load_capacity(d: dict, window: int = 4) -> dict | None:
    if not TABLE.exists():
        return None
    with np.load(TABLE, allow_pickle=False) as z:
        if str(z["version"]) != VERSION:
            raise ValueError("Stale capacity table; rebuild with python aim2/capacity.py --build")
        routes, stops, dts, qs, lv = z["route"], z["stop"], z["day_type"], z["quarter"], z["level"]
    # (route, stop, day) -> 96-slot level vector
    grid = {}
    for r, s, dt, q, l in zip(routes, stops, dts, qs, lv):
        key = (str(r), str(s), int(dt))
        vec = grid.get(key)
        if vec is None:
            vec = grid[key] = np.full(96, -1, np.int8)
        vec[int(q)] = l
    nodes = json.loads((OUT_DIR / "nodes.json").read_text()); stop_of = [n["stop_id"] for n in nodes]
    route_ids = json.loads((OUT_DIR / "routes.json").read_text())
    sched = d["obs_ts"].astype(np.int64) + d["h"].astype(np.int64) - d["sched_dev"].astype(np.int64)
    # scheduled arrival's local quarter; day type from the sample's weekday (public holidays: none in window yet)
    sod_s = (sched - (d["obs_ts"].astype(np.int64) - d["sod"].astype(np.int64))) % 86400
    q_arr = (sod_s // 900).astype(np.int64); dt_arr = np.where(d["dow"] >= 6, 6, d["dow"]).astype(np.int64)
    out = {k: np.full(len(q_arr), np.nan, np.float32) for k in CAPACITY_FIELDS}
    out["cap_known"][:] = 0.0
    cache = {}
    for i, (r, n, dt) in enumerate(zip(d["route"], d["node"], dt_arr)):
        key = (int(r), int(n), int(dt))
        vec = cache.get(key)
        if vec is None:
            vec = cache[key] = grid.get((route_ids[int(r)], stop_of[int(n)], int(dt)))
            if vec is None:
                cache[key] = False
        if vec is False or vec is None:
            continue
        q = int(q_arr[i]); l = vec[q]
        if l >= 0:
            out["cap_level"][i] = l
        lo, hi = max(0, q - window), min(96, q + window + 1)
        seg = vec[lo:hi]; seg = seg[seg >= 0]
        if len(seg):
            out["cap_level_2h"][i] = seg.max(); out["cap_known"][i] = 1.0
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--build", action="store_true")
    a = ap.parse_args()
    if a.build:
        build()
    else:
        ap.print_help()

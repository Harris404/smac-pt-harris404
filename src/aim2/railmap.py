"""
aim2/railmap.py - which bus routes are exposed to a rail line's disruption.

    python aim2/railmap.py            # writes data/aim2/rail_bus_map.json

A rail closure ("Weekend track closure - Beenleigh and Gold Coast lines") is
published against the rail route ids; buses feel it through replacement services
and passengers shifting to parallel corridors. This maps every bus route to the
rail lines whose stations lie within RADIUS_M of at least MIN_STATIONS of the bus
route's stops, with an exposure score = share of the rail line's stations the bus
route touches. kinfeat v2 uses it for the rail_* disruption columns.
"""
from __future__ import annotations

import json
import math
import sqlite3
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from aim2.dataset import OUT_DIR, bus_route_keys                 # noqa: E402
from reconstruct import GTFS_DB                                  # noqa: E402

RADIUS_M, MIN_STATIONS, MIN_SCORE = 400.0, 2, 0.1
PATH = OUT_DIR / "rail_bus_map.json"


def rail_route_keys() -> set[str]:
    """Heavy-rail route short names (GTFS route_type 2) from the newest archived package."""
    import csv, io, zipfile
    pkgs = sorted((OUT_DIR.parent / "collector" / "gtfs_packages").glob("SEQ_GTFS_*.zip"))
    with zipfile.ZipFile(pkgs[-1]) as z:
        rows = csv.DictReader(io.TextIOWrapper(z.open("routes.txt"), encoding="utf-8-sig"))
        return {r["route_short_name"].upper() for r in rows if r.get("route_type") == "2"}


def build() -> dict:
    gx = sqlite3.connect(f"file:{GTFS_DB}?mode=ro", uri=True)
    bus = bus_route_keys()
    route_stops: dict[str, set] = {}
    for rid, sid in gx.execute("SELECT DISTINCT t.route_id, st.stop_id FROM trips t JOIN stop_times st ON st.trip_id = t.trip_id"):
        route_stops.setdefault(rid.split("-", 1)[0].upper(), set()).add(sid)
    coords = {s: (la, lo) for s, la, lo in gx.execute("SELECT stop_id, lat, lon FROM stops WHERE lat IS NOT NULL")}
    rail_keys = rail_route_keys()
    rail = {rk: st for rk, st in route_stops.items() if rk in rail_keys}
    print(f"bus routes {sum(1 for rk in route_stops if rk in bus)}, rail keys (route_type 2) {sorted(rail)}")
    kx = 111_320.0 * math.cos(math.radians(-27.5)); ky = 110_540.0
    def xy(sids):
        pts = [coords[s] for s in sids if s in coords]
        return np.array([[(lo - 153.0) * kx, (la + 27.5) * ky] for la, lo in pts]) if pts else np.zeros((0, 2))
    rail_xy = {rk: xy(st) for rk, st in rail.items() if len(st) >= 5}
    out = {}
    for rk, st in route_stops.items():
        if rk not in bus:
            continue
        bxy = xy(st)
        if not len(bxy):
            continue
        exposure = {}
        for rail_key, rxy in rail_xy.items():
            d = np.sqrt(((rxy[:, None, :] - bxy[None, :, :]) ** 2).sum(-1))       # stations x bus stops
            near = (d.min(1) <= RADIUS_M).sum()
            score = near / len(rxy)
            if near >= MIN_STATIONS and score >= MIN_SCORE:
                exposure[rail_key] = round(float(score), 3)
        if exposure:
            out[rk] = exposure
    PATH.write_text(json.dumps({"radius_m": RADIUS_M, "min_stations": MIN_STATIONS, "min_score": MIN_SCORE,
                                "rail_keys": sorted(rail_xy), "bus": out}, indent=1))
    n_exposed = len(out); n_pairs = sum(len(v) for v in out.values())
    print(f"rail lines with >=5 stations: {len(rail_xy)}; bus routes exposed: {n_exposed}; pairs: {n_pairs} -> {PATH.name}")
    top = sorted(((rk, k, s) for rk, v in out.items() for k, s in v.items()), key=lambda x: -x[2])[:8]
    print("strongest exposures:", top)
    return out


def load() -> dict:
    return json.loads(PATH.read_text())["bus"] if PATH.exists() else {}


if __name__ == "__main__":
    build()

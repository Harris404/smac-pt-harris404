"""
aim2/weather.py - hourly weather as per-sample columns (Open-Meteo hourly analysis,
three SEQ sites, data/qld-open-data/weather_hourly.csv; refresh with --fetch).

    python aim2/weather.py --fetch        # extend the CSV to today (forecast API, past 14 days)

Columns (WEATHER_FIELDS), joined by the stop's nearest site and the local hour
of the issue time, using only completed hours: rain_1h_mm (the previous clock hour),
rain_3h_mm (the previous three), temp_c (previous hour). Rows without a matching
hour are NaN.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from aim2.dataset import OUT_DIR                                   # noqa: E402

CSV = OUT_DIR.parent / "qld-open-data" / "weather_hourly.csv"
SITES = {"brisbane": (-27.47, 153.03), "goldcoast": (-28.02, 153.40), "sunshinecoast": (-26.65, 153.07)}
WEATHER_FIELDS = ("rain_1h_mm", "rain_3h_mm", "temp_c")
TZ = timezone(timedelta(hours=10))
VERSION = "weather-v1"


def site_of(lat: np.ndarray) -> np.ndarray:
    """Nearest of the three sites by latitude band (SEQ is a north-south strip)."""
    out = np.full(len(lat), 0, np.int8)                # brisbane
    out[lat < -27.85] = 1                              # gold coast
    out[lat > -27.10] = 2                              # sunshine coast
    return out


def _table():
    rows = {}
    with open(CSV, newline="") as fh:
        for r in csv.DictReader(fh):
            rows[(r["site"], r["time_local"])] = (float(r["precip_mm"]), float(r["temp_c"]))
    return rows


def load_weather(d: dict) -> dict | None:
    if not CSV.exists():
        return None
    table = _table()
    nodes = json.loads((OUT_DIR / "nodes.json").read_text())
    lat = np.array([n["lat"] for n in nodes]); site = site_of(lat)[d["node"]]
    names = list(SITES)
    hour0 = (d["obs_ts"].astype(np.int64) // 3600) * 3600            # start of the current local hour (epoch)
    out = {k: np.full(len(hour0), np.nan, np.float32) for k in WEATHER_FIELDS}
    cache = {}
    for i, (h0, s) in enumerate(zip(hour0, site)):
        key = (int(h0), int(s))
        if key not in cache:
            vals = []
            for back in (1, 2, 3):                                     # completed hours before the current one
                t = datetime.fromtimestamp(h0 - back * 3600, TZ).strftime("%Y-%m-%dT%H:00")
                vals.append(table.get((names[s], t)))
            r1 = vals[0][0] if vals[0] else np.nan
            r3 = sum(v[0] for v in vals if v) if any(vals) else np.nan
            tc = vals[0][1] if vals[0] else np.nan
            cache[key] = (r1, r3, tc)
        out["rain_1h_mm"][i], out["rain_3h_mm"][i], out["temp_c"][i] = cache[key]
    return out


def fetch_table(days_back: int = 14, verbose: bool = False) -> dict:
    """Completed hours from Open-Meteo for the three sites: {(site, time_local):
    (precip_mm, temp_c, wind_kmh)}. Forecast hours are never returned. Shared by
    --fetch (which merges into the CSV) and the live model (in memory, hourly)."""
    rows = {}
    for name, (lat, lon) in SITES.items():
        url = (f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&past_days={days_back}&forecast_days=1"
               f"&hourly=precipitation,temperature_2m,wind_speed_10m&timezone=Australia%2FBrisbane")
        h = json.load(urllib.request.urlopen(url, timeout=60))["hourly"]
        n = 0
        for t, p, tmp, w in zip(h["time"], h["precipitation"], h["temperature_2m"], h["wind_speed_10m"]):
            if p is None or t > datetime.now(TZ).strftime("%Y-%m-%dT%H:00"):
                continue                                              # never store forecast hours
            rows[(name, t)] = (p, tmp, w if w is not None else float("nan")); n += 1
        if verbose:
            print(f"{name}: {n} hours refreshed")
    return rows


def fetch(days_back: int = 14) -> None:
    rows = _table() if CSV.exists() else {}
    rows.update(fetch_table(days_back, verbose=True))
    with open(CSV, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["site", "time_local", "precip_mm", "temp_c", "wind_kmh"])
        for (name, t), vals in sorted(rows.items()):
            w.writerow([name, t, *vals])
    print(f"{CSV.name}: {len(rows)} rows")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--fetch", action="store_true")
    a = ap.parse_args()
    if a.fetch:
        fetch()
    else:
        ap.print_help()

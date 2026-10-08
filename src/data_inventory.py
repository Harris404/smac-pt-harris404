"""
data_inventory.py - which data exists for which day, across every source the project collects.

    python data_inventory.py                                   # print the table
    python data_inventory.py --md ../../notes/data-inventory.md

One row per calendar day in Brisbane time. Collection counts are by calendar day; observed
arrivals and residual samples are by the pipeline's service day (04:00 cutover), so the small
hours of a day count against the day before - close enough for an inventory.

  SEQ %          Translink TripUpdates polls that day / 1,440 (the laptop was awake and polling)
  revisions      prediction revisions written; positions: vehicle positions written
  vehicle ids    first vehicle assignment per trip (tu_vehicle, added 8 Sep)
  arrivals       geofence-observed arrivals, the labels (arrivals.db)
  samples        residual samples (residuals_<day>.npz); caches: how many of the four per-day
                 feature caches exist and whether they sit on the laptop or on the external drive
  SCATS %        5-minute bins with intersection data / 288; sites: intersections reporting
  road events    new QLDTraffic events first seen that day
  weather h      hours with weather at the three sites
  Sydney         positions polled / 1,440, positions stored, share with no seat (level >= 2)
"""
from __future__ import annotations

import argparse
import csv
import sqlite3
import zipfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from numpy.lib import format as npf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
COL = ROOT / "data" / "collector"
AIM2 = ROOT / "data" / "aim2"
WEATHER = ROOT / "data" / "qld-open-data" / "weather_hourly.csv"
TZ = timezone(timedelta(hours=10))
FIRST = date(2026, 8, 18)
DOW = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def grouped(path: Path, sql: str) -> dict:
    if not path.exists():
        return {}
    cx = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=60)
    try:
        return {r[0]: r[1:] for r in cx.execute(sql)}
    except sqlite3.Error as e:
        print(f"  ({path.name}: {e})")
        return {}
    finally:
        cx.close()


def npz_rows(path: Path, key: str = "y") -> int | None:
    """Row count from the array header alone, without loading the array."""
    try:
        with zipfile.ZipFile(path) as zf, zf.open(key + ".npy") as f:
            version = npf.read_magic(f)
            header = npf.read_array_header_1_0(f) if version == (1, 0) else npf.read_array_header_2_0(f)
            return int(header[0][0])
    except (OSError, KeyError, ValueError, zipfile.BadZipFile):
        return None


def weather_hours() -> dict:
    if not WEATHER.exists():
        return {}
    with WEATHER.open() as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        return {}
    tcol = next(c for c in rows[0] if str(rows[0][c])[:4].isdigit() and "-" in str(rows[0][c]))
    scol = next((c for c in rows[0] if c != tcol and len({r[c] for r in rows}) <= 5), None)
    sites = len({r[scol] for r in rows}) if scol else 1
    out: dict = {}
    for r in rows:
        out[str(r[tcol])[:10]] = out.get(str(r[tcol])[:10], 0) + 1
    return {d: n / sites for d, n in out.items()}


def build() -> list[dict]:
    seq = grouped(COL / "seq_rt.db", """
        SELECT date(obs_ts,'unixepoch','localtime'), SUM(feed='TripUpdates'),
               SUM(CASE WHEN feed='TripUpdates' THEN n_written END),
               SUM(CASE WHEN feed='VehiclePositions' THEN n_written END),
               SUM(feed='TripUpdates' AND err='gapfill')
        FROM poll_log GROUP BY 1""")
    veh = grouped(COL / "seq_rt.db", "SELECT date(obs_ts,'unixepoch','localtime'), COUNT(*) FROM tu_vehicle GROUP BY 1")
    arr = grouped(COL / "arrivals.db", "SELECT service_date, COUNT(*) FROM observed GROUP BY service_date")
    scats = grouped(COL / "traffic.db", """
        SELECT date(bin,'unixepoch','localtime'), COUNT(*), COUNT(DISTINCT tsc), COUNT(DISTINCT bin)
        FROM scats5 GROUP BY 1""")
    events = grouped(COL / "traffic.db", """
        SELECT date(ts,'unixepoch','localtime'), SUM(CASE WHEN source='qld_events' THEN new_rows END)
        FROM poll_log GROUP BY 1""")
    nsw = grouped(COL / "nsw_rt.db", """
        SELECT date(obs_ts,'unixepoch','localtime'), COUNT(*), SUM(occupancy>=2) FROM vpos GROUP BY 1""")
    nsw_polls = grouped(COL / "nsw_rt.db",
                        "SELECT date(obs_ts,'unixepoch','localtime'), COUNT(*), SUM(err='gapfill') FROM poll_log "
                        "WHERE feed='VehiclePositions' GROUP BY 1")
    wx = weather_hours()
    rows, d, today = [], FIRST, datetime.now(TZ).date()
    while d <= today:
        k = d.isoformat()
        caches = [AIM2 / f"{c}_{k}.npz" for c in ("residuals", "history", "tripfeat", "kinfeat")]
        have = [p for p in caches if p.exists()]
        where = "" if not have else ("drive" if all(p.is_symlink() for p in have) else "laptop")
        s, sc, nw = seq.get(k, (0, 0, 0, 0)), scats.get(k, (0, 0, 0)), nsw.get(k, (0, 0))
        rows.append({
            "day": k, "dow": DOW[d.weekday()],
            "seq_cover": round(100 * (s[0] or 0) / 1440), "seq_filled": round(100 * (s[3] or 0) / 1440), "revisions": s[1] or 0, "positions": s[2] or 0,
            "vehicle_ids": (veh.get(k) or (0,))[0], "arrivals": (arr.get(k) or (0,))[0],
            "samples": (npz_rows(caches[0]) or 0) if caches[0].exists() else 0,
            "caches": f"{len(have)}/4 {where}".strip() if have else "",
            "scats_cover": round(100 * (sc[2] or 0) / 288), "scats_sites": sc[1] or 0,
            "road_events": (events.get(k) or (0,))[0] or 0, "weather_h": round(wx.get(k, 0)),
            "syd_cover": round(100 * (nsw_polls.get(k) or (0,))[0] / 1440),
            "syd_filled": round(100 * ((nsw_polls.get(k) or (0, 0))[1] or 0) / 1440), "syd_positions": nw[0] or 0,
            "syd_no_seat": round(100 * nw[1] / nw[0], 1) if nw[0] else 0,
        })
        d += timedelta(days=1)
    return rows


COLS = [("day", "day"), ("dow", ""), ("seq_cover", "SEQ %"), ("seq_filled", "SEQ filled %"), ("revisions", "revisions"), ("positions", "positions"),
        ("vehicle_ids", "vehicle ids"), ("arrivals", "arrivals"), ("samples", "samples"), ("caches", "caches"),
        ("scats_cover", "SCATS %"), ("scats_sites", "sites"), ("road_events", "road events"), ("weather_h", "weather h"),
        ("syd_cover", "Sydney %"), ("syd_filled", "Sydney filled %"), ("syd_positions", "Sydney positions"), ("syd_no_seat", "no seat %")]


def cell(v) -> str:
    if v in (0, None, ""):
        return "-"
    if isinstance(v, str):
        return v
    if isinstance(v, float):
        return f"{v:.1f}"
    return f"{v/1e6:.1f}M" if v >= 1_000_000 else f"{v/1e3:.0f}k" if v >= 10_000 else f"{v:,}"


def markdown(rows: list[dict]) -> str:
    out = ["| " + " | ".join(h for _, h in COLS) + " |", "|" + "|".join("---" for _ in COLS) + "|"]
    out += ["| " + " | ".join(cell(r[k]) for k, _ in COLS) + " |" for r in rows]
    spans = {"SEQ feed": "revisions", "vehicle ids": "vehicle_ids", "observed arrivals": "arrivals",
             "residual samples": "samples", "SCATS": "scats_sites", "road events": "road_events",
             "weather": "weather_h", "Sydney positions": "syd_positions"}
    out.append("\n| source | first day | last day | days with data |\n|---|---|---|---|")
    for name, key in spans.items():
        days = [r["day"] for r in rows if r[key]]
        out.append(f"| {name} | {days[0] if days else '-'} | {days[-1] if days else '-'} | {len(days)} |")
    return "\n".join(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--md", default=None, help="also write the tables to this markdown file")
    a = ap.parse_args()
    table = markdown(build())
    print(table)
    if a.md:
        Path(a.md).write_text(f"# Data inventory\n\nGenerated {datetime.now(TZ).strftime('%Y-%m-%d %H:%M')} by agent/src/data_inventory.py. "
                              "Column meanings are in its docstring.\n\n" + table + "\n")
        print(f"\nwrote {a.md}")

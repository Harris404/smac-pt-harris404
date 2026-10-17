"""
crowding.py - the crowding field of the public transport tools: how full a bus of this route usually is
when it leaves this stop at this time, from three sources that each cover part of the question.

  typical_on_board   people on board as a bus of the route leaves the stop, band average: Translink's
                     go-card origin-destination trips laid along the route's stop pattern and divided by
                     the timetable's trips in that band (aim2/crowding_table.py). 81-90% of OD trips land
                     on a pattern, so this runs about a tenth low, and a band average sits below the
                     peak hour inside it.
  typical_per_seat   the same against 45 seats, a standard bus; above 1 means some passengers stand.
  tracker_level      Translink's Service Capacity Tracker for the same route, stop and band: 0 space,
                     1 some space, 2 limited space, averaged over the band's quarter hours.
  p_no_seat, level   a model trained on Sydney's occupancy feed (the SEQ feed publishes none) from
                     what both cities can observe: headway of the service, live headway to the bus
                     ahead, time of day, position along the route. In Brisbane its ranking agrees with
                     the tracker (Spearman about +0.3 over 60k cells, +0.35 within a stop); its level is
                     set by matching the tracker's shares, which is an assumption, never measured here.

At a route's first stop the Sydney model has nothing to say: it learned occupancy as a bus arrives,
which at an origin is an empty bus, while a passenger boarding there shares it with everyone else
boarding. There the level follows the go-card load per seat, cut at the points that reproduce the
tracker's level shares over the same cells (0.28 and 0.44 of a seat as band averages, low-looking
numbers because a band average sits well under its peak hour, which is exactly how the tracker's own
"some space" cells load). Everywhere else the level comes from the model's probability, cut the same
way. Everything is typical conditions, not a live count. Sources for the tool's sources list are in
SOURCES.
The table and model load lazily and reload when their files change, so a nightly rebuild reaches a
running server. Missing inputs give NaN to the model (LightGBM routes them to its default branch);
missing files give a field with what is available and a status saying what is not.
"""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path

import numpy as np

import rtdata



def _aim2_dir() -> Path:
    """SMAC_AIM2_DIR, else data/aim2 beside the archive, else the tier-1 copy that
    fetch_tier1.py unpacks into src/.cache/tier1/aim2 on a machine without the archive."""
    override = os.environ.get("SMAC_AIM2_DIR")
    if override:
        return Path(override)
    beside = Path(rtdata.ARCHIVE_DIR).resolve().parent / "aim2"   # not COLLECTOR_DB: that may be the recorder's file
    if not beside.is_dir() and (rtdata.TIER1_DIR / "aim2").is_dir():
        return rtdata.TIER1_DIR / "aim2"
    return beside


AIM2 = _aim2_dir()
TABLE = AIM2 / "crowding_table.npz"
CONFIG = AIM2 / "results" / "occupancy-v1" / "crowding.json"
TZ_S = 10 * 3600
LEVELS = ("seats_likely", "may_have_to_stand", "likely_crowded")
PROVISIONAL = {"p_standing": 0.12, "p_crowded": 0.25}
NOTE = "typical conditions for this route, stop and time band; not a live passenger count"
SOURCES = [
    "Translink origin-destination trips, monthly, stop level (Queensland Government open data, CC BY 4.0), laid along each route's stop pattern",
    "Translink Service Capacity Tracker (Queensland Government open data, CC BY 4.0)",
    "Transport for NSW GTFS-realtime bus occupancy (CC BY 4.0): training data for the no-seat model; Brisbane checked by rank against the tracker only",
]
BAND_NAMES = ("weekday early", "weekday midday", "weekday pm peak", "weekday evening", "weekend")


def band_of(ts: float) -> int:
    local = ts + TZ_S
    if ((local // 86400) + 3) % 7 >= 5:                 # epoch day 0 was a Thursday
        return 4
    h = (local % 86400) / 3600.0
    return 0 if h < 8.5 else 1 if h < 15.0 else 2 if h < 19.0 else 3


class _State:
    def __init__(self):
        self.table: dict = {}
        self.seat_cuts: dict = {}
        self.table_stamp = None
        self.model = None
        self.features: list[str] = []
        self.cuts: dict = {}
        self.cfg: dict = {}
        self.cfg_stamp = None
        self.model_error = ""


_state = _State()
_lock = threading.Lock()


def _stamp(path: Path):
    try:
        return path.stat().st_mtime_ns
    except OSError:
        return None


def _load() -> _State:
    with _lock:
        st = _state
        if _stamp(TABLE) != st.table_stamp:
            st.table, st.table_stamp = {}, _stamp(TABLE)
            if st.table_stamp is not None:
                with np.load(TABLE, allow_pickle=False) as z:
                    st.seat_cuts = {k: float(z[k]) for k in ("seat_cut_standing", "seat_cut_crowded") if k in z.files}
                    for r, s, b, n, lpb, lps, tm, ts2, tn in zip(z["route"], z["stop"], z["band"], z["n_trips"], z["load_per_bus"],
                                                                z["load_per_seat"], z["tracker_mean"], z["tracker_share2"], z["tracker_n"]):
                        st.table[(str(r), str(s), int(b))] = (float(n), float(lpb), float(lps), float(tm), float(ts2), int(tn))
        if _stamp(CONFIG) != st.cfg_stamp:
            st.cfg_stamp = _stamp(CONFIG)
            st.model, st.features, st.cuts, st.cfg, st.model_error = None, [], {}, {}, ""
            if st.cfg_stamp is not None:
                try:
                    import lightgbm as lgb
                    st.cfg = json.loads(CONFIG.read_text())
                    st.model = lgb.Booster(model_file=str(CONFIG.parent / st.cfg["model_file"]))
                    st.features = list(st.cfg["features"])
                    st.cuts = {k: st.cfg.get("scale", {}).get(k) for k in ("p_standing", "p_crowded")}
                except Exception as ex:                       # a missing library or file: the prior still answers
                    st.model, st.model_error = None, f"{type(ex).__name__}: {ex}"[:120]
        return st


def _level(p: float, cuts: dict) -> tuple[str, str]:
    c = cuts if cuts.get("p_standing") is not None and cuts.get("p_crowded") is not None else PROVISIONAL
    scale = "matched to the capacity tracker's level shares" if c is not PROVISIONAL else "provisional cut points"
    return (LEVELS[2] if p >= c["p_crowded"] else LEVELS[1] if p >= c["p_standing"] else LEVELS[0]), scale


def estimate(route_key: str, stop_id: str, when_ts: float, ctx: dict | None = None,
             hw_obs_s: float | None = None, terminating: bool = False) -> dict:
    """The crowding field for one bus of route_key at stop_id due at when_ts. ctx is the timetable's
    stop_context for the trip (scheduled headway, the route's usual headway there, route position)."""
    st = _load()
    band = band_of(when_ts)
    out: dict = {"band": BAND_NAMES[band], "basis": [], "note": NOTE}
    prior = st.table.get((route_key, str(stop_id), band))
    if prior:
        n_trips, lpb, lps, tm, ts2, tn = prior
        if np.isfinite(lpb) and n_trips > 0:
            out["typical_on_board"] = round(lpb, 1)
            out["typical_per_seat"] = round(lps, 2)
            out["basis"].append(f"go-card OD load laid along the route, averaged over {n_trips:.0f} trips a day in this band")
        if tn > 0:
            out["tracker_level"] = round(tm, 2)
            out["tracker_share_limited"] = round(ts2, 2)
            out["basis"].append("Translink capacity tracker level for this route, stop and band")
    pos = (ctx or {}).get("route_pos")
    at_origin = pos is not None and pos <= 0.05
    if pos is not None:
        out["route_pos"] = round(float(pos), 2)
    if terminating:
        out["level"] = "terminating_here"
        out["basis"].append("the trip ends at this stop; nobody boards")
    elif at_origin and "typical_per_seat" in out and st.seat_cuts:
        # the Sydney model sees the bus as it arrives, which at a route's first stop is empty; what a
        # passenger boarding there shares the bus with is the go-card load leaving the stop
        lps = out["typical_per_seat"]
        out["level"] = (LEVELS[2] if lps >= st.seat_cuts["seat_cut_crowded"]
                        else LEVELS[1] if lps >= st.seat_cuts["seat_cut_standing"] else LEVELS[0])
        out["level_scale"] = "go-card load per seat, matched to the capacity tracker's level shares"
        out["basis"].append("first stop of the route: the level follows the go-card load leaving it, not the no-seat model")
    elif st.model is not None and st.features:
        local = when_ts + TZ_S
        hour = (local % 86400) / 3600.0
        weekday = 1.0 if band < 4 else 0.0
        hw_s = (ctx or {}).get("hw_sched_s"); usual = (ctx or {}).get("hw_usual_s"); pos = (ctx or {}).get("route_pos")
        nan = float("nan")
        vals = {"dwell_s": nan, "dwell_rel": nan, "approach_mps": nan, "n_fixes": nan, "closest_m": nan,
                "hour": hour, "weekday": weekday, "route_pos": nan if pos is None else float(pos),
                "hw_obs_s": nan if hw_obs_s is None else float(hw_obs_s),
                "hw_sched_s": nan if hw_s is None else float(hw_s),
                "hw_ratio": float(hw_obs_s) / float(hw_s) if hw_obs_s and hw_s else nan,
                "hw_obs_rel": float(hw_obs_s) / float(usual) if hw_obs_s and usual else nan,
                "hw_sched_rel": float(hw_s) / float(usual) if hw_s and usual else nan}
        x = np.array([[vals[f] for f in st.features]], np.float32)
        p = float(st.model.predict(x)[0])
        level, scale = _level(p, st.cuts)
        out.update({"p_no_seat": round(p, 3), "level": level, "level_scale": scale,
                    "model": st.cfg.get("variant", "?")})
        if hw_s:
            out["basis"].append(f"scheduled headway {hw_s / 60:.0f} min" + (f", usual {usual / 60:.0f} min on this route" if usual else ""))
        if hw_obs_s and hw_s:
            out["basis"].append(f"live gap to the bus ahead {hw_obs_s / hw_s:.1f}x the scheduled gap")
        out["basis"].append("no-seat model trained on Sydney's occupancy feed; Brisbane level set by matching the tracker's shares")
    else:
        out["level"] = "model_not_loaded"
        if st.model_error:
            out["model_status"] = st.model_error
    if "typical_on_board" not in out and "tracker_level" not in out and "p_no_seat" not in out:
        out["status"] = "no_data_for_this_route_stop_and_band"
    return out

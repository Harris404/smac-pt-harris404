"""
agents/public_transport.py - the reliability layer for SEQ public transport.

    python agents/public_transport.py     # serves on :8001

This agent does not compete with journey planners on point accuracy. It answers
the question they leave unanswered: how much can this prediction be trusted?
Arrival information is returned as an empirical distribution (p50/p90) with an
explicit measure of how unstable the underlying prediction has recently been.

Tool inventory (spec allows five; geocode_place is switched off - transit
queries name stops, and stop-name resolution against GTFS stops.txt is this
agent's own citable data, planned inside plan_journey):

    get_arrival_prediction      implemented below
    check_service_alerts        implemented below
    get_headway_regularity      implemented below
    plan_journey                implemented below (RAPTOR)
    assess_journey_feasibility  implemented below (Monte Carlo over observed delays)
"""
import json
import os
import sys
import time
import zlib
from datetime import datetime
from pathlib import Path
from typing import Annotated

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mcp.server import MCPServer
from pydantic import Field

import common
import data
import router
import rtdata
from smac import BRISBANE_TZ, check_identity, guard, out_of_scope, respond, seconds

AGENT_NAME = "smac-pt-reliability"   # TODO: confirm slot at Week 3 scoping
VERSION = "0.6.0"

check_identity(AGENT_NAME, VERSION)
mcp = MCPServer(name=AGENT_NAME, version=VERSION)

# geocode=False: all five domain-tool slots are reserved for this agent's own
# capabilities, and none of them takes a raw lat/lon.
common.register(mcp, agent_name=AGENT_NAME, version=VERSION,
                data_sources=[rtdata.RT_LICENCE, data.GTFS_LICENCE, rtdata.ARCHIVE_NOTE],
                geocode=False)

SOURCES = [rtdata.RT_LICENCE, rtdata.ARCHIVE_NOTE]
FEAS_SOURCES = [rtdata.ARCHIVE_NOTE, data.GTFS_LICENCE]
HEADWAY_SOURCES = [rtdata.ARCHIVE_NOTE, data.GTFS_LICENCE, rtdata.RT_LICENCE]


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(int(ts), BRISBANE_TZ).isoformat()


_stop_names: dict[str, str] = {}


def _stop_name(stop_id: str) -> str | None:
    """Stop name from GTFS stops.txt; first call warms the cached archive."""
    if not _stop_names:
        try:
            for row in data.gtfs_table("stops.txt"):
                _stop_names[row["stop_id"]] = row["stop_name"]
        except Exception:
            return None                        # name is a nicety, never a failure
    return _stop_names.get(stop_id)


@mcp.tool()
@guard
def get_arrival_prediction(
    stop_id: Annotated[str, Field(
        description="Translink GTFS stop_id of the stop, e.g. '11501' for UQ Lakes stop A. "
                    "Numeric string as it appears in GTFS stops.txt.")],
    route: Annotated[str, Field(
        description="Route short name as shown to passengers, e.g. '66', 'M2', '199', 'L1'. "
                    "Not the internal GTFS route_id.")],
) -> dict:
    """Predicted arrivals for a bus route at a stop, as a calibrated range rather
    than a single time, with a measure of how unstable the prediction currently is.

    For each upcoming arrival this returns the operator's live prediction plus
    p50 and p90 arrival estimates derived from the empirical distribution of how
    far this route's predictions have historically drifted at this time of day
    and prediction horizon (author-collected archive, 18 Aug 2026 onward). Plan
    against p90 when being late is costly; p50 is the median outcome.

    prediction_stability (0.0-1.0) is exp(-mean |revision| / 120 s) over the
    last 15 minutes of this route's tracked predictions: 1.0 means predictions
    are not moving; around 0.5 the average revision is already two minutes, the
    feed is rewriting this service heavily, and even p90 should be treated
    with caution. This magnitude-based form was selected empirically - it
    ranks realised prediction error better than revision-count or span-share
    alternatives in the nine-day archive study.

    Covers South East Queensland bus services in the Translink GTFS-Realtime
    feed. Not a journey planner: it does not choose routes or handle transfers.
    An empty `upcoming` list with status "no_upcoming_arrivals" means no live
    prediction exists for this route at this stop within the feed's horizon -
    common outside service hours.
    """
    stop_id = str(stop_id).strip()
    route_key = route.strip().upper()
    now = time.time()

    arrivals = rtdata.live_arrivals(stop_id, route_key)
    stab = rtdata.stability(route_key, stop_id)

    if not arrivals:
        # In scope but nothing scheduled soon - say so honestly instead of guessing.
        known = rtdata.residual_quantiles(route_key, now, 600)
        if (known is None or known["stratum"] == "network") and stab is None:
            return out_of_scope(
                f"Route {route_key!r} is not present in the live feed or the "
                "observation archive; it may not be a SEQ bus route.",
                sources=SOURCES,
            )
        return respond({
            "stop_id": stop_id,
            "stop_name": _stop_name(stop_id),
            "route": route_key,
            "status": "no_upcoming_arrivals",
            "upcoming": [],
            "prediction_stability": stab,
            "queried_at": _iso(now),
        }, sources=SOURCES)

    upcoming = []
    for a in arrivals:
        horizon = a["pred_arrival"] - now
        entry = {
            "trip_id": a["trip_id"],
            "predicted_arrival": _iso(a["pred_arrival"]),
            "horizon_s": seconds(max(horizon, 0)),
            "operator_delay_s": a["delay_s"],
        }
        q = rtdata.residual_quantiles(route_key, a["pred_arrival"], horizon)
        if q:
            entry.update({
                "p50": _iso(a["pred_arrival"] + q["q50"]),
                "p90": _iso(a["pred_arrival"] + q["q90"]),
                "n_observations": q["n"],
                "stratum": q["stratum"],
            })
        upcoming.append(entry)

    return respond({
        "stop_id": stop_id,
        "stop_name": _stop_name(stop_id),
        "route": route_key,
        "status": "ok",
        "upcoming": upcoming,
        "prediction_stability": stab,
        "method": "empirical residual quantiles v1: each archived prediction "
                  "compared with the geofence-observed arrival",
        "queried_at": _iso(now),
    }, sources=SOURCES)


@mcp.tool()
@guard
def check_service_alerts(
    route: Annotated[str, Field(
        description="Optional route short name, e.g. '700' or 'M2'. Returns only alerts "
                    "that explicitly name this route. Empty for no route filter.")] = "",
    stop_id: Annotated[str, Field(
        description="Optional Translink GTFS stop_id. Returns only alerts that explicitly "
                    "name this stop. Empty for no stop filter.")] = "",
    active_only: Annotated[bool, Field(
        description="If true (default), only alerts whose active period covers now. "
                    "False also includes announced future disruptions, e.g. weekend track closures.")] = True,
) -> dict:
    """Current Translink service disruption notices for South East Queensland,
    with machine-readable cause and effect codes.

    Each alert carries a cause (STRIKE, WEATHER, CONSTRUCTION, MAINTENANCE,
    ACCIDENT, ...) and an effect (NO_SERVICE, REDUCED_SERVICE,
    SIGNIFICANT_DELAYS, DETOUR, STOP_MOVED, ...), the operator's headline text,
    the routes and stops it explicitly names, and its active period in ISO 8601.
    This is live operator data, not a prediction.

    Filters match alerts that NAME the route or stop; network-wide notices
    without named entities appear only in unfiltered queries. n_matched of 0
    with status "ok" means no alert names that route or stop - normal, and good
    news. Use get_arrival_prediction for delay estimates; this tool is for
    planned or declared disruptions, including industrial action.
    """
    matched = rtdata.live_alerts(route, stop_id)
    if active_only:
        matched = [a for a in matched if a["active_now"]]
    matched.sort(key=lambda a: (not a["active_now"], a["effect"]))
    return respond({
        "route": route.strip().upper() or None,
        "stop_id": str(stop_id).strip() or None,
        "active_only": active_only,
        "n_matched": len(matched),
        "alerts": matched[:15],
        "queried_at": _iso(time.time()),
    }, sources=[rtdata.ALERTS_LICENCE])


@mcp.tool()
@guard
def get_headway_regularity(
    stop_id: Annotated[str, Field(
        description="Translink GTFS stop_id of the stop, e.g. '11501' for UQ Lakes stop A.")],
    route: Annotated[str, Field(
        description="Route short name as shown to passengers, e.g. 'M2', '199', '700'.")],
    window: Annotated[str, Field(
        description="Time band to analyse: 'now' (default, the current day type and band) or "
                    "one of am_peak, day, pm_peak, evening, night (assessed for weekdays).")] = "now",
) -> dict:
    """How evenly a frequent bus route is actually running at a stop, measured
    from GPS-observed arrivals rather than the timetable or any prediction.

    Returns the scheduled and the observed median headway (gap between
    consecutive buses) for the requested time band, pooled across the
    observation archive, plus a bunching measure: the share of observed gaps
    shorter than half the scheduled headway (the operational definition of bus
    bunching). A high bunched share means buses arrive in pairs with long gaps
    between - on frequent services this, not timetable punctuality, is what
    determines real waiting time. Also reports the gaps between the next few
    live predicted arrivals, flagging whether a bunch is forming right now.

    Use for frequent services (scheduled headway 15 minutes or less); for a
    specific next arrival time use get_arrival_prediction instead. Status
    "insufficient_observations" means this stop-route pair has too few observed
    events in the archive for the requested band - common for platform stop_ids
    that few scheduled trips reference, or for infrequent routes.
    """
    stop_id = str(stop_id).strip()
    route_key = route.strip().upper()
    window = window.strip().lower()
    now = time.time()

    if window == "now":
        dow, band = rtdata.band_for(now)
    elif window in ("am_peak", "day", "pm_peak", "evening", "night"):
        dow, band = "wd", window
    else:
        return out_of_scope(
            f"window {window!r} is not recognised; use 'now', am_peak, day, "
            "pm_peak, evening or night.", sources=HEADWAY_SOURCES)

    stats = rtdata.headway_stats(route_key, stop_id, dow, band)

    # live view: gaps between the next few predicted arrivals at this stop
    arrivals = rtdata.live_arrivals(stop_id, route_key, limit=4)
    live_gaps = [seconds(b["pred_arrival"] - a["pred_arrival"])
                 for a, b in zip(arrivals, arrivals[1:])]
    bunch_now = None
    if stats and live_gaps:
        bunch_now = live_gaps[0] < stats["bunching_threshold_s"]

    if stats is None:
        known = rtdata.residual_quantiles(route_key, now, 600)
        if (known is None or known["stratum"] == "network") and not arrivals:
            return out_of_scope(
                f"Route {route_key!r} is not present in the observation archive "
                "or the live feed; it may not be a SEQ bus route.",
                sources=HEADWAY_SOURCES)
        return respond({
            "stop_id": stop_id, "stop_name": _stop_name(stop_id),
            "route": route_key, "status": "insufficient_observations",
            "window": {"day_type": dow, "band": band},
            "live_next_gaps_s": live_gaps,
            "queried_at": _iso(now),
        }, sources=HEADWAY_SOURCES)

    return respond({
        "stop_id": stop_id, "stop_name": _stop_name(stop_id),
        "route": route_key, "status": "ok",
        "window": {"day_type": stats["day_type"], "band": stats["band"]},
        "days_covered": stats["days_covered"],
        "n_gaps": stats["n_gaps"],
        "scheduled_headway_s": stats["scheduled_headway_s"],
        "observed_headway_s": stats["observed_headway_s"],
        "headway_cov": stats["headway_cov"],
        "bunched_share": stats["bunched_share"],
        "bunching_threshold_s": stats["bunching_threshold_s"],
        "live_next_gaps_s": live_gaps,
        "live_bunch_forming": bunch_now,
        "method": "geofence-reconstructed arrivals (100 m fence, interpolated "
                  "crossings); bunching threshold 0.5 x scheduled headway",
        "queried_at": _iso(now),
    }, sources=HEADWAY_SOURCES)


def _parse_departure(text: str, now: float) -> float | None:
    """ISO 8601 (naive = Brisbane), 'HH:MM' (today), or empty for now."""
    text = text.strip()
    if not text:
        return now
    try:
        dt = datetime.fromisoformat(text)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=BRISBANE_TZ)
        return dt.timestamp()
    except ValueError:
        pass
    try:
        h, m = text.split(":")
        base = datetime.fromtimestamp(int(now), BRISBANE_TZ)
        return base.replace(hour=int(h), minute=int(m), second=0).timestamp()
    except (ValueError, AttributeError):
        return None


@mcp.tool()
@guard
def plan_journey(
    origin: Annotated[str, Field(
        description="Where the journey starts: a Translink GTFS stop_id, or a stop name "
                    "such as 'UQ Lakes station' or 'Roma Street station'.")],
    destination: Annotated[str, Field(
        description="Where the journey ends: a GTFS stop_id or a stop name.")],
    departure_time: Annotated[str, Field(
        description="When to leave: ISO 8601 (e.g. '2026-08-28T08:30:00+10:00'), 'HH:MM' "
                    "for today, or empty for right now. Times without a timezone are "
                    "read as Brisbane time.")] = "",
) -> dict:
    """Public transport journeys between two SEQ stops from the current
    Translink timetable, computed with RAPTOR round-based routing.

    Returns the Pareto set over arrival time and number of transfers - up to
    three journeys where each extra transfer must arrive strictly earlier, so
    a direct-but-slower and a change-but-faster option can both appear. Each
    journey lists its legs: route short name, boarding and alighting stop and
    time, and walking transfers (within 250 m between stops).

    Times are SCHEDULED, not live: this tool answers "what connections exist".
    For how much a specific arrival can be trusted right now, follow up with
    get_arrival_prediction on the boarding stop, or check_service_alerts for
    disruptions. Covers all Translink SEQ modes for routing (bus, rail, ferry,
    light rail). A status of "ambiguous_stop" lists candidate stop names to
    choose between; "no_journeys_found" means no timetabled connection within
    3 transfers - common late at night.
    """
    now = time.time()
    dep_ts = _parse_departure(departure_time, now)
    if dep_ts is None:
        return out_of_scope(
            f"departure_time {departure_time!r} is not ISO 8601 or HH:MM.",
            sources=[data.GTFS_LICENCE])

    service_date, dep_s = router.service_context(dep_ts)
    tt = router.timetable(service_date)

    ends = {}
    for role, query in (("origin", origin), ("destination", destination)):
        idxs, name, candidates = router.resolve_stop(tt, query)
        if not idxs:
            return out_of_scope(
                f"No SEQ stop matches {query!r} for the {role}.",
                sources=[data.GTFS_LICENCE])
        if candidates:
            return respond({
                "status": "ambiguous_stop", "which": role, "query": query,
                "best_match": name, "other_candidates": candidates,
                "hint": "Repeat the call with one of these names, or a stop_id.",
            }, sources=[data.GTFS_LICENCE])
        ends[role] = (idxs, name)

    (src, src_name), (dst, dst_name) = ends["origin"], ends["destination"]
    if set(src) & set(dst):
        return out_of_scope("Origin and destination resolve to the same stop.",
                            sources=[data.GTFS_LICENCE])

    journeys = router.raptor(tt, {s: 0 for s in src}, set(dst), dep_s)

    midnight = dep_ts - (dep_ts + 10 * 3600) % 86400
    if dep_s >= 86400:
        midnight -= 86400

    def iso(sec: int) -> str:
        return _iso(midnight + sec)

    out = []
    for j in journeys[:3]:
        legs = []
        for leg in j["legs"]:
            if leg["mode"] == "walk":
                legs.append({"mode": "walk", "walk_s": leg["walk_s"],
                             "from": tt.stop_names[leg["from"]],
                             "to": tt.stop_names[leg["to"]]})
            else:
                legs.append({
                    "mode": "ride", "route": leg["route"], "trip_id": leg["trip_id"],
                    "board_stop": tt.stop_names[leg["from"]],
                    "board_stop_id": tt.stop_ids[leg["from"]],
                    "board_time": iso(leg["board_s"]),
                    "alight_stop": tt.stop_names[leg["to"]],
                    "alight_stop_id": tt.stop_ids[leg["to"]],
                    "alight_time": iso(leg["alight_s"]),
                })
        out.append({"arrival": iso(j["arrival_s"]),
                    "duration_s": seconds(j["arrival_s"] - dep_s),
                    "transfers": j["transfers"], "legs": legs})

    return respond({
        "origin": {"query": origin, "resolved": src_name, "platforms": len(src)},
        "destination": {"query": destination, "resolved": dst_name, "platforms": len(dst)},
        "departure": _iso(dep_ts),
        "service_date": service_date,
        "status": "ok" if out else "no_journeys_found",
        "journeys": out,
        "method": "RAPTOR over the current Translink GTFS timetable; "
                  "scheduled times, Pareto-optimal in (arrival, transfers)",
        "queried_at": _iso(now),
    }, sources=[data.GTFS_LICENCE])


def _mc_journey(rides: list[dict], walks: list[int], deadline_s: int,
                midnight: float, rng, n_sims: int = 2000):
    """Monte Carlo a journey against observed delay distributions.

    `rides`: [{route, board_s, alight_s, board_stop_id}] in order.
    `walks`: seconds of walking after each ride (len == len(rides), last =
    egress walk). Missing a transfer costs the next route's scheduled headway.
    Returns per-sim final arrivals (seconds) and per-transfer miss shares.
    """
    import numpy as np
    n = len(rides)
    draws, tags = [], []
    for r in rides:
        dow, band = rtdata.band_for(midnight + r["board_s"])
        pool, tag = rtdata.delay_samples(r["route"], dow, band)
        if pool is None or not len(pool):
            pool = np.zeros(1)
        draws.append(rng.choice(pool, n_sims))
        tags.append(tag)
    headways = []
    for i in range(1, n):
        dow, band = rtdata.band_for(midnight + rides[i]["board_s"])
        hs = rtdata.headway_stats(rides[i]["route"], rides[i]["board_stop_id"], dow, band)
        headways.append(hs["scheduled_headway_s"] if hs else 900)

    late = np.zeros(n_sims)                      # accumulated extra lateness
    miss_share = []
    for i in range(n):
        if i > 0:
            ready = rides[i - 1]["alight_s"] + late + walks[i - 1]
            board_actual = rides[i]["board_s"] + draws[i]
            missed = ready > board_actual
            miss_share.append(float(missed.mean()))
            # made it: onward lateness is this trip's own delay;
            # missed it: wait one headway on top of being late already
            late = np.where(missed, ready - rides[i]["board_s"] + headways[i - 1],
                            draws[i])
        else:
            late = draws[i]
    finals = rides[-1]["alight_s"] + late + walks[-1]
    return finals, miss_share, tags


def _journey_to_rides(journey: dict, tt) -> tuple[list[dict], list[int], int]:
    """Split a plan_journey-style leg list into rides + trailing walks."""
    rides, walks, lead_walk = [], [], 0
    for leg in journey["legs"]:
        if leg["mode"] == "walk":
            if rides:
                walks[-1] += leg["walk_s"]
            else:
                lead_walk += leg["walk_s"]
        else:
            rides.append({"route": leg["route"],
                          "board_s": leg["board_s"], "alight_s": leg["alight_s"],
                          "board_stop_id": tt.stop_ids[leg["from"]],
                          "board_name": tt.stop_names[leg["from"]],
                          "alight_name": tt.stop_names[leg["to"]]})
            walks.append(0)
    return rides, walks, lead_walk


@mcp.tool()
@guard
def assess_journey_feasibility(
    origin: Annotated[str, Field(
        description="Journey start: a Translink GTFS stop_id or a stop name, "
                    "e.g. 'UQ Lakes station'.")],
    destination: Annotated[str, Field(
        description="Journey end: a GTFS stop_id or a stop name.")],
    arrival_deadline: Annotated[str, Field(
        description="When you must have arrived: ISO 8601, or 'HH:MM' for today. "
                    "Times without a timezone are read as Brisbane time.")],
    journey_json: Annotated[str, Field(
        description="Optional: assess an externally planned journey instead of finding "
                    "one. JSON list of ride legs in order, each "
                    "{route, board_time, alight_time} (ISO times), optional walk_s "
                    "after the leg and board_stop_id. Empty to plan internally.")] = "",
) -> dict:
    """Whether a journey will actually make a deadline, as a probability rather
    than a promise, simulated against nine days of GPS-observed delays.

    Given origin, destination and a hard arrival deadline, finds the latest
    timetabled journey that is scheduled to make it, then Monte Carlo-simulates
    it: each leg draws from the empirical delay distribution observed for that
    route at that time of day, and each transfer is tested - a missed
    connection costs the next route's scheduled headway. Returns the success
    probability, the p50/p90 simulated arrival, the weakest transfer with its
    miss probability, and leave_by. When success is below 90% and an earlier
    departure exists, a safer option is included and recommended_buffer_min
    says how much earlier to leave.

    Scheduled feasibility is not certainty: this tool exists precisely because
    timetable arithmetic overstates it. Pass journey_json to assess an
    itinerary planned by another agent instead of planning internally. Deadlines
    in the past, unknown stops, and unreachable pairs return structured
    refusals. Simulations are seeded per query, so identical calls reproduce.
    """
    now = time.time()
    deadline_ts = _parse_departure(arrival_deadline, now)
    if deadline_ts is None or not arrival_deadline.strip():
        return out_of_scope("arrival_deadline must be ISO 8601 or HH:MM.",
                            sources=FEAS_SOURCES)
    if deadline_ts <= now + 60:
        return out_of_scope(
            f"The deadline {arrival_deadline!r} is in the past or under a minute away.",
            sources=FEAS_SOURCES)

    import numpy as np
    seed = zlib.crc32(f"{origin}|{destination}|{arrival_deadline}|{journey_json}".encode())
    rng = np.random.default_rng(seed)

    service_date, deadline_s = router.service_context(deadline_ts)
    midnight = deadline_ts - deadline_s
    tt = router.timetable(service_date)

    # ---- external itinerary mode
    if journey_json.strip():
        try:
            legs = json.loads(journey_json)
            rides, walks = [], []
            for leg in legs:
                b = _parse_departure(leg["board_time"], now)
                a = _parse_departure(leg["alight_time"], now)
                rides.append({"route": str(leg["route"]),
                              "board_s": int(b - midnight), "alight_s": int(a - midnight),
                              "board_stop_id": str(leg.get("board_stop_id", "")),
                              "board_name": leg.get("board_stop", ""),
                              "alight_name": leg.get("alight_stop", "")})
                walks.append(int(leg.get("walk_s", 0)))
        except (ValueError, KeyError, TypeError) as exc:
            return out_of_scope(f"journey_json could not be parsed: {exc}",
                                sources=FEAS_SOURCES)
        finals, miss, tags = _mc_journey(rides, walks, deadline_s, midnight, rng)
        return respond(_feas_payload(rides, walks, finals, miss, tags, deadline_ts,
                                     deadline_s, midnight, None, None, external=True),
                       sources=FEAS_SOURCES)

    # ---- internal planning mode
    ends = {}
    for role, query in (("origin", origin), ("destination", destination)):
        idxs, name, candidates = router.resolve_stop(tt, query)
        if not idxs:
            return out_of_scope(f"No SEQ stop matches {query!r} for the {role}.",
                                sources=FEAS_SOURCES)
        if candidates:
            return respond({"status": "ambiguous_stop", "which": role, "query": query,
                            "best_match": name, "other_candidates": candidates},
                           sources=FEAS_SOURCES)
        ends[role] = (idxs, name)
    (src, src_name), (dst, dst_name) = ends["origin"], ends["destination"]

    # latest departure whose SCHEDULED arrival makes the deadline: walk a
    # 5-minute grid back from the deadline (each probe is a ~75 ms query)
    candidates = []
    for back in range(5, 125, 5):
        dep_s = deadline_s - back * 60
        if midnight + dep_s < now - 60:
            break
        js = router.raptor(tt, {s: 0 for s in src}, set(dst), dep_s)
        ok = [j for j in js if j["arrival_s"] <= deadline_s]
        if ok:
            best = min(ok, key=lambda j: (j["arrival_s"], j["transfers"]))
            candidates.append((dep_s, best))
            if len(candidates) >= 2:
                break
    if not candidates:
        return respond({
            "status": "no_feasible_journey",
            "origin": {"query": origin, "resolved": src_name},
            "destination": {"query": destination, "resolved": dst_name},
            "deadline": _iso(deadline_ts),
            "note": "No timetabled journey departing after now is scheduled to "
                    "arrive by the deadline (3-transfer limit).",
        }, sources=FEAS_SOURCES)

    dep_s0, journey = candidates[0]
    rides, walks, lead_walk = _journey_to_rides(journey, tt)
    if not rides:
        return out_of_scope("The only feasible connection is a walk; nothing to simulate.",
                            sources=FEAS_SOURCES)
    finals, miss, tags = _mc_journey(rides, walks, deadline_s, midnight, rng)
    payload = _feas_payload(rides, walks, finals, miss, tags, deadline_ts,
                            deadline_s, midnight, journey, lead_walk)
    payload["origin"] = {"query": origin, "resolved": src_name}
    payload["destination"] = {"query": destination, "resolved": dst_name}

    # a safer, earlier alternative when the recommended one is shaky
    if payload["recommended"]["success_probability"] < 0.9 and len(candidates) > 1:
        dep_s1, j1 = candidates[1]
        r1, w1, lw1 = _journey_to_rides(j1, tt)
        if r1:
            f1, m1, _ = _mc_journey(r1, w1, deadline_s, midnight, rng)
            payload["safer_option"] = {
                "leave_by": _iso(midnight + r1[0]["board_s"] - lw1),
                "scheduled_arrival": _iso(midnight + j1["arrival_s"]),
                "success_probability": round(float((f1 <= deadline_s).mean()), 3),
            }
            payload["recommended_buffer_min"] = int((rides[0]["board_s"] - r1[0]["board_s"]) / 60)
    return respond(payload, sources=FEAS_SOURCES)


def _feas_payload(rides, walks, finals, miss, tags, deadline_ts, deadline_s,
                  midnight, journey, lead_walk, external=False):
    import numpy as np
    prob = float((finals <= deadline_s).mean())
    weakest = None
    if miss:
        i = int(np.argmax(miss))
        weakest = {"at_stop": rides[i + 1]["board_name"] or rides[i + 1]["board_stop_id"],
                   "from_route": rides[i]["route"], "to_route": rides[i + 1]["route"],
                   "miss_probability": round(miss[i], 3)}
    return {
        "status": "ok",
        "deadline": _iso(deadline_ts),
        "assessed": "external itinerary" if external else "latest feasible timetabled journey",
        "recommended": {
            "leave_by": _iso(midnight + rides[0]["board_s"] - (lead_walk or 0)),
            "legs": [{"route": r["route"],
                      "board": f'{r["board_name"]} {_iso(midnight + r["board_s"])[11:16]}',
                      "alight": f'{r["alight_name"]} {_iso(midnight + r["alight_s"])[11:16]}'}
                     for r in rides],
            "scheduled_arrival": _iso(midnight + (journey["arrival_s"] if journey
                                                  else rides[-1]["alight_s"] + walks[-1])),
            "success_probability": round(prob, 3),
            "p50_arrival": _iso(midnight + float(np.percentile(finals, 50))),
            "p90_arrival": _iso(midnight + float(np.percentile(finals, 90))),
            "weakest_transfer": weakest,
        },
        "delay_strata_used": tags,
        "n_simulations": len(finals),
        "method": "Monte Carlo over geofence-observed delay distributions; "
                  "a missed transfer costs the next route's scheduled headway",
    }


# assess_journey_feasibility completes the five-tool inventory.


if __name__ == "__main__":
    mcp.run(transport="streamable-http", host="0.0.0.0",
            port=int(os.environ.get("PORT", "8001")))

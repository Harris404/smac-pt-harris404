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
    plan_journey                planned - Week 5-6
    assess_journey_feasibility  planned - Week 5-6
"""
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Annotated

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mcp.server import MCPServer
from pydantic import Field

import common
import data
import rtdata
from smac import BRISBANE_TZ, check_identity, guard, out_of_scope, respond, seconds

AGENT_NAME = "smac-pt-reliability"   # TODO: confirm slot at Week 3 scoping
VERSION = "0.4.0"

check_identity(AGENT_NAME, VERSION)
mcp = MCPServer(name=AGENT_NAME, version=VERSION)

# geocode=False: all five domain-tool slots are reserved for this agent's own
# capabilities, and none of them takes a raw lat/lon.
common.register(mcp, agent_name=AGENT_NAME, version=VERSION,
                data_sources=[rtdata.RT_LICENCE, data.GTFS_LICENCE, rtdata.ARCHIVE_NOTE],
                geocode=False)

SOURCES = [rtdata.RT_LICENCE, rtdata.ARCHIVE_NOTE]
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

    prediction_stability (0.0-1.0, interim v0 definition) is the share of this
    route's tracked predictions over the last 15 minutes that did not move by
    more than 60 seconds. 1.0 means predictions are currently settled; below
    ~0.5 the feed is revising this service heavily and even p90 should be
    treated with caution.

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
        "method": "empirical residual quantiles v0; last prediction before "
                  "arrival stands in for the realised arrival",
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


# TODO Week 5-6: plan_journey, assess_journey_feasibility,
#                get_headway_regularity, check_service_alerts.


if __name__ == "__main__":
    mcp.run(transport="streamable-http", host="0.0.0.0",
            port=int(os.environ.get("PORT", "8001")))

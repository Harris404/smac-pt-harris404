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
import crowding
import data
import router
import rtdata
from smac import BRISBANE_TZ, check_identity, guard, out_of_scope, respond, seconds

AGENT_NAME = "smac-pt-reliability"   # TODO: confirm slot at Week 3 scoping
VERSION = "0.10.0"

check_identity(AGENT_NAME, VERSION)
mcp = MCPServer(name=AGENT_NAME, version=VERSION)

# geocode=False: all five domain-tool slots are reserved for this agent's own
# capabilities, and none of them takes a raw lat/lon.
common.register(mcp, agent_name=AGENT_NAME, version=VERSION,
                data_sources=[rtdata.RT_LICENCE, data.GTFS_LICENCE, rtdata.ARCHIVE_NOTE],
                geocode=False)

SOURCES = [rtdata.RT_LICENCE, rtdata.ARCHIVE_NOTE, data.GTFS_LICENCE, *crowding.SOURCES]
LIVE_HORIZON_S = 20 * 60      # feed predicts reliably this far ahead
LOOKUP_METHOD = "lookup v1: empirical residual quantiles per route x day type x band x horizon"

# The served residual model warms its live feature state from the archive in the
# background; until it is ready the tools answer with the lookup quantiles.
rtdata.model_warmup()


def _ensure_timetable_index() -> None:
    """A fresh clone has no GTFS index. Build it from Translink's current package on the
    first start (a 28 MB download, about ten seconds), so plan_journey and the stop and
    route resolution work without any step beyond `docker compose up`. If the download
    fails the agent still starts: the tools then decline with out_of_scope and health
    says the timetable is missing."""
    import reconstruct
    if router.GTFS_DB.exists():
        return
    try:
        print("no GTFS index yet: downloading Translink's package and building it", flush=True)
        reconstruct.build_gtfs_index(download=True)
    except Exception as exc:                                             # noqa: BLE001 - start anyway
        print(f"GTFS index not built ({type(exc).__name__}: {exc}); timetable tools will decline", flush=True)


_ensure_timetable_index()
FEAS_SOURCES = [rtdata.ARCHIVE_NOTE, data.GTFS_LICENCE]
HEADWAY_SOURCES = [rtdata.ARCHIVE_NOTE, data.GTFS_LICENCE, rtdata.RT_LICENCE]


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(int(ts), BRISBANE_TZ).isoformat()


_stop_names: dict[str, str] = {}


def _stop_arg(tt, stop_id: str) -> tuple[list[str], str | None, list[str]]:
    """A stop argument may be a GTFS stop_id or a stop name.

    Returns (platform ids, resolved name, candidate names). An agent that has
    only tool descriptions to go on has no way to learn a platform id, so a
    name seeds the whole interchange (router.resolve_stop); an ambiguous name
    comes back as candidates; a numeric id is taken as given, even when the
    current package no longer lists it."""
    sid = str(stop_id).strip()
    if not sid or sid.isdigit() or sid in tt.idx:
        return ([sid] if sid else []), _stop_name(sid) if sid else None, []
    idxs, name, cands = router.resolve_stop(tt, sid)
    return [tt.stop_ids[i] for i in idxs], name, cands


def _routes_at(tt, stop_id: str) -> set[str]:
    """Route short names the day's timetable runs through one platform."""
    i = tt.idx.get(stop_id)
    if i is None:
        return set()
    return {str(tt.pat_route[p[0] if isinstance(p, (tuple, list)) else p]).upper() for p in tt.stop_pats.get(i, [])}


def _ambiguous(query: str, resolved: str | None, candidates: list[str], sources: list) -> dict:
    return {"status": "ambiguous_stop", "query": query, "resolved": resolved, "candidates": candidates,
            "reason": "the stop name matches several places; repeat the call with one of the candidates or a stop_id",
            "sources": sources}


def _stop_name(stop_id: str) -> str | None:
    """Stop name from GTFS stops.txt; first call warms the cached archive.
    Translink republishes GTFS every day or two and drops stop ids (300018
    'Burleigh Heads station' left stops.txt on 7 Sep 2026 while its platforms
    stayed), so an id the current package no longer lists is resolved from the
    multi-package GTFS index that the timetable itself is built from."""
    if not _stop_names:
        try:
            for row in data.gtfs_table("stops.txt"):
                _stop_names[row["stop_id"]] = row["stop_name"]
        except Exception:
            pass                               # name is a nicety, never a failure
    name = _stop_names.get(stop_id)
    if name is None:
        try:
            import sqlite3
            cx = sqlite3.connect(f"file:{router.GTFS_DB}?mode=ro", uri=True, timeout=5)
            row = cx.execute("SELECT name FROM stops WHERE stop_id = ?", (stop_id,)).fetchone()
            cx.close()
            if row:
                _stop_names[stop_id] = name = row[0]
        except Exception:
            return None
    return name


@mcp.tool()
@guard
def get_arrival_prediction(
    stop_id: Annotated[str, Field(
        description="The stop: a Translink GTFS stop_id (e.g. '11501' for UQ Lakes stop A) or a stop "
                    "name as passengers say it (e.g. 'UQ Lakes station', 'King George Square'). A name "
                    "covers every platform of that interchange; an ambiguous name returns candidates "
                    "(status ambiguous_stop) to choose from.")],
    route: Annotated[str, Field(
        description="Route short name as shown to passengers, e.g. '66', 'M2', '199', 'L1'. "
                    "Not the internal GTFS route_id.")],
) -> dict:
    """Predicted arrivals for a bus route at a stop, as a calibrated range rather
    than a single time, with a measure of how unstable the prediction currently is.

    For each upcoming arrival this returns the operator's live prediction plus
    p10/p50/p90 arrival estimates: quantiles of the residual of the operator's
    own prediction from a LightGBM quantile model (trained on the author's
    archive, 18 Aug 2026 onward) computed on live features - the bus's own
    position and pace, its confirmed progress at the stops it has already
    passed, how this very prediction has been revised, the stop's recent feed
    activity, the route's disruption alerts and rail exposure, the weather -
    then calibrated by conformal shifts per stop-density x horizon group that
    are refitted every day on the newest complete service days. Per arrival,
    interval_method names the method and calibration_group the group; the
    response's model block reports the model state and when its shifts were
    fitted. Where the model declines - a route's first stop, a horizon beyond
    60 minutes, a stop outside the modelled bus network, a state still warming
    up - the archive's route x day type x band x horizon lookup answers instead
    and interval_method says so. On five untouched days (2-6 Sep 2026) the
    model's median was 27% closer to the observed arrival than the operator's
    prediction and its 80% interval covered 80% at every density and horizon
    after calibration (75% raw). Plan against p90 when being late is costly;
    p50 is the median outcome; p10 is the earliest plausible arrival - the
    case for hurrying.

    prediction_stability (0.0-1.0) is exp(-mean |revision| / 120 s) over the
    last 15 minutes of this route's tracked predictions: 1.0 means predictions
    are not moving; around 0.5 the average revision is already two minutes, the
    feed is rewriting this service heavily, and even p90 should be treated
    with caution. This magnitude-based form was selected empirically - it
    ranks realised prediction error better than revision-count or span-share
    alternatives in the nine-day archive study.

    The response is state-aware, not just a forecast. scheduled_next lists the
    timetabled services at this stop and its sibling platforms for the next
    hour, each with a feed_status: "predicted" (the feed is tracking it),
    "cancelled" (the operator marked the trip CANCELED), "missing" (the trip
    should already be on the road but the feed has stopped predicting it - the
    bus that vanished; vehicle_last_seen_s_ago says when its vehicle was last
    in the feed, null if not in the last 15 minutes), "passed" (the feed still
    tracks the trip but this stop is behind it - it went through early),
    "not_yet_published" (the trip has not started and is not in the feed yet:
    most trips are published well ahead - 85% at least 10 minutes before
    departure on 1 Sep 2026 - but at a tight-turnaround terminus such as the
    M2 at UQ Lakes a third appear later and one in ten only after the
    scheduled time, so there it is routine) or "beyond_live_horizon". missing_from_feed repeats the cancelled and missing
    ones. active_alerts carries any current disruption notice naming this
    route or stop, and network_wide_alerts any current notice that names no
    route at all (a network-wide strike), so an absence can be explained
    rather than left as a mystery. Per arrival,
    revision_trail shows how that specific prediction has moved in the last 15
    minutes (a delayed bus just revised back to on time shows a negative
    last_change_s), vehicle shows whether its vehicle has been dropping out of
    the feed and reappearing, and terminating flags a trip that ends at this
    stop. timetable_coverage says how many of this route's live trips the GTFS
    index recognises; when stale is true the schedule comparison is unreliable.

    At a route's first stop the feed's time is the timetable restated (47% of
    archived origin predictions equal the schedule to the second), so there the
    response adds origin_departure - how departures of this route at this stop
    have actually behaved (on_time_share within 1 min early / 5 min late, and
    observed departure-delay quantiles) - and p10/p50/p90 for that arrival are
    built from the observed departure distribution, not mid-route residuals.

    Covers South East Queensland bus services in the Translink GTFS-Realtime
    feed. Not a journey planner: it does not choose routes or handle transfers.
    Each arrival also states its prediction_basis - "vehicle_tracked" (a vehicle
    reported a position within the last 150 s), "vehicle_assigned_not_reporting"
    or "schedule_only" (no vehicle published: the time is the timetable restated)
    - and ghost_risk: the share of archived predictions in the same route /
    time / horizon / tracked stratum that were never followed by an observed
    arrival (share, n, stratum; note when the route cannot be verified). It is an
    upper bound on true no-shows: a stop the geofence misses counts too, so even a
    tracked bus five minutes out shows about 12% - read the untracked rates against it.
    Timetabled trips not yet published carry the untracked ghost_risk too.
    Every scheduled and live entry also carries crowding, how full a bus of this
    route usually is when it leaves this stop in this time band: typical_on_board
    (people on board, from Translink's go-card origin-destination trips laid along
    the route and divided by the timetable's trips in the band, a band average that
    runs about a tenth low), typical_per_seat against 45 seats, tracker_level
    (Translink's Service Capacity Tracker: 0 space, 1 some, 2 limited, averaged
    over the band), and p_no_seat with level seats_likely / may_have_to_stand /
    likely_crowded from a model trained on Sydney's occupancy feed, because the SEQ
    feed publishes none, using only what both cities can observe: the service's
    headway, the live gap to the bus ahead, time of day and position along the
    route. In Brisbane the model's ranking agrees with the tracker (Spearman about
    +0.3 over 60,000 route-stop-quarter cells, +0.35 within a stop); its level is
    set by matching the tracker's shares, an assumption rather than a measurement.
    All of it describes typical conditions, not a live count; basis lists what each
    number rests on. A terminating trip says so instead, since nobody boards it.

    Status "ok" means live predictions exist; "scheduled_but_absent" means a
    due service is cancelled or missing; "no_live_prediction_yet" means the
    timetabled services have not been published to the feed yet;
    "no_service_scheduled" means nothing is timetabled in the next hour -
    normal outside service hours.
    """
    stop_id = str(stop_id).strip()
    route_key = route.strip().upper()
    now = time.time()

    # Timetable context first: the stop's sibling platforms decide what to
    # look for in the feed, and the day's trip set grounds the comparison.
    service_date, now_s = router.service_context(now)
    tt = router.timetable(service_date)
    ids, resolved, candidates = _stop_arg(tt, stop_id)
    if not ids:
        return out_of_scope(f"stop {stop_id!r} is neither a GTFS stop_id nor a stop name in the "
                            "Translink SEQ index", sources=SOURCES)
    if candidates:
        return _ambiguous(stop_id, resolved, candidates, SOURCES)
    stop_id = ids[0]
    cluster = router.stop_cluster(tt, stop_id) if len(ids) == 1 else ids     # a name already seeds the interchange
    upcoming_all = rtdata.live_arrivals(cluster, route_key, limit=50)
    arrivals = upcoming_all[:3]
    stab = rtdata.stability(route_key, stop_id)
    scheduled = tt.next_departures(cluster, route_key, now_s, horizon_s=3600)
    midnight = now - now_s
    cancelled = rtdata.live_cancelled(route_key)
    live_ids = {a["trip_id"] for a in upcoming_all}
    live_route = rtdata.live_trips(route_key)          # every trip the feed carries
    known = sum(1 for t in live_route if t in tt.trip_ids)
    stale = len(live_route) >= 5 and known < 0.8 * len(live_route)

    sched_out, missing = [], []
    for s in scheduled:
        entry = {"trip_id": s["trip_id"], "stop_id": s["stop_id"],
                 "scheduled": _iso(midnight + s["dep_s"])}
        if s["trip_id"] in live_ids:
            fs = "predicted"
        elif s["trip_id"] in cancelled:
            fs = "cancelled"
        elif s["trip_id"] in live_route:
            fs = "passed"                     # feed trims stops already served
        elif s["dep_s"] - now_s > LIVE_HORIZON_S:
            fs = "beyond_live_horizon"
        elif s["origin_dep_s"] > now_s - 120:
            fs = "not_yet_published"          # has not left its first stop
        else:
            fs = "missing"                    # due on the road, feed silent
            entry["vehicle_last_seen_s_ago"] = rtdata.vehicle_continuity(
                s["trip_id"])["last_seen_s_ago"]
        entry["feed_status"] = fs
        entry["crowding"] = _crowding(tt, cluster, route_key, s["trip_id"], s["stop_id"], midnight + s["dep_s"])
        if fs in ("not_yet_published", "missing"):
            # no vehicle is reporting for this trip: quote the archive's ghost rate for
            # untracked predictions of this route at this horizon
            entry["ghost_risk"] = rtdata.ghost_risk(route_key, midnight + s["dep_s"],
                                                    max(s["dep_s"] - now_s, 30), tracked=False)
        sched_out.append(entry)
        if fs in ("cancelled", "missing"):
            missing.append(entry)
    alerts = [{"cause": al["cause"], "effect": al["effect"], "header": al["header"]}
              for al in rtdata.live_alerts(route_key, stop_id) if al["active_now"]][:3]
    network_alerts = [{"cause": al["cause"], "effect": al["effect"], "header": al["header"]}
                      for al in rtdata.live_alerts()
                      if al["active_now"] and not al["routes"] and not al["stops"]][:3]

    if not arrivals and not scheduled:
        known_q = rtdata.residual_quantiles(route_key, now, 600)
        if (known_q is None or known_q["stratum"] == "network") and stab is None:
            return out_of_scope(
                f"Route {route_key!r} is not present in the live feed, the timetable "
                "at this stop, or the observation archive; it may not be a SEQ bus route.",
                sources=SOURCES)

    common = {
        "stop_id": stop_id,
        "stop_name": _stop_name(stop_id),
        "stops_considered": cluster,
        "route": route_key,
        "scheduled_next": sched_out[:6],
        "missing_from_feed": missing,
        "active_alerts": alerts,
        "network_wide_alerts": network_alerts,
        "prediction_stability": stab,
        "timetable_coverage": {"live_trips": len(live_route), "known_to_timetable": known,
                               "stale": stale,
                               "index_built": _iso(tt.built_at) if tt.built_at else None},
        "queried_at": _iso(now),
    }
    origin_ids = [s["stop_id"] for s in scheduled if s.get("is_origin")] + \
                 [a["stop_id"] for a in upcoming_all if a["stop_seq"] == 1]
    if origin_ids:
        _, ostats = rtdata.origin_departure_stats(route_key, origin_ids[0])
        common["origin_departure"] = {
            "note": (f"This is the first stop of route {route_key}. The live time shown "
                     "here is the timetable restated, not a prediction: judge it by how "
                     "departures of this route have actually behaved (on_time_share is "
                     "within 1 min early / 5 min late; q10/q50/q90 are observed departure "
                     "delays in seconds)."),
            **(ostats or {"n": 0, "stratum": None}),
        }
    stale_note = (f"; the GTFS index recognises only {known} of this route's "
                  f"{len(live_route)} live trips, so the schedule comparison may be unreliable"
                  if stale else "")

    if not arrivals:
        if missing:
            status = "scheduled_but_absent"
            note = ("Timetabled services are due but the live feed is not predicting "
                    "them" + (" - see active_alerts" if alerts else ""))
        elif scheduled:
            status = "no_live_prediction_yet"
            note = ("Timetabled services exist but the feed has not published predictions "
                    "for them yet (a trip is normally listed once a vehicle is assigned)")
        else:
            status = "no_service_scheduled"
            note = "Nothing is timetabled at this stop in the next hour"
        return respond({**common, "status": status, "upcoming": [],
                        "note": note + stale_note}, sources=SOURCES)

    upcoming = []
    used_model = False
    ahead = sorted(upcoming_all, key=lambda r: r["pred_arrival"])          # live gap to the bus ahead
    live_gap = {b["trip_id"]: b["pred_arrival"] - a_["pred_arrival"] for a_, b in zip(ahead, ahead[1:])}
    for a in arrivals:
        horizon = a["pred_arrival"] - now
        entry = {
            "trip_id": a["trip_id"],
            "stop_id": a["stop_id"],
            "predicted_arrival": _iso(a["pred_arrival"]),
            "horizon_s": seconds(max(horizon, 0)),
            "operator_delay_s": a["delay_s"],
            "time_kind": a.get("time_kind", "arrival"),
            "stop_skipped": a.get("skipped", False),
            "terminating": a.get("terminating", False),
            "crowding": _crowding(tt, cluster, route_key, a["trip_id"], a["stop_id"], a["pred_arrival"],
                                  live_gap.get(a["trip_id"]), a.get("terminating", False)),
        }
        if a["stop_seq"] == 1:
            # First stop of the trip: the feed's time here is the timetable
            # restated, so the honest spread is what departures actually do.
            _, q = rtdata.origin_departure_stats(route_key, a["stop_id"],
                                                 *rtdata.band_for(a["pred_arrival"]))
            entry["origin_stop"] = True
        else:
            # the served residual model on live features; the lookup where it declines
            q = rtdata.model_quantiles(a, now) or rtdata.residual_quantiles(route_key, a["pred_arrival"], horizon)
        if q:
            entry.update({
                "p10": _iso(a["pred_arrival"] + q["q10"]),
                "p50": _iso(a["pred_arrival"] + q["q50"]),
                "p90": _iso(a["pred_arrival"] + q["q90"]),
                "n_observations": q["n"],
                "stratum": q["stratum"],
            })
            if a["stop_seq"] == 1:
                entry["departure_on_time_share"] = q["on_time_share"]
                entry["interval_method"] = "observed departure-delay distribution at this origin"
            elif "group" in q:
                entry["interval_method"] = q["method"]
                entry["calibration_group"] = q["group"]
                entry["raw_quantiles_s"] = q["raw"]
                used_model = True
            else:
                entry["interval_method"] = LOOKUP_METHOD
        trail = rtdata.trip_trail(a["trip_id"], a["stop_seq"])
        if trail["last_change_at"]:
            trail["last_change_at"] = _iso(trail["last_change_at"])
        entry["revision_trail"] = trail
        veh = rtdata.vehicle_continuity(a["trip_id"])
        entry["vehicle"] = veh
        # What is this prediction standing on? A vehicle reporting positions, a vehicle
        # assigned but silent, or nothing but the timetable. Archived predictions with
        # no tracked vehicle ran +230 s late on average against +87 s for tracked ones
        # (26 Aug 2026), and they are the ones that turn into ghosts.
        reporting = veh["last_seen_s_ago"] is not None and veh["last_seen_s_ago"] <= 150
        assigned = bool(a.get("vehicle_id"))
        basis = ("vehicle_tracked" if reporting else
                 "vehicle_assigned_not_reporting" if assigned else "schedule_only")
        entry["prediction_basis"] = basis
        entry["vehicle_id_published"] = assigned
        entry["ghost_risk"] = rtdata.ghost_risk(route_key, a["pred_arrival"], max(horizon, 30), tracked=reporting)
        upcoming.append(entry)

    model = rtdata.model_status()
    return respond({
        **common,
        "status": "ok",
        "upcoming": upcoming,
        "note": stale_note[2:] if stale else None,
        "method": (("LightGBM residual quantiles on live features + density x horizon CQR, "
                    "shifts refitted daily (residual = geofence-observed arrival - prediction)")
                   if used_model else
                   "empirical residual quantiles v1 (prediction vs geofence-observed arrival)")
                  + "; timetable comparison from the current GTFS index",
        "model": {k: model.get(k) for k in ("state", "state_age_s", "shifts", "model_trained_on", "reason", "error")
                  if model.get(k) is not None},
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

    Filters match alerts that NAME the route or stop. Notices that name no
    route or stop at all (a network-wide strike, a fare-system outage) are
    returned separately as network_wide_alerts on every filtered query, so a
    route with n_matched of 0 is not mistaken for an undisturbed one during a
    network-wide disruption. n_matched of 0 with an empty network_wide_alerts
    means no alert touches that route or stop - normal, and good news. Use
    get_arrival_prediction for delay estimates; this tool is for planned or
    declared disruptions, including industrial action.
    """
    rk, sid = route.strip().upper(), str(stop_id).strip()
    matched = rtdata.live_alerts(rk, sid)
    if active_only:
        matched = [a for a in matched if a["active_now"]]
    matched.sort(key=lambda a: (not a["active_now"], a["effect"]))
    payload = {
        "route": rk or None,
        "stop_id": sid or None,
        "active_only": active_only,
        "n_matched": len(matched),
        "alerts": matched[:15],
        "queried_at": _iso(time.time()),
    }
    if rk or sid:
        network = [a for a in rtdata.live_alerts()
                   if not a["routes"] and not a["stops"]
                   and (a["active_now"] or not active_only)]
        network.sort(key=lambda a: (not a["active_now"], a["effect"]))
        payload["network_wide_alerts"] = [
            {k: a[k] for k in ("id", "cause", "effect", "header", "active_period", "active_now")}
            for a in network[:5]]
        payload["n_network_wide"] = len(network)
    return respond(payload, sources=[rtdata.ALERTS_LICENCE])


def _crowding(tt, cluster, route_key, trip_id, stop_id, when_ts, hw_obs_s=None, terminating=False) -> dict:
    """The crowding field for one bus at one stop; never lets its data problems break the tool."""
    try:
        ctx = tt.stop_context(cluster, route_key, trip_id)
        return crowding.estimate(route_key, stop_id, when_ts, ctx, hw_obs_s, terminating)
    except Exception as ex:                                             # a missing table, a bad row
        return {"status": "unavailable", "reason": f"{type(ex).__name__}: {ex}"[:100]}


@mcp.tool()
@guard
def get_headway_regularity(
    stop_id: Annotated[str, Field(
        description="The stop: a Translink GTFS stop_id (e.g. '11501' for UQ Lakes stop A) or a stop "
                    "name (e.g. 'UQ Lakes station'); a name is resolved to the platform of that "
                    "interchange the route actually serves, an ambiguous name returns candidates.")],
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

    service_date, _ = router.service_context(now)
    tt = router.timetable(service_date)
    ids, resolved, candidates = _stop_arg(tt, stop_id)
    if not ids:
        return out_of_scope(f"stop {stop_id!r} is neither a GTFS stop_id nor a stop name in the "
                            "Translink SEQ index", sources=HEADWAY_SOURCES)
    if candidates:
        return _ambiguous(stop_id, resolved, candidates, HEADWAY_SOURCES)
    if len(ids) > 1:
        # headways are per platform: take the one this route's timetable serves
        served = [s for s in ids if route_key in _routes_at(tt, s)]
        stop_id = (served or ids)[0]
    else:
        stop_id = ids[0]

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
        if r.get("is_origin"):
            # boarding at the trip's first stop: what matters is how departures
            # behave there, not mid-route arrival delay
            o_pool, o_stats = rtdata.origin_departure_stats(r["route"], r.get("board_stop_id", ""),
                                                            dow, band)
            if o_pool is not None:
                pool, tag = o_pool, o_stats["stratum"]
        if pool is None or not len(pool):
            pool = np.zeros(1)
        live = r.get("live") or {}
        if live.get("status") == "predicted":
            # The operator's live prediction for this very trip, spread by the
            # empirical error of such predictions at this horizon - replaces
            # the route's historical delay pool for legs the feed can see.
            d = (live["pred_s"] - r["board_s"]) + _residual_draws(live["quantiles"], n_sims, rng)
            tag = f"live:{live['quantiles']['stratum']}"
            p = live.get("no_show", {}).get("probability", 0.0)
            if p >= 0.005:
                # the promised bus never comes: wait one scheduled headway for the next
                # one, which then runs with the route's usual delay
                noshow = rng.random(n_sims) < p
                d = np.where(noshow, live.get("headway_s", 900) + rng.choice(pool, n_sims), d)
                tag += f"+noshow{p:.3f}"
        elif live.get("status") in ("cancelled", "passed", "no_service"):
            # This trip will not carry you: wait one scheduled headway for the
            # next one, which then runs with the route's usual delay.
            d = live.get("headway_s", 900) + rng.choice(pool, n_sims)
            tag = f"{tag}+{live['status']}"
        else:
            d = rng.choice(pool, n_sims)
        draws.append(d)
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
            rides.append({"route": leg["route"], "trip_id": leg.get("trip_id"),
                          "is_origin": leg.get("board_pos") == 0,
                          "board_s": leg["board_s"], "alight_s": leg["alight_s"],
                          "board_stop_id": tt.stop_ids[leg["from"]],
                          "board_name": tt.stop_names[leg["from"]],
                          "alight_name": tt.stop_names[leg["to"]]})
            walks.append(0)
    return rides, walks, lead_walk


def _residual_draws(q: dict, n: int, rng):
    """Samples from the piecewise-linear inverse CDF through (0.1, q10),
    (0.5, q50), (0.9, q90), with the tails extended linearly to 0 and 1."""
    import numpy as np
    q10, q50, q90 = q["q10"], q["q50"], q["q90"]
    xp = [0.0, 0.1, 0.5, 0.9, 1.0]
    fp = [q10 - (q50 - q10), q10, q50, q90, q90 + (q90 - q50)]
    return np.interp(rng.random(n), xp, fp)


def _live_condition(rides: list[dict], midnight: float, now: float) -> bool:
    """Attach the live state of every planned leg: the feed's prediction for
    the planned trip (with its error quantiles), or the reason there is none
    (cancelled, already gone, route under NO_SERVICE, not published yet), plus
    any active alert naming the route. Returns True if any leg's simulation
    will be conditioned on the feed rather than on history alone."""
    any_live = False
    for r in rides:
        route, tid = r["route"], r.get("trip_id")
        board_ts = midnight + r["board_s"]
        active = [a for a in rtdata.live_alerts(route) if a["active_now"]]
        r["alerts"] = [{"effect": a["effect"], "header": a["header"]} for a in active[:2]]
        live = {"status": "beyond_live_horizon" if board_ts - now > LIVE_HORIZON_S
                else "not_in_feed"}
        if any(a["effect"] == "NO_SERVICE" and not a["stops"] for a in active):
            live = {"status": "no_service"}
        elif tid and tid in rtdata.live_cancelled(route):
            live = {"status": "cancelled"}
        else:
            rows = (rtdata.live_arrivals([r["board_stop_id"]], route, limit=50)
                    if r.get("board_stop_id") else [])
            hit = next((x for x in rows if tid and x["trip_id"] == tid), None)
            if hit is None and not tid:            # external itinerary without ids
                hit = min((x for x in rows if abs(x["pred_arrival"] - board_ts) <= 300),
                          key=lambda x: abs(x["pred_arrival"] - board_ts), default=None)
            if hit is not None:
                if hit["stop_seq"] == 1:            # origin: departure behaviour, not residuals
                    r["is_origin"] = True
                    _, q = rtdata.origin_departure_stats(route, hit["stop_id"],
                                                         *rtdata.band_for(hit["pred_arrival"]))
                else:
                    q = (rtdata.model_quantiles(hit, now)
                         or rtdata.residual_quantiles(route, hit["pred_arrival"], hit["pred_arrival"] - now))
                q = q or {"q10": 0, "q50": 0, "q90": 0, "n": 0, "stratum": "none"}
                live = {"status": "predicted", "pred_s": hit["pred_arrival"] - midnight,
                        "operator_delay_s": hit["delay_s"], "quantiles": q,
                        "trip_id": hit["trip_id"]}
                # Will the promised bus come at all? Predictions without a reporting vehicle
                # vanish far more often than tracked ones (ghost_study.py: 82% vs 12% within
                # 5 min). The excess over the tracked rate of the same stratum is the no-show
                # probability the simulation draws; a tracked bus draws none - its own 12%
                # is mostly reconstruction blind spots, not buses that never came.
                veh = rtdata.vehicle_continuity(hit["trip_id"])
                reporting = veh["last_seen_s_ago"] is not None and veh["last_seen_s_ago"] <= 150
                horizon = max(hit["pred_arrival"] - now, 30)
                gr = rtdata.ghost_risk(route, hit["pred_arrival"], horizon, tracked=reporting)
                gr_t = gr if reporting else rtdata.ghost_risk(route, hit["pred_arrival"], horizon, tracked=True)
                p = 0.0
                if gr and gr_t and gr.get("share") is not None and gr_t.get("share") is not None:
                    p = max(gr["share"] - gr_t["share"], 0.0)
                live["no_show"] = {"probability": round(p, 3), "ghost_risk": gr,
                                   "prediction_basis": ("vehicle_tracked" if reporting else
                                                        "vehicle_assigned_not_reporting" if hit.get("vehicle_id")
                                                        else "schedule_only")}
            elif tid and tid in rtdata.live_trips(route):
                live = {"status": "passed"}
        if (live["status"] in ("cancelled", "passed", "no_service")
                or live.get("no_show", {}).get("probability", 0.0) > 0):
            dow, band = rtdata.band_for(board_ts)
            hs = rtdata.headway_stats(route, r.get("board_stop_id", ""), dow, band)
            live["headway_s"] = hs["scheduled_headway_s"] if hs else 900
        r["live"] = live
        any_live |= live["status"] in ("predicted", "cancelled", "passed", "no_service")
    return any_live


@mcp.tool()
@guard
def assess_journey_feasibility(
    origin: Annotated[str, Field(
        description="Journey start: a Translink GTFS stop_id or a stop name, "
                    "e.g. 'UQ Lakes station'.")],
    destination: Annotated[str, Field(
        description="Journey end: a GTFS stop_id or a stop name.")],
    arrival_deadline: Annotated[str, Field(
        description="When you must have arrived: ISO 8601, or 'HH:MM' for today (tomorrow if "
                    "that time has already passed). Times without a timezone are Brisbane time.")],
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

    The simulation is conditioned on the live feed where it can be. A leg
    whose trip the feed is already predicting uses that prediction, spread by
    the empirical error of such predictions at that horizon, instead of the
    route's historical delay pool; a leg whose trip is cancelled, already
    gone, or on a route under a route-wide NO_SERVICE alert is simulated as
    waiting one scheduled headway for the next service; routes under
    NO_SERVICE are not planned through at all (routes_avoided). A predicted
    leg whose bus has no vehicle reporting positions is also simulated as a
    possible no-show: with no_show_probability - the archived excess of
    never-observed predictions without a tracked vehicle over those with one,
    in the same route / time / horizon stratum (82% against 12% within five
    minutes, so about 70%) - the bus never comes and the leg waits one
    scheduled headway; a tracked bus draws no no-show. Each leg reports its
    live status, prediction_basis, no_show_probability and any active alert
    naming its route, and live_conditioned says whether the feed shaped the
    result.

    Scheduled feasibility is not certainty: this tool exists precisely because
    timetable arithmetic overstates it. Pass journey_json to assess an
    itinerary planned by another agent instead of planning internally (include
    trip_id per leg to let the feed be matched exactly). Deadlines in the past,
    unknown stops, and unreachable pairs return structured refusals.
    Simulations are seeded per query, so identical calls reproduce.
    """
    now = time.time()
    deadline_ts = _parse_departure(arrival_deadline, now)
    if deadline_ts is None or not arrival_deadline.strip():
        return out_of_scope("arrival_deadline must be ISO 8601 or HH:MM.",
                            sources=FEAS_SOURCES)
    rolled = False
    if deadline_ts <= now + 60 and len(arrival_deadline.strip()) <= 5:
        deadline_ts += 86400                     # 'HH:MM' already past today = tomorrow
        rolled = True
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
                rides.append({"route": str(leg["route"]).upper(),
                              "trip_id": leg.get("trip_id"),
                              "board_s": int(b - midnight), "alight_s": int(a - midnight),
                              "board_stop_id": str(leg.get("board_stop_id", "")),
                              "board_name": leg.get("board_stop", ""),
                              "alight_name": leg.get("alight_stop", "")})
                walks.append(int(leg.get("walk_s", 0)))
        except (ValueError, KeyError, TypeError) as exc:
            return out_of_scope(f"journey_json could not be parsed: {exc}",
                                sources=FEAS_SOURCES)
        live = _live_condition(rides, midnight, now)
        finals, miss, tags = _mc_journey(rides, walks, deadline_s, midnight, rng)
        payload = _feas_payload(rides, walks, finals, miss, tags, deadline_ts,
                                deadline_s, midnight, None, None, external=True)
        payload["live_conditioned"] = live
        if rolled:
            payload["deadline_note"] = "HH:MM had already passed today; read as tomorrow"
        return respond(payload, sources=FEAS_SOURCES + ([rtdata.RT_LICENCE] if live else []))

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

    # Routes under a route-wide NO_SERVICE alert right now are not boarded.
    no_service = {}
    for a in rtdata.live_alerts():
        if a["active_now"] and a["effect"] == "NO_SERVICE" and not a["stops"]:
            for rk in a["routes"]:
                no_service.setdefault(rk, a["header"])

    # latest departure whose SCHEDULED arrival makes the deadline: walk a
    # 5-minute grid back from the deadline (each probe is a ~75 ms query)
    candidates = []
    for back in range(5, 125, 5):
        dep_s = deadline_s - back * 60
        if midnight + dep_s < now - 60:
            break
        js = router.raptor(tt, {s: 0 for s in src}, set(dst), dep_s,
                           exclude_routes=set(no_service))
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
    live = _live_condition(rides, midnight, now)
    finals, miss, tags = _mc_journey(rides, walks, deadline_s, midnight, rng)
    payload = _feas_payload(rides, walks, finals, miss, tags, deadline_ts,
                            deadline_s, midnight, journey, lead_walk)
    payload["origin"] = {"query": origin, "resolved": src_name}
    payload["destination"] = {"query": destination, "resolved": dst_name}
    payload["live_conditioned"] = live
    if rolled:
        payload["deadline_note"] = "HH:MM had already passed today; read as tomorrow"
    if no_service:
        payload["routes_avoided"] = [{"route": rk, "alert": h} for rk, h in no_service.items()]

    # a safer, earlier alternative when the recommended one is shaky
    if payload["recommended"]["success_probability"] < 0.9 and len(candidates) > 1:
        dep_s1, j1 = candidates[1]
        r1, w1, lw1 = _journey_to_rides(j1, tt)
        if r1:
            _live_condition(r1, midnight, now)
            f1, m1, _ = _mc_journey(r1, w1, deadline_s, midnight, rng)
            p1 = round(float((f1 <= deadline_s).mean()), 3)
            option = {
                "leave_by": _iso(midnight + r1[0]["board_s"] - lw1),
                "scheduled_arrival": _iso(midnight + j1["arrival_s"]),
                "success_probability": p1,
                "legs": [{"route": r["route"], "live": _live_summary(r.get("live"), midnight)}
                         for r in r1],
            }
            if p1 > payload["recommended"]["success_probability"]:
                payload["safer_option"] = option
                payload["recommended_buffer_min"] = int((rides[0]["board_s"] - r1[0]["board_s"]) / 60)
            else:
                # leaving earlier does not help today (its own trip is late,
                # cancelled or gone) - say so instead of calling it safer
                payload["earlier_option_not_safer"] = option
    return respond(payload, sources=FEAS_SOURCES + ([rtdata.RT_LICENCE] if live else []))


def _live_summary(live: dict | None, midnight: float) -> dict | None:
    if not live:
        return None
    out = {"status": live["status"]}
    if live["status"] == "predicted":
        q = live["quantiles"]
        out.update({"predicted_board": _iso(midnight + live["pred_s"]),
                    "operator_delay_s": live["operator_delay_s"],
                    "error_quantiles_s": {"q10": q["q10"], "q50": q["q50"], "q90": q["q90"]},
                    "stratum": q["stratum"]})
        if "no_show" in live:
            out["prediction_basis"] = live["no_show"]["prediction_basis"]
            out["no_show_probability"] = live["no_show"]["probability"]
            if live["no_show"]["probability"] > 0:
                out["no_show_wait_s"] = live.get("headway_s")
    elif "headway_s" in live:
        out["assumed_wait_s"] = live["headway_s"]
    return out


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
                      "alight": f'{r["alight_name"]} {_iso(midnight + r["alight_s"])[11:16]}',
                      "live": _live_summary(r.get("live"), midnight),
                      "alerts": r.get("alerts", [])}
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

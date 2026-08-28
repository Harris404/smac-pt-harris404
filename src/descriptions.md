# Tool descriptions - v1 and v2

**The specification requires two versions of every domain tool description.**
Only **v2** is served live, in your docstring. **v1** lives here, and is submitted
with your final report.

Fill this in as you go. If you skip it and only write v1 here at the end, you will
be reconstructing it from memory - and it shows.

---

## Why this file exists

The Orchestrator never reads your code. Choosing whether to call you, it sees
**only your tool name, your description, and your parameter descriptions**. That
text is the whole interface, and it is graded.

Writing a better description is the cheapest, highest-leverage improvement
available to anyone in this theme regardless of programming background - and the
v1/v2 pair is the built-in before/after dataset for **ablation option 3 (tool
schema & description design)**.

---

## What makes v2 better than v1

A useful description covers four things:

1. **What it does**, concretely - not "handles charging queries".
2. **Coverage** - where your answers are valid.
3. **Freshness** - how live the data is.
4. **What it does *not* do.** The most-skipped and most valuable: it stops the
   Orchestrator calling you for questions you would answer badly.

Describe every parameter too - those are the instructions for filling in your
tool:

```python
lat: Annotated[float, Field(description="WGS84 latitude of the trip origin.")]
```

A revision is only worth recording if you can say **what evidence prompted it**.
"Sounded better" is not evidence. Real evidence looks like: it was selected for a
query it shouldn't have been; it wasn't selected for one it should have; a
parameter came back wrong; a peer's agent was chosen over yours.

---

## Tool 1 - `get_arrival_prediction`

### v1 - initial draft (recorded 27 Aug 2026, before any Orchestrator testing)
> Predicted arrivals for a bus route at a stop, as a calibrated range rather
> than a single time, with a measure of how unstable the prediction currently is.
>
> For each upcoming arrival this returns the operator's live prediction plus
> p50 and p90 arrival estimates derived from the empirical distribution of how
> far this route's predictions have historically drifted at this time of day
> and prediction horizon (author-collected archive, 18 Aug 2026 onward). Plan
> against p90 when being late is costly; p50 is the median outcome.
>
> prediction_stability (0.0-1.0, interim v0 definition) is the share of this
> route's tracked predictions over the last 15 minutes that did not move by
> more than 60 seconds. 1.0 means predictions are currently settled; below
> ~0.5 the feed is revising this service heavily and even p90 should be
> treated with caution.
>
> Covers South East Queensland bus services in the Translink GTFS-Realtime
> feed. Not a journey planner: it does not choose routes or handle transfers.
> An empty `upcoming` list with status "no_upcoming_arrivals" means no live
> prediction exists for this route at this stop within the feed's horizon -
> common outside service hours.

### v2 - in progress (this is what's served live)
> As v1, with the stability paragraph replaced:
>
> prediction_stability (0.0-1.0) is exp(-mean |revision| / 120 s) over the
> last 15 minutes of this route's tracked predictions: 1.0 means predictions
> are not moving; around 0.5 the average revision is already two minutes, the
> feed is rewriting this service heavily, and even p90 should be treated with
> caution. This magnitude-based form was selected empirically - it ranks
> realised prediction error better than revision-count or span-share
> alternatives in the nine-day archive study.

### What changed and why

| # | Change | Evidence that prompted it |
|---|---|---|
| 1 | Stability definition: interim span-share (v0) replaced by exp(-mean&#124;revision&#124;/120s), and the description now states the definition instead of calling it interim | stability_study.py --define, 7.9k (route, moment) samples with observed outcomes: Spearman rho vs realised mean error -0.151 (magnitude form) against -0.069 (span-share) and -0.066 (revision count); ordering stable across two independent samplings |

### Parameter descriptions

| Parameter | v1 | v2 |
|---|---|---|
| `stop_id` | Translink GTFS stop_id of the stop, e.g. '11501' for UQ Lakes stop A. Numeric string as it appears in GTFS stops.txt. | unchanged |
| `route` | Route short name as shown to passengers, e.g. '66', 'M2', '199', 'L1'. Not the internal GTFS route_id. | unchanged |

---

## Tool 2 - `check_service_alerts`

### v1 - initial draft (recorded 27 Aug 2026, before any Orchestrator testing)
> Current Translink service disruption notices for South East Queensland,
> with machine-readable cause and effect codes.
>
> Each alert carries a cause (STRIKE, WEATHER, CONSTRUCTION, MAINTENANCE,
> ACCIDENT, ...) and an effect (NO_SERVICE, REDUCED_SERVICE,
> SIGNIFICANT_DELAYS, DETOUR, STOP_MOVED, ...), the operator's headline text,
> the routes and stops it explicitly names, and its active period in ISO 8601.
> This is live operator data, not a prediction.
>
> Filters match alerts that NAME the route or stop; network-wide notices
> without named entities appear only in unfiltered queries. n_matched of 0
> with status "ok" means no alert names that route or stop - normal, and good
> news. Use get_arrival_prediction for delay estimates; this tool is for
> planned or declared disruptions, including industrial action.

### v2 - refined (this is what's served live)
> _Pending: to be refined against console/Orchestrator selection evidence._

### What changed and why

| # | Change | Evidence that prompted it |
|---|---|---|
| 1 | | |

### Parameter descriptions

| Parameter | v1 | v2 |
|---|---|---|
| `route` | Optional route short name, e.g. '700' or 'M2'. Returns only alerts that explicitly name this route. Empty for no route filter. | |
| `stop_id` | Optional Translink GTFS stop_id. Returns only alerts that explicitly name this stop. Empty for no stop filter. | |
| `active_only` | If true (default), only alerts whose active period covers now. False also includes announced future disruptions. | |

---

## Tool 3 - `get_headway_regularity`

### v1 - initial draft (recorded 27 Aug 2026, before any Orchestrator testing)
> How evenly a frequent bus route is actually running at a stop, measured
> from GPS-observed arrivals rather than the timetable or any prediction.
>
> Returns the scheduled and the observed median headway (gap between
> consecutive buses) for the requested time band, pooled across the
> observation archive, plus a bunching measure: the share of observed gaps
> shorter than half the scheduled headway (the operational definition of bus
> bunching). A high bunched share means buses arrive in pairs with long gaps
> between - on frequent services this, not timetable punctuality, is what
> determines real waiting time. Also reports the gaps between the next few
> live predicted arrivals, flagging whether a bunch is forming right now.
>
> Use for frequent services (scheduled headway 15 minutes or less); for a
> specific next arrival time use get_arrival_prediction instead. Status
> "insufficient_observations" means this stop-route pair has too few observed
> events in the archive for the requested band.

### v2 - refined (this is what's served live)
> _Pending: to be refined against console/Orchestrator selection evidence._

### What changed and why

| # | Change | Evidence that prompted it |
|---|---|---|
| 1 | | |

### Parameter descriptions

| Parameter | v1 | v2 |
|---|---|---|
| `stop_id` | Translink GTFS stop_id of the stop. | |
| `route` | Route short name as shown to passengers. | |
| `window` | 'now' or one of am_peak/day/pm_peak/evening/night (weekdays). | |

---

## Tool 4 - `plan_journey`

### v1 - initial draft (recorded 27 Aug 2026, before any Orchestrator testing)
> Public transport journeys between two SEQ stops from the current Translink
> timetable, computed with RAPTOR round-based routing.
>
> Returns the Pareto set over arrival time and number of transfers - up to
> three journeys where each extra transfer must arrive strictly earlier, so a
> direct-but-slower and a change-but-faster option can both appear. Each
> journey lists its legs: route short name, boarding and alighting stop and
> time, and walking transfers (within 250 m between stops).
>
> Times are SCHEDULED, not live: this tool answers "what connections exist".
> For how much a specific arrival can be trusted right now, follow up with
> get_arrival_prediction on the boarding stop, or check_service_alerts for
> disruptions. Covers all Translink SEQ modes for routing. A status of
> "ambiguous_stop" lists candidate stop names; "no_journeys_found" means no
> timetabled connection within 3 transfers - common late at night.

### v2 - refined (this is what's served live)
> _Pending: to be refined against console/Orchestrator selection evidence._

### What changed and why

| # | Change | Evidence that prompted it |
|---|---|---|
| 1 | | |

### Parameter descriptions

| Parameter | v1 | v2 |
|---|---|---|
| `origin` | GTFS stop_id or stop name, e.g. 'UQ Lakes station'. | |
| `destination` | GTFS stop_id or stop name. | |
| `departure_time` | ISO 8601, 'HH:MM' for today, or empty for now; naive times read as Brisbane. | |

---

## Tool 5 - `assess_journey_feasibility`

### v1 - initial draft (recorded 27 Aug 2026, before any Orchestrator testing)
> Whether a journey will actually make a deadline, as a probability rather
> than a promise, simulated against nine days of GPS-observed delays.
>
> Given origin, destination and a hard arrival deadline, finds the latest
> timetabled journey that is scheduled to make it, then Monte Carlo-simulates
> it: each leg draws from the empirical delay distribution observed for that
> route at that time of day, and each transfer is tested - a missed connection
> costs the next route's scheduled headway. Returns the success probability,
> the p50/p90 simulated arrival, the weakest transfer with its miss
> probability, and leave_by. When success is below 90% and an earlier
> departure exists, a safer option is included and recommended_buffer_min says
> how much earlier to leave.
>
> Scheduled feasibility is not certainty: this tool exists precisely because
> timetable arithmetic overstates it. Pass journey_json to assess an itinerary
> planned by another agent instead of planning internally. Deadlines in the
> past, unknown stops, and unreachable pairs return structured refusals.
> Simulations are seeded per query, so identical calls reproduce.

### v2 - refined (this is what's served live)
> _Pending: to be refined against console/Orchestrator selection evidence._

### What changed and why

| # | Change | Evidence that prompted it |
|---|---|---|
| 1 | | |

### Parameter descriptions

| Parameter | v1 | v2 |
|---|---|---|
| `origin` | GTFS stop_id or stop name. | |
| `destination` | GTFS stop_id or stop name. | |
| `arrival_deadline` | ISO 8601 or 'HH:MM' today; naive times read as Brisbane. | |
| `journey_json` | Optional external itinerary: JSON ride legs {route, board_time, alight_time, walk_s?, board_stop_id?}. | |

---

## Worked example

Taken from the starter kit's charging tool, so you can see the shape.

### v1 - initial draft
> Find EV charging stations near a location in Queensland.

### v2 - refined
> Find the closest Queensland Electric Super Highway charging stations to a point.
>
> Answers range-planning questions for electric vehicle trips starting in South
> East Queensland - where the next public charging site is, how far away, and
> which sites lie onward along the highway network. Uses the Queensland
> Government's published station list, so it covers intercity corridors rather
> than every kerbside charger in a suburb.
>
> Origin must be in South East Queensland; returned stations may be anywhere in
> Queensland, since onward stations matter on long trips. Plug and connector
> types are NOT available - the source publishes that column empty. Does not
> report live availability or pricing, and does not plan a route.

### What changed and why

| # | Change | Evidence |
|---|---|---|
| 1 | Named the actual dataset ("Electric Super Highway") instead of "in Queensland" | 17 stations statewide - "near a location" implied dense urban coverage the data doesn't have |
| 2 | Stated origin must be in SEQ, results may be statewide | Ambiguity: the agent refuses Cairns *origins* but returns Cairns *stations* |
| 3 | Added "Plug and connector types are NOT available" | Source publishes that column empty; without this the Orchestrator routes connector questions here |
| 4 | Added "does not report live availability or pricing, does not plan a route" | Competing agents exist for cost and routing - this stops mis-selection |

Each row cites something observed rather than a preference. That table is what
you analyse in your report.

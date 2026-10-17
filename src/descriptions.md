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

### v2 - state-aware (this is what's served live, 2 Sep 2026)
> Predicted arrivals for a bus route at a stop, as a calibrated range rather
> than a single time, with a measure of how unstable the prediction currently is.
>
> For each upcoming arrival this returns the operator's live prediction plus
> p10/p50/p90 arrival estimates: quantiles of the residual of the operator's
> own prediction from a LightGBM quantile model (trained on the author's
> archive, 18 Aug 2026 onward) computed on live features - the bus's own
> position and pace, its confirmed progress at the stops it has already
> passed, how this very prediction has been revised, the stop's recent feed
> activity, the route's disruption alerts and rail exposure, the weather -
> then calibrated by conformal shifts per stop-density x horizon group that
> are refitted every day on the newest complete service days. Per arrival,
> interval_method names the method and calibration_group the group; the
> response's model block reports the model state and when its shifts were
> fitted. Where the model declines - a route's first stop, a horizon beyond
> 60 minutes, a stop outside the modelled bus network, a state still warming
> up - the archive's route x day type x band x horizon lookup answers instead
> and interval_method says so. On five untouched days (2-6 Sep 2026) the
> model's median was 27% closer to the observed arrival than the operator's
> prediction and its 80% interval covered 80% at every density and horizon
> after calibration (75% raw). Plan against p90 when being late is costly;
> p50 is the median outcome; p10 is the earliest plausible arrival - the
> case for hurrying.
>
> prediction_stability (0.0-1.0) is exp(-mean |revision| / 120 s) over the
> last 15 minutes of this route's tracked predictions: 1.0 means predictions
> are not moving; around 0.5 the average revision is already two minutes, the
> feed is rewriting this service heavily, and even p90 should be treated
> with caution. This magnitude-based form was selected empirically - it
> ranks realised prediction error better than revision-count or span-share
> alternatives in the nine-day archive study.
>
> The response is state-aware, not just a forecast. scheduled_next lists the
> timetabled services at this stop and its sibling platforms for the next
> hour, each with a feed_status: "predicted" (the feed is tracking it),
> "cancelled" (the operator marked the trip CANCELED), "missing" (the trip
> should already be on the road but the feed has stopped predicting it - the
> bus that vanished; vehicle_last_seen_s_ago says when its vehicle was last
> in the feed, null if not in the last 15 minutes), "passed" (the feed still
> tracks the trip but this stop is behind it - it went through early),
> "not_yet_published" (the trip has not started and is not in the feed yet:
> most trips are published well ahead - 85% at least 10 minutes before
> departure on 1 Sep 2026 - but at a tight-turnaround terminus such as the
> M2 at UQ Lakes a third appear later and one in ten only after the
> scheduled time, so there it is routine) or "beyond_live_horizon". missing_from_feed repeats the cancelled and missing
> ones. active_alerts carries any current disruption notice naming this
> route or stop, and network_wide_alerts any current notice that names no
> route at all (a network-wide strike), so an absence can be explained
> rather than left as a mystery. Per arrival,
> revision_trail shows how that specific prediction has moved in the last 15
> minutes (a delayed bus just revised back to on time shows a negative
> last_change_s), vehicle shows whether its vehicle has been dropping out of
> the feed and reappearing, and terminating flags a trip that ends at this
> stop. timetable_coverage says how many of this route's live trips the GTFS
> index recognises; when stale is true the schedule comparison is unreliable.
>
> At a route's first stop the feed's time is the timetable restated (47% of
> archived origin predictions equal the schedule to the second), so there the
> response adds origin_departure - how departures of this route at this stop
> have actually behaved (on_time_share within 1 min early / 5 min late, and
> observed departure-delay quantiles) - and p10/p50/p90 for that arrival are
> built from the observed departure distribution, not mid-route residuals.
>
> Each arrival also states its prediction_basis - "vehicle_tracked" (a vehicle
> reported a position within the last 150 s), "vehicle_assigned_not_reporting"
> or "schedule_only" (no vehicle published: the time is the timetable restated)
> - and ghost_risk: what became of archived predictions in the same route /
> time / horizon / tracked stratum (n, stratum; note when the route cannot be
> verified): no_show_share, the trips cancelled or whose updates vanished before
> the predicted time; unconfirmed_share, trips that kept publishing but never sent
> a position or a confirmed arrival (the archive cannot say either way, and this is
> most of an untracked bus's risk); confirmed_share; and share, the older upper
> bound (this stop never geofence-confirmed, which counts GPS gaps as misses).
> Timetabled trips not yet published carry the untracked ghost_risk too.
>
> Covers South East Queensland bus services in the Translink GTFS-Realtime
> feed. Not a journey planner: it does not choose routes or handle transfers.
> Status "ok" means live predictions exist; "scheduled_but_absent" means a
> due service is cancelled or missing; "no_live_prediction_yet" means the
> timetabled services have not been published to the feed yet;
> "no_service_scheduled" means nothing is timetabled in the next hour -
> normal outside service hours.
>

### What changed and why

| # | Change | Evidence that prompted it |
|---|---|---|
| 1 | Stability definition: interim span-share (v0) replaced by exp(-mean&#124;revision&#124;/120s), and the description now states the definition instead of calling it interim | stability_study.py --define, 7.9k (route, moment) samples with observed outcomes: Spearman rho vs realised mean error -0.151 (magnitude form) against -0.069 (span-share) and -0.066 (revision count); ordering stable across two independent samplings |
| 2 | State-aware response: scheduled_next carries a feed_status per timetabled trip (predicted / cancelled / missing / passed / not_yet_published / beyond_live_horizon), plus missing_from_feed, active_alerts, network_wide_alerts, per-arrival revision_trail, vehicle continuity, p10 and terminating; the single status "no_upcoming_arrivals" became scheduled_but_absent / no_live_prediction_yet / no_service_scheduled | 2 Sep 2026 live probe: "no_upcoming_arrivals" was hiding three different situations. Feed semantics measured the same afternoon: 968 of 1,287 first StopTimeUpdates carry a departure only (an arrival-only parser never sees a bus that has not left its origin); trips are published once a vehicle is assigned (1,030 of 2,149 live trips had not started); the feed trims stops already served, so a trip absent at a stop is not a trip absent from the feed |
| 3 | A station-level stop_id resolves to its platform cluster (same base name within 150 m); stops_considered lists them and each arrival names its stop_id | '300012 Broadbeach North station' is served against its platforms; UQ Lakes stop A/C/D/E/F and 'UQ Lakes station' lie 27-62 m apart. Without the cluster the tool answered "no service" at a busy station |
| 4 | prediction_basis (vehicle_tracked / vehicle_assigned_not_reporting / schedule_only) and ghost_risk (archived share of predictions in the same route x time x horizon x tracked stratum that never became an observed arrival, with the route marked unverifiable when its positions do not map onto the stop geofences) per arrival and for not-yet-published timetabled trips | 26 Aug 2026 archive: of 427,493 stop-visits with a 5-30 min-ahead prediction, 14.9% were never observed - but 90% of that is concentrated in reconstruction blind-spot routes and non-GTFS replacement trips; predictions without a tracked vehicle (17% of a weekday's samples) ran +230 s late on average against +87 s for tracked ones. The agent could say a due bus was missing but not how likely a listed one was to be a ghost; the basis field is the strongest single signal and the rate puts a number on it (ghost_study.py) |
| 4 | timetable_coverage with a stale flag, and the description says the schedule comparison is unreliable when it is set | The GTFS index built on 27 Aug recognised 90.7% of live trips on 2 Sep (Translink had republished GTFS on 1 Sep 19:33 UTC); after the refresh 97.9%. The index is now rebuilt automatically when Translink republishes |
| 5 | At a route's first stop, p10/p50/p90 come from the observed departure-delay distribution and the response carries origin_departure (on-time share within -1/+5 min, departure-delay quantiles, a note that the live time there is the timetable restated) | Origin predictions are schedule echoes (47% equal the timetable to the second, 27 Aug study) - applying mid-route residuals to them was the wrong error model. Observed departures at origins: 98k geofence events by 26 Aug; M2 at UQ Lakes stop A, weekday pm peak: 408 departures, 95.8% on time, median +70 s, p90 +151 s (2 Sep probe) |
| 7 | p10/p50/p90 come from the Aim 2 residual model served live (LightGBM quantile boosters on 90 live-rebuilt columns, density x horizon conformal shifts refitted daily by aim2/live_calibrate.py) instead of the route x day type x band x horizon lookup, which remains the stated fallback; per arrival interval_method, calibration_group and raw_quantiles_s, per response a model block (state, shift date); the description quotes the holdout evidence rather than "calibrated range" | Confirmatory holdout 2-6 Sep 2026 (1.64M trip-stop pairs, models and shifts frozen before the days were opened): pinball .5 55.7 vs 76.6 for the operator's own prediction (-27%) and 71.5 for the lookup (-22%); raw 80% interval covers 0.754 overall but 0.720 at sparse stops and 0.733 at 15-30 min, 0.802 / 0.808 / 0.793 after density x horizon CQR at an unchanged pinball sum (58.88 -> 58.90); a shift file fitted on 28-29 Aug still covered only 0.769 on the rail-closure Saturday 5 Sep, which is why the shifts are refitted every day. The live feature state reproduces the offline training matrix on 6 Sep to 99.9% of values (aim2/live_check.py, 1,200 rows at three times of day) |
| 6 | The not_yet_published wording no longer claims trips are listed only once a vehicle is assigned; it states the measured publication lead and the terminus exception | origin_study.py on 1 Sep 2026: trips first appear in TripUpdates a median 50 minutes before departure (capped by the collector's 60-minute horizon), 85% at least 10 minutes before; vehicle assignment (VehiclePositions) median 5 minutes before. M2 trips starting at UQ Lakes: p10 -5.8 min, only 64% published 10 minutes ahead, against 98% for trips starting at RBWH |
| 8 | Every scheduled and live entry carries crowding (typical_on_board, typical_per_seat, tracker_level, p_no_seat with a three-word level, basis, and a note that it is typical conditions rather than a live count); the description says where each number comes from and that the Brisbane level is matched, not measured | The SEQ feed publishes no occupancy (two probes, 1,100+ vehicles). Three sources cover the gap, 23 Sep 2026: Translink's go-card OD trips laid along each route and divided by the timetable's trips give the departing load per bus (81-90% of OD trips land on a pattern; M2 at its busiest pm stop 46 on board, band average); the Service Capacity Tracker ranks the same 63,844 route-stop-band cells with Spearman +0.46 (+0.52 in the pm peak, +0.33 within a route); and a model fitted on Sydney's occupancy feed from headway, time of day and route position scores AUC 0.81 on three held-out days, 0.80 with an operator held out, and in Brisbane ranks 60,461 cells against the tracker at +0.32 (+0.37 within a stop). The ablation shows headway carries the transfer and dwell adds little, so the served model uses no dwell (absolute headways: the relative form scored +0.28 against +0.32 in Brisbane). At a route's first stop the model sees an empty bus, so the level there follows the go-card load per seat, cut to the tracker's shares. Nothing in Brisbane verifies the probability's level, hence the matched scale and the note |
| 9 | Reading order and a code-built headline (8 Oct 2026, v0.10.1; written for a passenger: times, minutes and plain words, no field names or decimals): status and headline come first, then prediction_stability and upcoming (each arrival with an in_words line: predicted, likely and 9-in-10 times, vehicle basis), and scheduled_next after them; the per-entry crowding prose (basis, note, level_scale, model) moves into one crowding_method block per response; the description tells the reader to answer arrival questions from headline and upcoming, not scheduled_next | Console audit, 8 Oct 2026 (claude-sonnet-5 routing the six presets, tool outputs cached in the trace): for '700 at Burleigh Heads station' the model read scheduled_next first, reported the 17:16 timetable as 'on schedule' and stated that no stability score or p10/p50/p90 was in the response, while upcoming held a tracked bus predicted 17:23 (p50 17:24, p90 17:27) and prediction_stability was 0.70. The response was 10,949 characters with the crowding prose repeated in nine entries. Aim 3's finding applied to fields: what the model relays follows what it reads first. |
| 10 | ghost_risk redefined by the trip's outcome (17 Oct 2026): no_show_share (trip cancelled, or its TripUpdates vanished more than 90 s before the time predicted for this stop with no vehicle position ever), unconfirmed_share (updates persisted, never a position, never a geofence arrival), confirmed_share (a position at any time, or a geofence arrival at this or a later stop); the old share (this stop never geofence-confirmed) is kept for older rt_stats.db files. The headline quotes 'about X in 10 of these were cancelled or disappeared before arrival' only from no_show_share (>= 0.15), adds 'Y in 10 could not be confirmed either way' from unconfirmed_share (>= 0.3), and says nothing at a trip's first stop before departure, where the bus simply has not left | ghost_study.py, 14 days to 15 Oct 2026, 59.1M revisions: untracked predictions were confirmed 89.1%, vanished 1.7%, unconfirmed 9.2%, cancelled 0% (the collector never stores a CANCELED trip, which publishes no stop rows); tracked ones are confirmed by definition. The old exact-stop share read 22.3% untracked / 12.3% tracked and 99.6% for M2 untracked at 5-15 min, which the headline turned into 'fail to turn up about 9 times in 10' for a bus that had not yet left UQ Lakes stop A. Geofence confirmation needs GPS, so an untracked bus could never be confirmed at the stop even when it ran: the old share measured the archive's blind spot, not no-shows |

### Parameter descriptions

| Parameter | v1 | v2 |
|---|---|---|
| `stop_id` | Translink GTFS stop_id of the stop, e.g. '11501' for UQ Lakes stop A. Numeric string as it appears in GTFS stops.txt. | v2 (10 Sep): a stop_id or a stop name; a name covers every platform of the interchange, an ambiguous name returns candidates (status ambiguous_stop) |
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

### v2 - refined (this is what's served live, 2 Sep 2026)
> Current Translink service disruption notices for South East Queensland,
> with machine-readable cause and effect codes.
>
> Each alert carries a cause (STRIKE, WEATHER, CONSTRUCTION, MAINTENANCE,
> ACCIDENT, ...) and an effect (NO_SERVICE, REDUCED_SERVICE,
> SIGNIFICANT_DELAYS, DETOUR, STOP_MOVED, ...), the operator's headline text,
> the routes and stops it explicitly names, and its active period in ISO 8601.
> This is live operator data, not a prediction.
>
> Filters match alerts that NAME the route or stop. Notices that name no
> route or stop at all (a network-wide strike, a fare-system outage) are
> returned separately as network_wide_alerts on every filtered query, so a
> route with n_matched of 0 is not mistaken for an undisturbed one during a
> network-wide disruption. n_matched of 0 with an empty network_wide_alerts
> means no alert touches that route or stop - normal, and good news. Use
> get_arrival_prediction for delay estimates; this tool is for planned or
> declared disruptions, including industrial action.
>

### What changed and why

| # | Change | Evidence that prompted it |
|---|---|---|
| 1 | Filtered queries also return network_wide_alerts (notices naming no route or stop) and n_network_wide, without changing n_matched; the description says why | 2 Sep 2026 probe: route 999X returned n_matched 0 while a network-wide MODIFIED_SERVICE notice was published; a route-filtered "no alerts" during a network-wide disruption (industrial action is announced this way) would be read as all clear |
| 5 | stop_id accepts a stop name; platform codes like ', 2a' now form one interchange | Aim 3 dry run, 10 Sep 2026: an agent that knows only the description cannot produce a platform id, and 'King George Square' at 10780 saw only the M1/M2 platform because ', 2a' was not stripped from the base name, so 333 at King George Square returned no_service_scheduled while platform 10781 had three arrivals |
| 6 | headline (a code-built sentence that counts the matched alerts, names any STRIKE notice and summarises effects), causes and effects histograms over all matched alerts, n_shown and truncated, severity ordering (industrial action first, then no service, significant delays, reduced service, detour, ...) and a cause filter parameter (8 Oct 2026, v0.10.1; written for a passenger: times, minutes and plain words, no field names or decimals) | Console audit, 8 Oct 2026: 'Is any industrial action or planned disruption affecting the network right now?' matched 49 active alerts; the tool returned 15 without saying so, the one STRIKE notice (Reduced train timetables, naming every train line) sat tenth, and claude-sonnet-5 answered that none of the 49 had cause STRIKE. The answer was wrong against the tool's own output and unanswerable for the 34 alerts it never saw. |

### Parameter descriptions

| Parameter | v1 | v2 |
|---|---|---|
| `route` | Optional route short name, e.g. '700' or 'M2'. Returns only alerts that explicitly name this route. Empty for no route filter. | unchanged |
| `stop_id` | Optional Translink GTFS stop_id. Returns only alerts that explicitly name this stop. Empty for no stop filter. | unchanged |
| `active_only` | If true (default), only alerts whose active period covers now. False also includes announced future disruptions. | unchanged |
| `cause` | (absent) | v2 (8 Oct): optional cause code, e.g. STRIKE for industrial action, WEATHER, CONSTRUCTION, MAINTENANCE; keeps only alerts with that cause |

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
| 1 | stop_id accepts a stop name, resolved to the platform the route's timetable actually serves | Aim 3 dry run, 10 Sep 2026: headway statistics are per platform and an agent working from the description alone has no platform id to give |
| 2 | headline first (8 Oct 2026, v0.10.1; written for a passenger: times, minutes and plain words, no field names or decimals): how often buses actually come against the timetable, how uneven the gaps are, bunched gaps as N in 100, and whether a bunch is forming now; status and headline lead the response; insufficient_observations also carries one | Console audit, 8 Oct 2026 (claude-sonnet-5 routing the six presets): the M2 regularity answer relayed 'coefficient of variation 0.9' and gap lengths in seconds, and the feasibility answer omitted that a 9am deadline asked in the afternoon had been read as tomorrow and that the simulation was not live-conditioned. Tools 1 and 2 gained a code-built headline the same day and their two wrong answers became right on re-run, so the remaining tools open with the sentence a passenger would need. |

### Parameter descriptions

| Parameter | v1 | v2 |
|---|---|---|
| `stop_id` | Translink GTFS stop_id of the stop. | v2 (10 Sep): a stop_id or a stop name, resolved to the platform of that interchange the route serves; an ambiguous name returns candidates |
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
| 1 | A stop name or id seeds the whole interchange: every stop within 150 m sharing the base name, with Translink's trip-less place_ parent entries dropped | GTFS package of 7 Sep 2026: 'UQ Lakes station' matched only 1882 and the new place_uqlksa, neither served by the M2 (published against 'UQ Lakes stop A'..'F', 27-62 m away); RAPTOR does not walk before its first ride, so the demo query UQ Lakes station to Roma Street station returned no_journeys_found on 9 Sep. Seeded with the six platforms it plans the 13:40 M2 direct (arrives 13:58) |
| 2 | headline first (8 Oct 2026, v0.10.1; written for a passenger: times, minutes and plain words, no field names or decimals): the best two options with routes, boarding stop and times, duration and changes, and a reminder that the times are timetabled; no_journeys_found says so in words | Console audit, 8 Oct 2026 (claude-sonnet-5 routing the six presets): the M2 regularity answer relayed 'coefficient of variation 0.9' and gap lengths in seconds, and the feasibility answer omitted that a 9am deadline asked in the afternoon had been read as tomorrow and that the simulation was not live-conditioned. Tools 1 and 2 gained a code-built headline the same day and their two wrong answers became right on re-run, so the remaining tools open with the sentence a passenger would need. |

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
> departure exists, a safer option is included and recommended_buffer_s says
> how many seconds earlier to leave.
>
> Scheduled feasibility is not certainty: this tool exists precisely because
> timetable arithmetic overstates it. Pass journey_json to assess an itinerary
> planned by another agent instead of planning internally. Deadlines in the
> past, unknown stops, and unreachable pairs return structured refusals.
> Simulations are seeded per query, so identical calls reproduce.

### v2 - live-conditioned (this is what's served live, 2 Sep 2026)
> Whether a journey will actually make a deadline, as a probability rather
> than a promise, simulated against nine days of GPS-observed delays.
>
> Given origin, destination and a hard arrival deadline, finds the latest
> timetabled journey that is scheduled to make it, then Monte Carlo-simulates
> it: each leg draws from the empirical delay distribution observed for that
> route at that time of day, and each transfer is tested - a missed
> connection costs the next route's scheduled headway. Returns the success
> probability, the p50/p90 simulated arrival, the weakest transfer with its
> miss probability, and leave_by. When success is below 90% and an earlier
> departure exists, a safer option is included and recommended_buffer_s
> says how many seconds earlier to leave.
>
> The simulation is conditioned on the live feed where it can be. A leg
> whose trip the feed is already predicting uses that prediction, spread by
> the empirical error of such predictions at that horizon, instead of the
> route's historical delay pool; a leg whose trip is cancelled, already
> gone, or on a route under a route-wide NO_SERVICE alert is simulated as
> waiting one scheduled headway for the next service; routes under
> NO_SERVICE are not planned through at all (routes_avoided). Each leg
> reports its live status and any active alert naming its route, and
> live_conditioned says whether the feed shaped the result.
> A predicted leg whose bus has no vehicle reporting positions is also simulated
> as a possible no-show: with no_show_probability - the archived excess of
> never-observed predictions without a tracked vehicle over those with one, in the
> same route / time / horizon stratum (82% against 12% within five minutes, so about
> 70%) - the bus never comes and the leg waits one scheduled headway; a tracked bus
> draws no no-show. Each leg reports prediction_basis and no_show_probability.
>
>
> Scheduled feasibility is not certainty: this tool exists precisely because
> timetable arithmetic overstates it. Pass journey_json to assess an
> itinerary planned by another agent instead of planning internally (include
> trip_id per leg to let the feed be matched exactly). Deadlines in the past,
> unknown stops, and unreachable pairs return structured refusals.
> Simulations are seeded per query, so identical calls reproduce.
>

### What changed and why

| # | Change | Evidence that prompted it |
|---|---|---|
| 1 | Simulation conditioned on the live feed: a leg whose trip the feed predicts draws from that prediction plus the empirical error quantiles at that horizon; cancelled, already-gone and NO_SERVICE legs wait one scheduled headway; route-wide NO_SERVICE routes are not planned through (routes_avoided); each leg reports live status and active alerts; live_conditioned flag | 2 Sep 2026 15:28 probe, UQ Lakes to Roma Street by 16:13: both legs (29, CLSH) live-predicted, success 0.569 with a 0.389 miss probability at Boggo Road and a "Reduced train timetables" alert on the train leg - none of which the timetable-only version could see |
| 2 | safer_option is only offered when it is actually safer; otherwise earlier_option_not_safer carries the number | Same probe: the earlier departure scored 0.20 because its own trip was already late in the feed; presenting it as "safer" would have been wrong |
| 3 | Legs boarding at a trip's first stop draw from the observed departure-delay distribution at that origin instead of the route's mid-route arrival delays (strata tagged origin:...) | Mid-route delay pools overstate the risk of boarding at a terminus: M2 at UQ Lakes departs within the on-time window 95.8% of the time while its mid-route pm-peak arrivals carry a +149 s median residual (2 Sep probes) |
| 4 | Predicted legs draw a no-show (prediction_basis != vehicle_tracked) with the archived excess ghost rate of untracked over tracked predictions in the same stratum, then wait one headway; legs report prediction_basis and no_show_probability | ghost_study.py, 14 days to 6 Sep 2026: predictions with no vehicle position before issue were never followed by an observed arrival 82% of the time within 5 min (59% at 5-15 min, 39% at 15-30 min) against 12-17% for tracked ones, whose share is mostly reconstruction blind spots; the simulation previously treated every predicted bus as certain to come |
| 5 | headline first (8 Oct 2026, v0.10.1; written for a passenger: times, minutes and plain words, no field names or decimals): when to leave and on what, the chance as N in 100, likely and 9-in-10 arrival, the riskiest change, whether leaving earlier helps, any notice on a leg, whether the live feed shaped it, and 'tomorrow' when an HH:MM deadline rolled over; external itineraries and no_feasible_journey carry one too | Console audit, 8 Oct 2026 (claude-sonnet-5 routing the six presets): the M2 regularity answer relayed 'coefficient of variation 0.9' and gap lengths in seconds, and the feasibility answer omitted that a 9am deadline asked in the afternoon had been read as tomorrow and that the simulation was not live-conditioned. Tools 1 and 2 gained a code-built headline the same day and their two wrong answers became right on re-run, so the remaining tools open with the sentence a passenger would need. |

### Parameter descriptions

| Parameter | v1 | v2 |
|---|---|---|
| `origin` | GTFS stop_id or stop name. | |
| `destination` | GTFS stop_id or stop name. | |
| `arrival_deadline` | ISO 8601 or 'HH:MM' today; naive times read as Brisbane. | |
| `journey_json` | Optional external itinerary: JSON ride legs {route, board_time, alight_time, walk_s?, board_stop_id?}. | adds optional trip_id per leg so the feed can be matched exactly |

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

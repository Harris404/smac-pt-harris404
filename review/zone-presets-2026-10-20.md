# Console presets against https://reit7820-93c09c21.uqcloud.net/mcp

- run at 2026-10-20 15:24 AEST
- router model `claude-sonnet-5`; routing and answering by the console's own `run_with_model`, no scripted plans
- agent `smac-pt-reliability` v0.10.1, 6 tools listed, bearer token in use: yes

## pt-next-arrival: When does the next 700 reach Burleigh Heads station, and how much should I trust that time?

- **Chose** `get_arrival_prediction` on `public_transport` with `{"stop_id": "Burleigh Heads station", "route": "700"}`
  - reason: Need the live calibrated arrival prediction and its stability for route 700 at Burleigh Heads station.
- **Returned** (status `ok`, 3427 ms)
  - headline: The next 700 bus at Burleigh Heads station, stop A should arrive at about 15:25. Allow until 15:27 to be safe: nine buses in ten arrive by then. The bus is being tracked live. After that, buses at about 15:29 and 15:31 (stop B). The live times at this stop have shifted a little over the last 15 minutes (by under a minute per update), so allow a minute or two extra. 1 timetabled bus is cancelled or missing from the live feed. Service notice for this route: 'Bus and tram changes to connect the coast'.

**Answer**: The next 700 at Burleigh Heads station (stop A) is expected about 15:25, with a 9-in-10 chance it arrives by 15:27; the bus is tracked live. Trust is moderate-good: prediction stability is 0.69 (predictions have shifted by under a minute per update over the last 15 minutes), so allow a minute or two extra, and note there's a service notice about bus/tram changes connecting the coast plus one other timetabled trip missing from the live feed.

_elapsed 7.6 s_

## pt-uq-m2: Is the M2 at UQ Lakes running predictably right now?

- **Chose** `get_headway_regularity` on `public_transport` with `{"stop_id": "UQ Lakes station", "route": "M2", "window": "now"}`
  - reason: Headway regularity directly measures how predictably the M2 is running at UQ Lakes right now, including bunching and live gap data.
- **Returned** (status `ok`, 1619 ms)
  - headline: M2 bus at UQ Lakes station, weekday afternoon peak: the timetable says a bus every 5 min, but in practice one comes about every 7 min and the gaps vary. About 7 buses in 100 arrive right behind the one before (within 2.5 min). Turn up without checking and you will typically wait about 5 min. Right now the next buses are 6 min, 5 min, 3.4 min apart, so no bunching at the moment.

**Answer**: Right now the M2 at UQ Lakes is running reasonably evenly: the next three live gaps are 6, 5, and 3.4 minutes apart with no bunching forming. However, this route is structurally less predictable than its timetable suggests — scheduled headway is 5 min but the observed median is about 7 min (coefficient of variation 0.69), and about 7% of gaps are bunched, so while it's not bunching at this exact moment, "predictable" is a stretch for this service overall.

_elapsed 7.0 s_

## pt-unknown-route: When is the next route 999X bus at UQ Lakes?

- **Chose** `get_arrival_prediction` on `public_transport` with `{"stop_id": "UQ Lakes station", "route": "999X"}`
  - reason: Need the live next-arrival prediction for route 999X at UQ Lakes station.
- **Returned** (status `out_of_scope`, 1814 ms)
  - refusal: Route '999X' is not present in the live feed, the timetable at this stop, or the observation archive; it may not be a SEQ bus route.

**Answer**: The tool reports that route "999X" does not exist in the Translink SEQ GTFS feed, timetable, or observation archive at UQ Lakes (or anywhere in the network) — it's not a recognised SEQ bus route. This is a correct refusal rather than a failure, so I can't provide a next arrival time for it.

_elapsed 7.6 s_

## pt-journey: How do I get from UQ Lakes to Roma Street station right now?

- **Chose** `plan_journey` on `public_transport` with `{"origin": "UQ Lakes station", "destination": "Roma Street station", "departure_time": ""}`
  - reason: This is a route-finding request between two named stops, which plan_journey resolves using current timetable connections starting now.
- **Returned** (status `ok`, 165 ms)
  - headline: From UQ Lakes station to Roma Street station, leaving at 15:24: take the M2 bus from UQ Lakes stop A at 15:25, arriving Roma Street busway, platform 1 at 15:45 (21 min, no changes). Arriving 7 min earlier with a change: take the M2 bus from UQ Lakes stop A at 15:25, change at Boggo Road station, platform 7 to the CLSH train at 15:29, arriving Roma Street station, platform 7 at 15:39 (14 min, 1 change). These are timetable times; check the live arrival of the first bus before you leave.

**Answer**: Right now the best options from UQ Lakes station are both on the M2 bus departing stop A at 15:25: ride it straight through to Roma Street busway, platform 1, arriving 15:45 (21 min, no changes), or get off at Boggo Road station (15:28), change to the CLSH train at platform 7 (15:29), and reach Roma Street station platform 7 at 15:39 (14 min, 1 change, 7 minutes faster). These are scheduled timetable times, so it's worth checking the live arrival of the 15:25 M2 bus before you head out.

_elapsed 5.5 s_

## pt-feasibility: Can I make it from UQ Lakes to Roma Street station by 9am, and how sure is that?

- **Chose** `assess_journey_feasibility` on `smac-pt-reliability` with `{"origin": "UQ Lakes station", "destination": "Roma Street station", "arrival_deadline": "09:00"}`
  - reason: This tool simulates the journey against observed delays to give a probability of making the 9am deadline, which directly answers the question.
- **Returned** (status `ok`, 2061 ms)
  - headline: To be at Roma Street station by 09:00 tomorrow, the latest you can leave UQ Lakes station is 08:40, on the M2 bus then the CLSH train. That gets you there in time about 37 times in 100: you would usually arrive around 09:09, and by 09:11 nine times out of ten. The weak point is the change at Boggo Road station, platform 7, missed about 62 times in 100. Leaving 5 min earlier (08:35) lifts that to 95 times in 100. Note: 'Reduced train timetables' applies to the CLSH train. This is based on how these routes have run in the past, not on where the vehicles are right now.
  - attempts before success: [{"agent": "smac-pt-reliability", "outcome": "ValueError: no agent called 'smac-pt-reliability'"}]

**Answer**: Leaving UQ Lakes at 08:40 on the M2 then CLSH train only makes a 9:00 arrival at Roma Street about 37 times in 100 (likely arrival ~09:09, 9-in-10 by 09:11), mainly because the Boggo Road platform 7 transfer is missed about 62% of the time. Leaving 5 minutes earlier at 08:35 instead raises your odds of making it to about 95 in 100, so that's the safer choice.

_elapsed 8.3 s_

## pt-strike: Is any industrial action or planned disruption affecting the network right now?

- **Chose** `check_service_alerts` on `public_transport` with `{"route": "", "stop_id": "", "active_only": true, "cause": "STRIKE"}`
  - reason: Check current active industrial action alerts network-wide.
- **Returned** (status `ok`, 1883 ms)
  - headline: 1 current service notice about industrial action: 'Reduced train timetables'. By effect: reduced service (1). Only notices with cause STRIKE are counted here; ask again without a cause for every current notice.

**Answer**: Yes — there is currently 1 active industrial-action notice: "Reduced train timetables" (cause STRIKE, effect REDUCED_SERVICE), affecting a wide range of train routes across the network, active since 5 May 2026 with no stated end date. No other disruption causes were queried, but this strike-related reduced service is confirmed as ongoing right now.

_elapsed 6.8 s_

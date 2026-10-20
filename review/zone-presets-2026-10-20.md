# Console presets against https://reit7820-93c09c21.uqcloud.net/mcp

- run at 2026-10-20 15:18 AEST
- router model `claude-sonnet-5`; routing and answering by the console's own `run_with_model`, no scripted plans
- agent `smac-pt-reliability` v0.10.1, 6 tools listed, bearer token in use: yes

## pt-next-arrival: When does the next 700 reach Burleigh Heads station, and how much should I trust that time?

- **Chose** `get_arrival_prediction` on `public_transport` with `{"stop_id": "Burleigh Heads station", "route": "700"}`
  - reason: Need the live prediction headline, stability, and quantiles for the next 700 bus at Burleigh Heads station.
- **Returned** (status `ok`, 1611 ms)
  - headline: The next 700 bus at Burleigh Heads station, stop A should arrive at about 15:25. Allow until 15:28 to be safe: nine buses in ten arrive by then. The bus is being tracked live. After that, buses at about 15:28 and 15:40. The live times at this stop have shifted a little over the last 15 minutes (by under a minute per update), so allow a minute or two extra. Service notice for this route: 'Bus and tram changes to connect the coast'.

**Answer**: The next 700 is predicted to arrive at Burleigh Heads station, stop A at about 15:25, with a 9-in-10 chance it's there by 15:28; the bus is being tracked live via GPS. Trust is reasonably good: prediction stability is 0.7 (revisions averaging under a minute over the last 15 minutes), so allow a minute or two of buffer — there's also a general service notice about bus/tram changes connecting the coast, though it doesn't specifically affect this arrival estimate.

_elapsed 6.4 s_

## pt-uq-m2: Is the M2 at UQ Lakes running predictably right now?

- **Chose** `get_headway_regularity` on `public_transport` with `{"stop_id": "UQ Lakes station", "route": "M2", "window": "now"}`
  - reason: Headway regularity directly measures whether the M2 is running predictably right now, using GPS-observed bunching/evenness rather than a single arrival prediction.
- **Returned** (status `ok`, 85 ms)
  - headline: M2 bus at UQ Lakes station, weekday afternoon peak: the timetable says a bus every 5 min, but in practice one comes about every 7 min and the gaps vary. About 7 buses in 100 arrive right behind the one before (within 2.5 min). Turn up without checking and you will typically wait about 5 min. Right now the next buses are 6 min, 6 min, 3.5 min apart, so no bunching at the moment.

**Answer**: I have enough to answer: the M2 at UQ Lakes is running close to predictably right now. The timetable calls for a bus every 5 min, but in practice they come about every 7 min with moderate variability (headway_cov 0.69), and only about 7% of gaps are bunched (within 2.5 min of each other). Right now the live gaps are 6 min, 6 min, and 3.5 min apart, with no bunching forming at the moment.

_elapsed 5.3 s_

## pt-unknown-route: When is the next route 999X bus at UQ Lakes?

- **Chose** `get_arrival_prediction` on `public_transport` with `{"stop_id": "UQ Lakes station", "route": "999X"}`
  - reason: Get the live arrival prediction for route 999X at UQ Lakes station.
- **Returned** (status `out_of_scope`, 1736 ms)
  - refusal: Route '999X' is not present in the live feed, the timetable at this stop, or the observation archive; it may not be a SEQ bus route.

**Answer**: Route 999X is not a recognised South East Queensland bus route — it does not appear in the live feed, timetable, or observation archive for UQ Lakes, so I cannot provide an arrival time for it.

_elapsed 5.9 s_

## pt-journey: How do I get from UQ Lakes to Roma Street station right now?

- **Chose** `plan_journey` on `public_transport` with `{"origin": "UQ Lakes station", "destination": "Roma Street station", "departure_time": ""}`
  - reason: The question asks how to get from UQ Lakes to Roma Street right now, which requires timetable-based journey routing.
- **Returned** (status `ok`, 126 ms)
  - headline: From UQ Lakes station to Roma Street station, leaving at 15:18: take the M2 bus from UQ Lakes stop A at 15:20, arriving Roma Street busway, platform 1 at 15:40 (22 min, no changes). Arriving 2 min earlier with a change: take the M2 bus from UQ Lakes stop A at 15:20, change at South Bank busway station, platform 5 to the 61 bus at 15:30, arriving Roma Street busway, platform 1 at 15:38 (20 min, 1 change). These are timetable times; check the live arrival of the first bus before you leave.

**Answer**: Right now (leaving ~15:18), the simplest option is the M2 bus from UQ Lakes stop A at 15:20, arriving Roma Street busway platform 1 at 15:40 - 22 minutes, no changes. A slightly faster option is the same M2 bus to South Bank busway platform 5 (15:30), then change to the 61 bus to Roma Street busway platform 1 by 15:38 - 20 minutes with 1 change. These are scheduled timetable times, so check the live arrival of the M2 before you leave.

_elapsed 5.4 s_

## pt-feasibility: Can I make it from UQ Lakes to Roma Street station by 9am, and how sure is that?

- **Chose** `assess_journey_feasibility` on `smac-pt-reliability` with `{"origin": "UQ Lakes station", "destination": "Roma Street station", "arrival_deadline": "09:00"}`
  - reason: This tool directly simulates the journey against historical delay data to give a probability of making the 9am deadline, which is exactly what's being asked.
- **Returned** (status `ok`, 426 ms)
  - headline: To be at Roma Street station by 09:00 tomorrow, the latest you can leave UQ Lakes station is 08:40, on the M2 bus then the CLSH train. That gets you there in time about 37 times in 100: you would usually arrive around 09:09, and by 09:11 nine times out of ten. The weak point is the change at Boggo Road station, platform 7, missed about 62 times in 100. Leaving 5 min earlier (08:35) lifts that to 95 times in 100. Note: 'Reduced train timetables' applies to the CLSH train. This is based on how these routes have run in the past, not on where the vehicles are right now.
  - attempts before success: [{"agent": "smac-pt-reliability", "outcome": "ValueError: no agent called 'smac-pt-reliability'"}]

**Answer**: "action": "answer", "text": "Leaving UQ Lakes at 08:40 on the M2 then the CLSH train gets you to Roma Street by 9am only about 37 times in 100 (usual arrival ~09:09, 9-in-10 by 09:11), because the Boggo Road platform 7 transfer is missed about 62% of the time. Leaving 5 minutes earlier at 08:35 instead raises your odds to about 95 in 100, so that's the safer bet."}

_elapsed 5.7 s_

## pt-strike: Is any industrial action or planned disruption affecting the network right now?

- **Chose** `check_service_alerts` on `public_transport` with `{"route": "", "stop_id": "", "active_only": true, "cause": "STRIKE"}`
  - reason: Check current active alerts filtered to industrial action (STRIKE) to see if any strike or planned disruption affects the network now.
- **Returned** (status `ok`, 1609 ms)
  - headline: 1 current service notice about industrial action: 'Reduced train timetables'. By effect: reduced service (1). Only notices with cause STRIKE are counted here; ask again without a cause for every current notice.

**Answer**: Yes — there is currently 1 active industrial action notice affecting the network: "Reduced train timetables" (cause: STRIKE, effect: REDUCED_SERVICE), in effect since 5 May 2026 with no end date, naming a wide set of train routes across Brisbane, Ipswich, Caboolture, Gympie, Rosewood, Shorncliffe, Springfield and related lines. No other current alerts were returned in this query.

_elapsed 6.7 s_

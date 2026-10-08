# Progress Review — 3-minute script (English)

Timing marks are cumulative. Actions in [brackets]. About 390 words spoken; the two live calls give you the pauses.

---

**0:00 — Hook (page open on Background)**

[The Background tab is on screen: pain point, three gaps, literature by role, the three aims, the pipeline strip. Point at the pain point while speaking, then at the pipeline strip.]

"Translink's live feed gives every bus one arrival time. Half of those times are still materially wrong seven minutes before the bus arrives, and some buses never come at all. A passenger, or an agent calling my agent, cannot make a decision on that. My project turns that single time into a calibrated range, a stability score and a no-show risk, and serves it as an MCP capability."

[Click **Live agent**. Click the preset: *Will I make it from UQ Lakes station to Roma Street station by 9:00, and when should I leave?* — model gpt-4o-mini, served descriptions. Press Ask.]

**0:25 — While it thinks**

"What is running on this laptop: a collector has pulled the three GTFS-RT feeds every sixty seconds since the eighteenth of August and keeps every revision. GPS tracks through a hundred-metre geofence give the real arrival, so the label never comes from the feed. Each revision becomes a residual sample; features only use what was known at publication; two models learn residual quantiles; a daily job recalibrates and a weekly job retrains."

[Answer appears. Point at the trace line, then the reply.]

"The model saw nothing but the five tool descriptions. It chose the feasibility tool, the tool ran a Monte Carlo over live delays, and this is the reply: a probability, the weak transfer, and a safer departure."

**0:55 — Aim 1** [click tab; the top shows the live archive counts, the fields, the processing steps, a real residual sample and the 90 feature columns — point at the "revisions in the last 5 min" tile]

"This is the data: every revision since the eighteenth of August, twenty-one thousand of them in the last five minutes, GPS-observed arrivals as labels, ninety causal features. Aim one measured the instability. Only eleven percent of predictions are right when first published; the median prediction settles four hundred and sixty seconds before arrival. The stability score served here is exp of minus mean revision over one-twenty seconds, chosen because it ranked realised error best."

[Click *M2 at UQ Lakes stop A now*.] "This is live: stability, whether the vehicle is reporting, and the ghost risk."

**1:25 — Aim 2** [click tab]

"Aim two learns the residual of the operator's prediction: three quantiles, ranked by pinball loss, with coverage and width as the honesty check. On five untouched days LightGBM's median is twenty-seven percent closer to the true arrival than the operator's, with the narrowest interval. Sparse stops turn out to be a calibration problem, not a sharpness one: raw coverage there is point-seven-two, and density-by-horizon conformal shifts bring every band to eighty. And a negative result I finished this afternoon: at three epochs the graph looked worth one to three percent, but trained to eight epochs the graph and no-graph models are within nought-point-two percent at every density stratum. That advantage was convergence speed, not spatial information. Open: this is a single seed, and validation loss was still falling."

**2:10 — Aim 3** [click tab]

"Aim three asks whether the description changes what an unfamiliar agent does. Sixty questions, three description conditions, two models, a third model as judge. Tool selection rises from sixty-five and seventy-eight percent with names only to one hundred percent with the served text; the failure modes differ, the reasoning model asks instead of calling, the small model guesses argument formats. Relay quality barely moves with the description, so the next step is passenger-wording guidance, condition D."

**2:40 — Blocker** [click tab]

"My biggest blocker: crowding. The SEQ feed publishes no occupancy field, two probes over a thousand vehicles were empty, and the Capacity Tracker has no API. The question for you is whether a data request to Translink for passenger-counter exports is realistic this semester, or whether a Sydney-feed demonstration is acceptable for that part."

**2:55 — Close**

"Everything shown is live from this laptop; the numbers are read from the result files. Questions."

---

## Number sheet (keep beside the laptop)

| What | Number | Where it comes from |
|---|---|---|
| archive | every revision since 18 Aug, ~17.7 GB, 7.3M observed arrivals, 23 service days of samples | Pipeline tab |
| first published already right | 10.7% | stability_study, 23.7M pairs |
| settle lead | median 463 s, p90 1307 s | same |
| stability | exp(−mean \|revision\| / 120 s), 15-min window | Tool 1 |
| punctuality | origin 86.8% vs Translink 89.74%; all stops 71.6% | geofence reconstruction |
| holdout | 2–6 Sep, 17.1M revisions, 1.64M trip-stop pairs | Aim 2 tab |
| LightGBM vs operator | pinball .5 55.7 vs 76.6 (−27%); vs lookup 71.5 (−22%) | holdout |
| STGCN 8 epochs | frozen block: no graph 65.9, graph+path 65.2, LightGBM 59.0; 3 epochs were 68.8 / 67.5 | frozen block |
| graph gain once converged | ±0.2% by density (pair-weighted), −0.4 to −1.1% (revision-weighted): within noise | holdout |
| LightGBM lead on holdout | sparse 4.2%, medium 4.4%, dense 9.4% | holdout |
| calibration | raw sparse .72 → .81 after density × horizon CQR; width 307 → 344 s | holdout |
| decision simulation | 33,924 scenarios; on time .86 (p90) vs .80 (operator) vs .77 (timetable); +30–70 s earliness | decision-v1 |
| features | kinematics/chain/disruption −2%; OD, capacity, calendar, decay: 0 | backtest |
| retrain | weekly, gated: candidate −5% pinball on the newest day | live-retrain |
| ghost risk | untracked 0–5 min 82% never observed vs tracked 12% (upper bound) | ghost_study |
| Aim 3 | 60 queries × A/B/C × 2 models, judge gpt-5.1; selection .65/.78 → 1.00 | ablation_20260910-1047 |
| not done | name permutation, Claude tier, condition D, multi-seed STGCN | — |

## Likely questions, one-line answers

- **Why the residual, not the arrival time?** The operator's prediction already carries private information; learning its error is a smaller, better-posed problem (O'Sullivan 2016).
- **Why does LightGBM beat the graph model?** Tabular features win on this kind of data, and the upstream signal already reaches the tree through the trip's path features, so the graph has little left to add. Training both sides to eight epochs removed the graph's apparent edge entirely.
- **Is the collector really running?** The counters on the Aim 1 tab refresh every ten seconds and the last-poll age ticks; `data/collector/live.sh` shows the same from the terminal. The log file is empty by design: the collector writes to the database, not to stdout.
- **How do you avoid leakage?** Every feature uses only what was known at publication; a fix is usable at the next collector cycle; labels come from GPS, never from the feed. A leakage bug was found and fixed on 3 September.
- **What is 27% of?** Pinball loss at the median on the held-out block; MAE moves the same way, 153 s to 111 s.
- **What does ghost risk mean?** The share of archived predictions in the same route, time and horizon stratum that were never followed by an observed arrival; an upper bound because a missed geofence counts too.
- **Where do the 60 questions come from?** Written for this study, gold labels checked by running the tools; the proposal's ethics section names synthetic queries.
- **Whose key, what cost?** My own OpenAI key; the full grid cost about fifteen cents on the small model, the course Anthropic key is still pending.

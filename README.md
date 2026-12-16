# smac-pt-reliability

**A public transport MCP server that says how sure it is.**

Transit apps show one arrival time per bus. That time is revised about ten times in the
last hour, and nothing on screen says how far off it may be. This server answers the same
questions for South East Queensland, Australia, with the uncertainty included: a
calibrated arrival range, a warning when no vehicle is behind a prediction, and the
probability that a journey makes its deadline.

It speaks the [Model Context Protocol](https://modelcontextprotocol.io) over Streamable
HTTP, so any MCP client can use it.

> **You:** I need to be at Roma Street station by 17:15. When should I leave UQ Lakes?
>
> **`assess_journey_feasibility`:** To be at Roma Street station by 17:15, the latest you
> can leave UQ Lakes station is 16:55, on the M2 bus then the CLSH train. That gets you
> there in time about 55 times in 100 [...] The weak point is the change at Boggo Road
> station, platform 7, missed about 46 times in 100. Leaving 5 min earlier (16:50) lifts
> that to 85 times in 100.

The timetable says the 16:55 departure arrives at 17:09, with six minutes to spare.
(Real output, 16 December 2026, shortened.)

## Tools

| Tool | Question it answers | What comes back |
|---|---|---|
| `get_arrival_prediction` | When will my bus really come? | the operator's time, a p10/p50/p90 range, how much predictions at this stop are moving, whether a vehicle is being tracked, the no-show risk, typical crowding |
| `assess_journey_feasibility` | Will I make it by a deadline? | probability of success, when to leave, the weakest transfer, a safer departure if there is one |
| `get_headway_regularity` | Does this route really run every 10 minutes? | scheduled against observed gaps, how often buses bunch, the live gaps right now |
| `plan_journey` | How do I get from A to B? | timetabled itineraries with transfers |
| `check_service_alerts` | Is anything disrupted? | current notices for a route or stop, and network-wide ones |

There is also a `health` tool. Stops can be given by name ("Cultural Centre station") or
by GTFS stop ID.

Four rules hold for every tool:

- **Plain language first.** Every answer opens with a `headline` sentence that can be
  passed on as it is. The figures behind it follow.
- **No language model inside the tools.** Headlines and numbers are computed in code.
- **Sources attached.** Each response lists the datasets it used.
- **Refusal over invention.** Unknown stops, impossible journeys and missing data return a
  structured status, not a guess.

<details>
<summary>Example: one arrival from <code>get_arrival_prediction</code></summary>

Route 199 at Cultural Centre station, 16 December 2026, abridged:

```json
{
  "predicted_arrival": "2026-12-16T16:05:00+10:00",
  "p10": "2026-12-16T16:04:10+10:00",
  "p50": "2026-12-16T16:06:32+10:00",
  "p90": "2026-12-16T16:10:07+10:00",
  "in_words": "expect it at about 16:06, and no later than 16:10 nine times out of ten; the bus is being tracked live; you may have to stand at this time of day.",
  "prediction_basis": "vehicle_tracked",
  "ghost_risk": {"no_show_share": 0.0, "unconfirmed_share": 0.0, "n": 51058},
  "crowding": {"typical_on_board": 17.9, "level": "may_have_to_stand"}
}
```

</details>

## What we found

We archived every revision of Translink's live predictions from 18 August 2026,
reconstructed when buses actually arrived from their GPS positions, and compared the two.

### Live predictions drift, and they lean early

- Over seven weeks, 181 million revisions were matched to 17.4 million stop visits. Only
  **11%** of visits never had a prediction more than a minute out.
- For the visits that did, the last prediction that far out was typically still on display
  **7.8 minutes** before the bus arrived.
- The median bus comes later than displayed at every horizon: by 31 seconds within five
  minutes of arrival, and by 2.4 minutes at 30 to 60 minutes.
- 16% of predictions had no tracked vehicle behind them. Of those, 89.1% belonged to trips
  that did run, 1.7% to trips that vanished, and 9.2% could not be verified.

### A calibrated range helps people arrive on time

Measured on four held-out days (15 to 18 September, 17.6 million revisions):

| | Operator's time | This model |
|---|---|---|
| Mean absolute error, per revision | 221 s | **126.5 s** |
| On time when leaving by it, deadline 20 min ahead | 85.2% | **91.8%** (using p90) |
| On time when leaving by it, deadline 40 min ahead | 84.5% | **92.3%** (using p90) |

- The median is 43% closer to the true arrival per revision, or 34% closer when each bus
  at each stop counts once.
- The 80% interval contains the true arrival 79.7% of the time, and 79 to 80% in every
  stop-density and horizon group.
- The cost of planning with p90 is 20 to 65 seconds more waiting at the destination.

### A graph neural network did not help

A spatio-temporal graph network over 12,403 stops was no more accurate with the stop graph
than without it, and both versions trailed gradient-boosted trees by 5 to 7%. The trees
are what the server runs.

### Tool descriptions decide whether an AI uses the tools correctly

The same 60 questions were put to four models, changing only the tool descriptions and no
code. The table shows how often the right tool was chosen:

| Model | Names and types only | Plus what each tool does | Full descriptions (served) |
|---|---|---|---|
| claude-sonnet-5 | 85.0% | 95.0% | **100%** |
| claude-haiku-4-5 | 61.7% | 93.3% | **95.0%** |
| gpt-4o-mini | 76.7% | 98.3% | **100%** |
| gpt-5.6-luna | 68.3% | 90.0% | **98.3%** |

Most of the gain comes from stating what each tool does. With 60 questions, the smaller
step from the second column to the third is not statistically established.

## Quick start

You need Python 3.10 or later and an Anthropic API key. The key is checked with one tiny
request at start-up, and the server will not start without it. The tools themselves never
call a model.

```bash
git clone https://github.com/Harris404/smac-pt-harris404.git
cd smac-pt-harris404/src
python3 -m venv .venv
.venv/bin/pip install "mcp>=2.0.0,<3" "httpx>=0.27" "wandb>=0.18" \
    "gtfs-realtime-bindings>=1.0" "numpy>=1.26" "lightgbm>=4.3"
```

**Install the data bundle (36 MB).** It holds the error statistics, delay samples, crowding
tables and model built from our archive:

```bash
.venv/bin/python fetch_tier1.py \
  https://github.com/Harris404/smac-pt-harris404/releases/download/data-2026-11-12/smac-tier1-2026-11-12.tar.gz
```

**Start the server:**

```bash
export ANTHROPIC_API_KEY=...
.venv/bin/python agents/public_transport.py
```

It listens on `http://127.0.0.1:8000/mcp`. The first start downloads Translink's timetable
and indexes it, which takes about a minute. Later starts take a few seconds.

LightGBM needs the OpenMP runtime: `brew install libomp` on macOS, or
`apt install libgomp1` on Debian and Ubuntu.

**Connect a client**, for example Claude Code:

```bash
claude mcp add --transport http seq-transit http://127.0.0.1:8000/mcp
```

### Do not skip the data bundle

Without it the server still starts, but only the timetable, alerts and live-feed features
work properly. Arrival times come without a range. `assess_journey_feasibility` has no
observed delays to draw from, so it treats legs as running on time: for the journey at the
top of this page it answered 100 in 100 instead of 55 in 100. If `delay_strata_used` says
`none`, do not rely on the probability.

### Docker

Docker starts the server on port 8000 and a web console, which lets you try questions in a
browser, on port 8080:

```bash
cp .env.example .env        # then fill in ANTHROPIC_API_KEY
docker compose up -d --build
```

To add the bundle, run the same `fetch_tier1.py` command through
`docker compose exec public_transport python`, then
`docker compose restart public_transport`. In Docker the bundle currently enables the
arrival ranges and delay samples, but not crowding or the LightGBM model. Use the Python
setup above for everything.

## How it works

```mermaid
flowchart LR
    F["Translink live feeds<br/>predictions, positions, alerts"] --> R["Built-in recorder<br/>last 6 hours"]
    T["GTFS timetable"] --> P["RAPTOR journey planner"]
    B["Data bundle<br/>models, error statistics,<br/>delay samples, crowding"] --> M["Calibrated ranges"]
    R --> M
    P --> S["Monte Carlo<br/>2,000 runs per journey"]
    M --> S
    B --> S
    M --> A["MCP tools"]
    P --> A
    S --> A
```

- **Observed arrivals.** Nobody publishes when buses actually arrived. We reconstruct it
  from vehicle positions: where the line between two GPS fixes passes within 100 m of a
  stop, the arrival is interpolated at the closest point.
- **Arrival range.** Three LightGBM quantile models predict the error of the operator's own
  time from 90 features, each using only what was known when the prediction was published.
  Conformal calibration then corrects the interval separately for 12 groups of stop density
  and horizon.
- **Fallback.** The models need four hours of recorded feed. Until then, and for any case
  they do not cover, the range comes from a table of past errors by route, day type, time
  band and horizon. `interval_method` says which one answered.
- **Stability score.** `exp(-mean |revision| / 120 s)` over the last 15 minutes. It ranks
  the coming error best of the four scores we tested, but only weakly (Spearman -0.20).
- **Journey probability.** Each leg draws from observed delays, adjusted to the live feed
  where possible. A missed transfer costs the wait for the next service.
- **Crowding.** The SEQ feed has no occupancy data. The field combines go-card trip
  records, Translink's capacity tracker and a model trained on Sydney's occupancy feed.

## Limitations

- **The archive stopped on 12 November 2026.** The bundle is a snapshot. Its statistics
  will age as timetables and traffic change, and `model.shifts.stale` in the response flags
  this.
- **Crowding is an estimate of typical conditions**, not a live count, and it has never
  been checked against passenger counts in Brisbane.
- **The evaluation covers spring 2026 only.** There is no full year of data, so holidays
  and seasons are not learned.
- **The modelled range is for buses.** Trains, trams and ferries are covered by the
  timetable, live feed and historical statistics where they exist.
- **The bundled model is a later retrain** of the one evaluated above, on 24 October to
  4 November, with the same method.
- **A very first call may be slow** while the timetable loads; one timed out at 45 seconds
  in testing and worked when repeated.

This is an independent project. It is not affiliated with or endorsed by Translink.

## Configuration

All optional, set as environment variables.

| Variable | Default | Meaning |
|---|---|---|
| `HOST`, `PORT` | `127.0.0.1`, `8000` | where the server listens; it has no authentication of its own, so put a proxy in front before exposing it |
| `SMAC_RECORDER` | `1` | `0` turns off the built-in feed recorder, and with it the stability score and the LightGBM model |
| `SMAC_RECORDER_KEEP_S` | `21600` | seconds of feed to keep; below four hours the model never finishes warming up |
| `SMAC_GTFS_REFRESH_S` | `86400` | how often to check for a new timetable; `0` turns it off |
| `SMAC_CACHE_DIR` | `src/.cache` | where the timetable, bundle and recordings are stored |
| `SMAC_BUNDLE_URL` | unset | follow a release and install new bundles without a restart; see `src/bundle_refresh.py` |

## Repository layout

```
src/agents/public_transport.py   the MCP server and its five tools
src/router.py                    timetable and RAPTOR journey planner
src/rtdata.py                    live feeds, error statistics, stability, no-show risk
src/reconstruct.py               observed arrivals from GPS positions
src/recorder.py                  built-in feed recorder
src/crowding.py                  crowding estimates
src/fetch_tier1.py               data bundle installer
src/aim2/                        arrival models: features, training, calibration, tests
src/aim3/                        tool-description experiment
src/*_study.py                   stability, no-show, occupancy and departure-decision studies
src/descriptions.md              how the tool descriptions evolved, with the evidence
application/                     web console
```

## Data sources

| Source | Used for | Licence |
|---|---|---|
| Translink SEQ GTFS and GTFS-Realtime | timetable, predictions, positions, alerts | CC BY 4.0 |
| Translink origin-destination trips | typical passenger loads | CC BY 4.0 |
| Translink Service Capacity Tracker | crowding levels | CC BY 4.0 |
| Transport for NSW GTFS-Realtime occupancy | training the crowding model | CC BY 4.0 |
| Open-Meteo, QLDTraffic | weather and road events as model features | see provider |

## Licence and acknowledgements

Our code is released under the [MIT Licence](LICENSE). The data keeps the licences of its
publishers, listed above.

The server scaffold started from `mcp-tool-kit` by the UQ Smart Mobility Collective: the
response helpers, `health` tool, web console and evaluation runner. Those parts remain the copyright of their authors and are not relicensed here.

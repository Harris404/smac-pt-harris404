# smac-pt-reliability - a public transport agent that says how sure it is

An MCP server for the REIT7820 Smart Mobility Agent Collective. It answers questions
about South East Queensland buses from Translink's live GTFS-Realtime feed and
timetable, and it is built around one idea: the operator's arrival time is a single
number that is often wrong, so every answer here carries a calibrated range, a
stability score, a no-show risk and, where a journey is involved, a simulated
probability of making it. Five tools, one `health`, every response with `sources`.

| tool | what it answers |
|---|---|
| `get_arrival_prediction` | when the next buses of a route reach a stop: the operator's time, a p10/p50/p90 range, how unstable the prediction is, whether the vehicle is reporting, the ghost risk, and how full the bus usually is |
| `check_service_alerts` | current disruption notices for a route or stop, and network-wide ones |
| `get_headway_regularity` | scheduled against observed headway, bunching, and the live gaps right now |
| `plan_journey` | timetable itineraries between two places, with transfers |
| `assess_journey_feasibility` | the probability of arriving by a deadline, from a Monte Carlo over observed delays, and a safer departure if there is one |

## Files

```
src/agents/public_transport.py      the agent: five tools and health
src/crowding.py                     the crowding field of the arrival tool
src/router.py, src/rtdata.py        timetable (RAPTOR) and the live-feed / archive layer
src/reconstruct.py                  GTFS index and the geofence arrival reconstruction
src/descriptions.md                 v1 and v2 tool descriptions with the evidence behind each change
src/eval/tasks.public_transport.json  evaluation cases
src/aim2/, src/aim3/                the research layer: residual quantile models, calibration, the description ablation
application/                        the console that calls the agent the way the Orchestrator will
smac-handshake-test/                the conformance test from the course, unchanged
handshake_report.json               the latest passing report (the proof the course reads)
prompt.txt                          a question for ask.py
docs/, review/                      the spec, data notes and the review console
```

## Setup

Install Docker Desktop. Copy `.env.example` to `.env` at the repository root and fill in
the two required keys:

```bash
ANTHROPIC_API_KEY=...
WANDB_API_KEY=...
```

Nothing starts without a working `ANTHROPIC_API_KEY`; the evaluation also needs
`WANDB_API_KEY`. The other variables in `.env.example` are optional and documented there.

## Run

```bash
docker compose up -d --build        # the agent on :8000, the console on :8080
open http://localhost:8080
docker compose logs -f public_transport
```

On the first start the agent downloads Translink's GTFS package (28 MB) and builds its
timetable index, which takes about ten seconds; the log says so. After that it serves
from the live feed and the timetable.

To run without Docker:

```bash
cd src && python -m venv .venv && .venv/bin/pip install -e . && cd ..
set -a; source .env; set +a
cd src && PORT=8000 .venv/bin/python agents/public_transport.py
```

## Data

Everything the tools need to answer a question is fetched on demand: the live feed, the
timetable, the alerts. Two things live outside the repository and are optional:

- the author's GTFS-RT revision archive (`seq_rt.db`, 19 GB, collected since 18 Aug 2026)
  with its residual statistics and reconstructed arrivals, mounted at `/rtdata`;
- the served residual quantile model and its daily calibration shifts, mounted at `/aim2`.

Set `SMAC_RT_DIR` and `SMAC_AIM2_DIR` in `.env` to mount them. Without them the agent
starts and passes the handshake; the arrival range then comes from the timetable and the
live feed alone, `interval_method` and `health` say what is unavailable, and the crowding,
ghost-risk and feasibility fields degrade to what the timetable supports. The archive is
available on request for the course staff.

## Handshake test

```bash
docker compose run --rm handshake
```

Runs the six checks from the spec against the running agent, with one valid call per tool
from `smac-handshake-test/examples.json`, and writes `handshake_report.json` at the
repository root. The committed report is from 8 Oct 2026: all six checks passed, slowest
call 4.5 s against a 45 s limit. Without Docker:

```bash
python -m venv .venv-handshake && .venv-handshake/bin/pip install -r smac-handshake-test/requirements.txt
cd smac-handshake-test && ../.venv-handshake/bin/python handshake.py http://localhost:8000/mcp --examples examples.json --json ../handshake_report.json
```

## Evaluate

```bash
docker compose exec public_transport python eval/run_eval.py --tasks eval/tasks.public_transport.json
```

Twelve cases: the expected tool, its arguments and time-independent facts about the
output (stop names, route keys, out-of-scope reasons, the presence of `sources`). Every run
is logged to W&B. 12 of 12 pass on 8 Oct 2026.

## Ask your agent anything

```bash
docker compose exec -T public_transport python ask.py < prompt.txt
```

## Choose the model

`claude-haiku-4-5` by default; set `LLM_MODEL=claude-sonnet-5` or `claude-opus-5` in
`.env` and restart. `health` reports the model in use.

## The research behind the tools

- Aim 1, prediction instability: every revision of every prediction is archived; only 10.7%
  of predictions are right when first published, and the median prediction settles 463 s
  before arrival. `prediction_stability` is exp(-mean |revision| / 120 s) over 15 minutes.
- Aim 2, residual quantiles: LightGBM quantile boosters on 90 causal features, calibrated by
  stop-density x horizon conformal shifts refitted daily, retrained weekly behind a gate.
  On four held-out weekdays the median is 34% closer to the observed arrival than the
  operator's time; the graph model (STGCN, with and without spatial relations) trained to
  convergence ties itself and trails by 5-6%, so it is reported, not served.
- Aim 3, tool descriptions: 60 gold queries x three description conditions x four models.
  Tool selection rises from 0.65-0.83 with names alone to 1.00 with the served
  descriptions; relay quality is insensitive to the description.
- Crowding: the SEQ feed publishes no occupancy, so the field combines Translink's go-card
  loads, the capacity tracker, and a model trained on Sydney's occupancy feed whose ranking
  agrees with the tracker in Brisbane.

Evidence and numbers: `src/descriptions.md`, `src/aim2/*.py` docstrings, and the result
files they name.

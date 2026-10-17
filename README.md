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
mcp-agent.toml                      how the UQCloud zone runs the agent (start file, dependencies, writable paths)
DEPLOY.md                           the course's zone deployment guide, kept as upstream ships it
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

The agent listens on `127.0.0.1` unless `HOST` is set; `compose.yml` sets `HOST=0.0.0.0` so the
container port reaches the laptop, and the zone keeps the loopback default.

## Data

Everything the tools need to answer a question is fetched on demand: the live feed, the
timetable, the alerts. Two things live outside the repository and are optional:

- the author's GTFS-RT revision archive (`seq_rt.db`, 38 GB, collected since 18 Aug 2026)
  with its residual statistics and reconstructed arrivals, mounted at `/rtdata`;
- the served residual quantile model and its daily calibration shifts, mounted at `/aim2`.

Set `SMAC_RT_DIR` and `SMAC_AIM2_DIR` in `.env` to mount them. Without them the agent
starts and passes the handshake; the arrival range then comes from the timetable and the
live feed alone, `interval_method` and the `model` block say what is unavailable, and the crowding,
ghost-risk and feasibility fields degrade to what the timetable supports. The archive is
available on request for the course staff.

## Handshake test

```bash
docker compose run --rm handshake
```

Runs the six checks from the spec against the running agent, with one valid call per tool
from `smac-handshake-test/examples.json`, and writes `handshake_report.json` at the
repository root. The committed report is from 17 Oct 2026, run against the zone's public address with its token: all six checks passed, slowest
call 6.8 s against a 45 s limit. Without Docker:

```bash
python -m venv .venv-handshake && .venv-handshake/bin/pip install -r smac-handshake-test/requirements.txt
cd smac-handshake-test && ../.venv-handshake/bin/python handshake.py http://localhost:8000/mcp --examples examples.json --json ../handshake_report.json
```

Once the agent is on the zone, the same test runs against its public address with the zone's
bearer token (`--token`, or `MCP_TOKEN` to keep it out of the shell history): see step 7 of
[DEPLOY.md](DEPLOY.md).

## Deploy to the UQCloud zone

The agent goes online on its own UQCloud zone, which is where the Orchestrator calls it at the
Showcase. There is no Docker on the zone: it clones the repository's default branch, installs
`src/pyproject.toml`, and runs `src/agents/public_transport.py` as a service, as
`mcp-agent.toml` tells it to. The full guide is [DEPLOY.md](DEPLOY.md); the commands, in
order, with the zone name from [coursemgr](https://coursemgr.uqcloud.net/reit7820):

```bash
# 1. Log in with your UQ username and password (nothing shows as you type it)
ssh <uq-username>@reit7820-xxxxxxxx.zones.eait.uq.edu.au

# 2. On the zone: save the Claude API key (sudo asks for your password first, then the key)
sudo mcp-env set ANTHROPIC_API_KEY
sudo mcp-env set LLM_MODEL                # optional: claude-sonnet-5, as in .env

# 3. Make the zone's deploy key. Paste the ssh-ed25519 line into the setup form
#    (choose Deploy key) and wait for confirmation
sudo mcp-deploy --keygen

# 4. Deploy from the repository's default branch, with the git@ address
sudo mcp-deploy git@github.com:uq-smart-mobility-collective/smac-pt-harris404.git
systemctl status mcp-agent                # look for: active (running)

# 5. Leave the zone
exit
```

Then run the handshake test with the token, on the zone or on the laptop (step 7 of
DEPLOY.md), and give the token to the tutor through the setup form. After the first deploy
that succeeds, `sudo mcp-deploy` on its own deploys the latest commit.

### What works on the zone

The zone has the repository and the network, and nothing else: no archive, no model files.
The agent is built for that case and says so in every answer. Checked on 15 Oct 2026 by
installing `src/pyproject.toml` into an empty virtual environment and pointing
`SMAC_RT_DB` at a folder that does not exist: the agent starts, builds its timetable index
into `src/.cache/` on the first start, and passes the handshake.

| capability | on the zone | needs the archive or model files |
|---|---|---|
| timetable: stop and route resolution, `plan_journey` (RAPTOR) | yes, from Translink's GTFS package, downloaded on first start | |
| live feed: operator predictions, vehicle reporting, live headway gaps | yes | |
| `check_service_alerts` | yes | |
| `assess_journey_feasibility` | yes: legs the feed can see use the operator's prediction spread by the fallback residual quantiles; legs it cannot see are simulated on time | the per-route observed delay samples from the archive, which make the simulation honest |
| `get_arrival_prediction`: p10/p50/p90 range | fallback quantiles (`interval_method` says which) | the served LightGBM intervals and their daily calibration shifts (`/aim2`) |
| `prediction_stability` and the ghost risk | not available: no revision history | `seq_rt.db`, `rt_stats.db`, `arrivals.db` (`/rtdata`) |
| `get_headway_regularity`: observed headway and bunching | live gaps only | the reconstructed arrivals |
| crowding field | not available | `crowding_table.npz`, `capacity_table.npz`, `demand_table.npz`, `results/occupancy-v1/` (`/aim2`) |

The tools never fail for a missing file: the missing fields are omitted, `interval_method` and
the `model` block of `get_arrival_prediction` say which quantiles were used and why the model
was not, and the `method` field of every other tool says what it was computed from.

### Getting the model artefacts onto the zone (plan, not implemented)

The small artefacts the zone would need for the LightGBM intervals and the crowding field
are about 50 MB in all: the served boosters under
`data/aim2/results/live-retrain/<date>/` (the q10, q50 and q90 boosters, `lgbm_context.npz`
and `lgbm_bundle.json`, 38 MB on 15 Oct 2026), `data/aim2/live/model.json` with the newest
`shifts_<date>.json` beside it, the three `data/aim2/*_table.npz` tables (crowding, capacity,
demand, 4.5 MB), and `results/occupancy-v1/crowding.json` with `no_seat_lgbm_no_dwell.txt`
(4 MB). The boosters change weekly and the shifts daily, so they do not belong in git. The
plan:

1. **A bundle script**, `data/aim2/bundle.py`, that copies exactly the files `live/model.json`
   names (plus the tables and the crowding model) into `aim2-bundle-<date>.tar.gz`, writes a
   `MANIFEST.json` of sha256 sums, and refuses to pack anything a bundle manifest does not
   name.
2. **A release asset** on the GitHub repository (a tagged release, `aim2-bundle-<date>`),
   which the zone can fetch with a deploy key but which is not a committed binary. The archive
   itself (38 GB) stays on the author's machine.
3. **A fetch step**, `src/aim2/fetch_bundle.py`, run by hand on the zone after `mcp-deploy`:
   downloads the newest asset into `src/.cache/aim2/` (the only writable folder), verifies
   the manifest, and exits non-zero on a mismatch. `SMAC_AIM2_DIR` and `SMAC_LIVE_DIR` then
   point at that folder; `mcp-agent.toml` already lists `src/.cache/` as writable, so no
   zone setting changes. `.gitignore` already excludes `.cache/`.
4. **Stability, ghost risk and the observed headways stay off the zone**: they need the
   revision archive, which is too large and is refreshed every minute by the laptop
   collector. `health` keeps saying so.

The daily calibration shifts would go stale on the zone between bundles; the fetch step
should therefore be re-run whenever a new bundle is published; the `model` block of
`get_arrival_prediction` shows the shifts file and the dates the served boosters were
trained on, so a stale bundle is visible in every answer.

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

- Aim 1, prediction instability: every revision of every prediction is archived (181M
  revisions over seven weeks); only 11% of predictions are right when first published, and
  half are still wrong by more than a minute 7.8 minutes before the bus arrives.
  `prediction_stability` is exp(-mean |revision| / 120 s) over 15 minutes, the definition
  that ranks realised error best of four candidates.
- Aim 2, residual quantiles: LightGBM quantile boosters on 90 causal features, calibrated by
  stop-density x horizon conformal shifts refitted daily, retrained weekly behind a gate.
  On four held-out weekdays the median is 34% closer to the observed arrival than the
  operator's time; the graph model (STGCN, with and without spatial relations) trained to
  convergence ties itself and trails by 5-6%, so it is reported, not served. The graph's
  information adds 0.1% when handed to the boosters as columns and 0.4% as a propagated
  stop embedding; a plain MLP on the same inputs trails the boosters by only 1%, so the
  gap is the graph model's data path, not the graph.
- Aim 3, tool descriptions: 60 gold queries x three description conditions x three models.
  Tool selection rises from 0.65-0.83 with names alone to 1.00 with the served
  descriptions; the deterministic relay score rises from 0.88 to 0.96, the judged one moves
  less.
- Crowding: the SEQ feed publishes no occupancy, so the field combines Translink's go-card
  loads, the capacity tracker, and a model trained on Sydney's occupancy feed whose ranking
  agrees with the tracker in Brisbane.

Evidence and numbers: `src/descriptions.md`, `src/aim2/*.py` docstrings, and the result
files they name.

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
src/fetch_tier1.py, src/aim2/bundle_tier1.py  the zone data bundle: fetched on the zone, built on the laptop
src/aim2/export_tier3.py            thins arrivals.db into the bundle's delay_samples.db (tier 3)
src/recorder.py                     the agent's own feed recorder for a machine without the archive (tier 2)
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

The index then keeps itself current without a restart. A background thread compares the
package's `Last-Modified` header with the index's built time once at start and then every
`SMAC_GTFS_REFRESH_S` seconds (default 86400, one day; `0` turns the refresh off). When
Translink has republished, it builds the new index beside the old one and swaps it in: calls
already running finish on the old timetable, later calls see the new one, and nothing stops
serving. A failed check or build (no network, no disk) is one log line and the old index
stays. `get_arrival_prediction` reports `timetable_coverage.index_built` (the index in use)
and `index_checked` (the last check), so a stale index is visible from outside.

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
into `src/.cache/` on the first start, and passes the handshake. Since 17 Oct 2026 it also
records the live feeds itself there (`src/recorder.py`, below), so the signals that only
need the last few hours of revisions work without the archive.

| capability | on the zone | needs the archive or model files |
|---|---|---|
| timetable: stop and route resolution, `plan_journey` (RAPTOR) | yes, from Translink's GTFS package, downloaded on first start and refreshed in-process when Translink republishes (daily check) | |
| live feed: operator predictions, vehicle reporting, live headway gaps | yes | |
| `check_service_alerts` | yes | |
| `assess_journey_feasibility` | yes, with the tier-3 bundle below: every leg draws from real observed delays, thinned to at most 3 000 per route x day type x band (`delay_strata_used` ends in `:export`); without it, legs the feed cannot see are simulated on time and `delay_strata_used` says `none` | the scheduled headway charged for a missed transfer (900 s assumed on the zone, read from the archive on the laptop) |
| `get_arrival_prediction`: p10/p50/p90 range | lookup v1 quantiles with the tier-1 bundle below (`interval_method` says which); with the tier-2 bundle the served LightGBM intervals once the built-in recorder has four hours of feed behind it (the `model` block says `warming`, then `warm`); none without a bundle | the daily refit of the calibration shifts (the zone applies the shifts the bundle carried) and the confirmed-visit features (`arrivals.db`) |
| `prediction_stability`, per-trip `trail` and `vehicle` continuity | yes, from the built-in recorder: null for the first poll after a restart, then the same definition over the recorder's last 15 minutes | |
| ghost risk | yes, with the tier-1 bundle below | `rt_stats.db` |
| `get_headway_regularity`: observed headway and bunching | live gaps only | the reconstructed arrivals |
| crowding field | yes, with the tier-1 bundle below | `crowding_table.npz`, `capacity_table.npz`, `demand_table.npz`, `results/occupancy-v1/` (`/aim2`) |

The tools never fail for a missing file: the missing fields are omitted, `interval_method` and
the `model` block of `get_arrival_prediction` say which quantiles were used and why the model
was not, and the `method` field of every other tool says what it was computed from.

### Getting the model artefacts onto the zone

The zone cannot hold the archive, so the data it needs arrives in tiers: small bundles
built on the author's machine, published as release assets, fetched into `src/.cache/`
(the only folder the zone lets the agent write). **All three tiers are implemented** and
travel in one bundle: tier 1 (lookup quantiles, ghost risk, crowding), tier 3 (observed
delay samples) and, with `--tier2`, tier 2 (the served LightGBM run, which on the zone warms
from the agent's own feed recorder).

#### Tier 1: lookup quantiles, ghost risk, crowding (implemented, 17 Oct 2026)

Six files, 11 MB unpacked, 6.4 MB as a bundle: `rt_stats.db` (the residual and ghost
strata that `rtdata.residual_quantiles` and `rtdata.ghost_risk` read), the three
`data/aim2/*_table.npz` tables and `results/occupancy-v1/{crowding.json,
no_seat_lgbm_no_dwell.txt}` (what `crowding.py` reads). With them on the zone,
`get_arrival_prediction` serves the lookup v1 intervals (`interval_method` says
`lookup v1: ...`), the `ghost_risk` of every live and timetabled entry, and the
`crowding` field with its typical loads and no-seat level. Checked on the laptop with
`SMAC_RT_DB` pointing at a folder that does not exist: before the bundle the entries carry
no `p10`/`p50`/`p90`, no `interval_method`, `ghost_risk` is null and `crowding` holds
only `status: no_data_for_this_route_stop_and_band`; after it, all three appear and the
handshake still passes.

**Build the bundle** (laptop, with the archive and `data/aim2` in their usual places):

```bash
cd src && .venv/bin/python aim2/bundle_tier1.py       # -> bundles/smac-tier1-<YYYY-MM-DD>.tar.gz
```

The script packs exactly the six files named in `src/fetch_tier1.py` (`TIER1_FILES`) and
nothing else, copies `rt_stats.db` through SQLite's backup API so the nightly refresh
cannot leave it half-written, and writes a `MANIFEST.json` of sha256 sums and sizes into
the archive. `bundles/` is git-ignored: a bundle is a release asset, never a commit.
Re-run it after `rtstats-refresh.sh` or a new crowding table; `--force` replaces the
same day's file.

**Host it** as a release asset on the course repository (the zone's deploy key reads the
repository, and a release asset is not a committed binary):

```bash
gh release create tier1-2026-10-17 bundles/smac-tier1-2026-10-17.tar.gz \
  --repo uq-smart-mobility-collective/smac-pt-harris404 \
  --title "tier-1 data bundle 2026-10-17" --notes "rt_stats.db, aim2 tables, crowding model"
```

The asset's address is then
`https://github.com/uq-smart-mobility-collective/smac-pt-harris404/releases/download/tier1-2026-10-17/smac-tier1-2026-10-17.tar.gz`.
If the repository is private, that address needs a token: pass the asset's API URL instead
(`gh api repos/<owner>/<repo>/releases/tags/tier1-2026-10-17 --jq '.assets[0].url'`)
with a GitHub token in `TIER1_TOKEN` on the zone; the fetcher sends it as a bearer header
and never prints it. Any other https host, or a file copied over with `scp`, works too.

**Fetch it on the zone**, after `sudo mcp-deploy` has put this commit at `/opt/mcp-agent`.
The deployed venv is `/opt/mcp-agent/.venv`; the fetcher needs nothing beyond the
standard library, so it runs there as is:

```bash
ssh <uq-username>@reit7820-xxxxxxxx.zones.eait.uq.edu.au
sudo /opt/mcp-agent/.venv/bin/python /opt/mcp-agent/src/fetch_tier1.py \
  https://github.com/uq-smart-mobility-collective/smac-pt-harris404/releases/download/tier1-2026-10-17/smac-tier1-2026-10-17.tar.gz
sudo systemctl restart mcp-agent
systemctl status mcp-agent                # active (running)
exit
```

(`sudo` because the service owns `/opt/mcp-agent/src/.cache/`; if the service runs as a
named user, prefix the python line with `sudo -u <that user>` instead so the files keep
that owner. `ls -l /opt/mcp-agent/src/.cache` shows who owns the folder.) The fetcher
downloads into `src/.cache/`, checks every member against the manifest, refuses a bundle
with a missing, extra or altered file (exit status 2) and only then moves the files into
`src/.cache/tier1/` in the layout the agent expects: `rt_stats.db` at the top, `aim2/`
below it with `results/occupancy-v1/`. It writes nowhere else. No zone setting changes:
`rtdata.py` falls back to `src/.cache/tier1/rt_stats.db` when `SMAC_STATS_DB` is unset and
there is no `rt_stats.db` beside the archive, and `crowding.py` falls back to
`src/.cache/tier1/aim2` when `SMAC_AIM2_DIR` is unset and `data/aim2` is absent. On the
laptop and in Docker the folder beside the archive is present and still wins.
`src/.cache/tier1/BUNDLE.json` records which bundle is in place. Then run the handshake
against the zone (DEPLOY.md step 7) and call `get_arrival_prediction` for stop 11501,
route M2: the entries should carry `interval_method`, `ghost_risk` and `crowding`.

The strata in `rt_stats.db` are rebuilt nightly on the laptop and the crowding tables
monthly, so a bundle goes stale slowly: build and fetch a new one when they change.

**Not covered by tier 1.** The served LightGBM intervals are tier 2, below; the delay
samples behind `assess_journey_feasibility` are tier 3. `prediction_stability` needs no
bundle at all since the built-in recorder (tier 2 section). The observed headways of
`get_headway_regularity` need the reconstructed arrivals (`arrivals.db`), which stay on the
laptop.

#### Tier 3: observed delay samples for the feasibility Monte Carlo (implemented, 17 Oct 2026)

Without the archive, `assess_journey_feasibility` simulated every leg the live feed could
not see as exactly on time (`delay_strata_used: ["none", "none"]`, `success_probability`
1.0). Tier 3 is one more file in the same bundle, `delay_samples.db` (16.9 MB, 17.7 MB for
the whole bundle): `arrivals.db` (21.6 M rows, 4 GB) thinned by `src/aim2/export_tier3.py`
to the two things the Monte Carlo reads. `delay_samples` holds, per route x day type x
time band, at most 3 000 non-origin schedule deviations chosen by a seeded random sample
(3 540 strata, 1 572 of them capped; 20.6 M observations became 6.5 M). `origin_samples`
holds the departure deviations at trips' first stops per route x stop x day type x band,
the same cap (5 998 strata, none reached it, all 860 k observations kept). `network_pool`
holds the 20 000-sample fallback for routes with under 30 observations, drawn with each
stratum weighted back to its archive count. Delays are packed as int16 seconds, so the
file is a tenth of a row-per-observation copy. The same filters as the readers apply before
thinning, so a stratum that is too thin in the archive (under 30) stays too thin.

`rtdata.delay_samples` and `rtdata.origin_departure_stats` read the export only when
`arrivals.db` is absent and `src/.cache/tier1/delay_samples.db` exists, with the same
fallback order (route x day type x band, then route, then network) and the same return
shapes; every stratum tag then ends in `:export`, so a response says where its samples
came from. On the laptop and in Docker the archive is present and nothing changes. On
strata below the cap the two paths return identical samples (checked: BNFG weekend
am_peak, 760 samples, same quantiles; origin 179 weekend am_peak, 52 samples, same
stats).

```bash
cd src && .venv/bin/python aim2/export_tier3.py          # arrivals.db -> bundles/delay_samples.db, about 6 min
cd src && .venv/bin/python aim2/bundle_tier1.py --force  # now a tier-3 bundle: MANIFEST.json says "tier": 3
```

`bundle_tier1.py` packs `delay_samples.db` whenever `bundles/delay_samples.db` exists
(`--tier1-only` leaves it out) and keeps the bundle name; `fetch_tier1.py` accepts a tier-1
or a tier-3 manifest, requires exactly that tier's members, and lands the export at
`src/.cache/tier1/delay_samples.db`. Hosting and fetching are the tier-1 commands above,
with the new asset; `scp bundles/smac-tier1-<date>.tar.gz <uq-username>@<zone>:/tmp/` and
`fetch_tier1.py /tmp/smac-tier1-<date>.tar.gz` work as well.

Checked on the laptop with `SMAC_RT_DB` pointing at a folder that does not exist, agent on
:8013, UQ Lakes station to Roma Street station by 09:00 (a Saturday): before the tier-3
bundle, `success_probability` 1.0, p90 arrival equal to the timetable, strata `none`;
after it, 0.823 with strata `origin:179/we/am_peak:export` and `BNFG/we/am_peak:export`,
against 0.827 from the laptop agent reading the archive. The remaining difference is the
p90 arrival (09:08 against 09:22): a missed transfer costs the next route's scheduled
headway, which `rtdata.headway_stats` reads from the archive (1 800 s for BNFG at Boggo
Road on a weekend morning) and which the zone still assumes to be 900 s. That table is not
in tier 3. Handshake with `--examples` passed 6/6 on :8013, slowest call 2.3 s.

Rebuild the export when the archive has grown enough to matter (it is a sample, so weekly
is plenty) and ship it in the next bundle.

#### Tier 2: the LightGBM intervals and the built-in feed recorder (implemented, 17 Oct 2026)

Two things were missing on the zone: the model files, and the last few hours of feed
revisions that `aim2/live.py` rebuilds its features from (and that `prediction_stability`,
the per-trip `trail` and the `vehicle` continuity read). Tier 2 ships the first in the
bundle and lets the agent record the second itself.

**The recorder** (`src/recorder.py`). When the archive named by `SMAC_RT_DB` (or the default
path) is absent, the agent starts a daemon thread at process start that polls Translink's
TripUpdates, VehiclePositions and Alerts feeds every 60 s, the same three requests the
laptop's collector makes, and writes them into `src/.cache/tier2/seq_rt.db` with the
collector's exact tables and indexes (`stu_rev`, `stu_dep`, `vpos`, `alerts`,
`tu_vehicle`, `poll_log`; a stop time update is stored only when its time or delay
changed, so every row is a revision). `rtdata.COLLECTOR_DB` then points at that file and
every reader works unchanged. Rows older than six hours are deleted once a minute, so the
file stays at tens of megabytes instead of the archive's 700 MB a day; WAL mode and short
transactions keep the tool threads from ever waiting on it. A failed fetch is one log line
and a `poll_log` row with `ok = 0`; the loop continues. On the laptop and in Docker with the
archive mounted the recorder never starts.

| variable | default | meaning |
|---|---|---|
| `SMAC_RECORDER` | `1` | `0` turns the recorder off; without an archive the readers then answer as before (no stability, no model) |
| `SMAC_RECORDER_KEEP_S` | `21600` | seconds of feed kept; keep it at or above the model's four-hour warm window or the model never leaves `warming` |
| `SMAC_CACHE_DIR` | `src/.cache` | moves the whole cache (tier-1 files, the recorder database, the self-built timetable index); tests use a scratch folder |

**Build and fetch the bundle** (laptop; `--tier2` adds the model files, tier 3 comes along when
`bundles/delay_samples.db` exists):

```bash
cd src && .venv/bin/python aim2/bundle_tier1.py --tier2 --force   # MANIFEST.json: "tier": 2, "tiers": [1, 2, 3]
```

It packs the run that `data/aim2/live/model.json` names (`results/live-retrain/<date>/`:
the q10, q50 and q90 boosters, `lgbm_context.npz`, `lgbm_bundle.json`, 38 MB), `model.json`
itself, the newest `live/shifts_<date>.json`, and the small files `live.py` reads beside
them (`nodes.json`, `routes.json`, `rail_bus_map.json`, `nodes_static.json`), each manifest
entry marked with its tier. `fetch_tier1.py` accepts the tier-2 manifest, requires exactly one
run with all five files and exactly one shifts file, checks that `model.json` names the run
that travelled with it, lands everything under `src/.cache/tier1/aim2/` in the `data/aim2`
layout, and removes older runs and shifts files so the newest file by name is the bundle's.
A later bundle built without `--tier2` clears the model files again. Hosting and fetching are
the tier-1 commands above with the new asset (33.7 MB on 17 Oct 2026, sha256
`661b9c95a288e051...`):

```bash
scp bundles/smac-tier1-2026-10-17.tar.gz <uq-username>@reit7820-93c09c21.zones.eait.uq.edu.au:/tmp/
ssh <uq-username>@reit7820-93c09c21.zones.eait.uq.edu.au
sudo /opt/mcp-agent/.venv/bin/python /opt/mcp-agent/src/fetch_tier1.py /tmp/smac-tier1-2026-10-17.tar.gz
sudo systemctl restart mcp-agent
journalctl -u mcp-agent -n 20            # "recorder: no archive at ...: recording the live feeds into ..."
```

No zone setting changes: `aim2/dataset.OUT_DIR` (hence `live.LIVE_DIR`) falls back to
`src/.cache/tier1/aim2` when `SMAC_AIM2_DIR` / `SMAC_LIVE_DIR` are unset and `data/aim2`
beside the archive is absent, the same rule `crowding.py` already used. The deployed venv
needs `lightgbm` and `numpy`, which `src/pyproject.toml` already lists.

**Honest limits.**

- *Four hours of warm-up after every restart.* The model's features need the revisions,
  positions and alerts of the last four hours (`live.WARM_H`); the recorder starts empty, so
  after a restart the `model` block says `state: warming` and the entries carry the lookup
  v1 intervals until the recorder's oldest `poll_log` row is four hours old (less when the
  service day began under four hours ago). The archive-backed laptop is warm after the
  first refresh, as before.
- *The daily shifts go stale.* On the laptop `aim2/live_calibrate.py` refits the density x
  horizon shifts every morning; the zone applies the shifts file the bundle carried and the
  `model` block reports its `age_days` and `stale: true` after seven days. Build and fetch a
  new bundle to refresh them (and the weekly retrain's boosters).
- *No confirmed visits.* Geofence confirmation needs the reconstruction's `arrivals.db`,
  which stays on the laptop; on the zone the model's confirmed-visit features hold their
  "none yet" values, and `get_headway_regularity` keeps its live gaps without observed
  headways. The first poll after a restart has no revision pairs yet, so
  `prediction_stability` is null for that one minute.
- *Size.* About 100 000 revisions and 25 000 positions an hour on a Saturday evening; six
  hours of them are a few tens of megabytes of SQLite plus the WAL file, and one poll cycle
  is three requests of about 0.7 MB in total.

**Checked** on the laptop on 17 Oct 2026 (Saturday evening), agent on :8017 with
`SMAC_RT_DB` pointing at a folder that does not exist, `SMAC_CACHE_DIR` at a scratch folder
holding the fetched tier-2 bundle, `SMAC_GTFS_DB` at a copy of the index. Stop 1882 (UQ
Lakes station), route M2, after one poll: `prediction_stability` 1.0 with 6 visits tracked
and 0 revisions (null before the first poll), `model.state: warming` with
`shifts_2026-10-16.json` found (age 1 day). After 21 polls (20 minutes): `prediction_stability`
0.87 (4 visits, 8 revisions, mean 16 s), `revision_trail` and `vehicle` populated (14-15
positions, 0 dropouts), `model.state` still `warming` as expected, intervals from lookup v1;
`poll_log` 63 rows (21 per feed, all ok), `stu_rev` 39 961, `vpos` 7 887 rows, database 5.8 MB
plus a 4.9 MB WAL. Handshake with `--examples` passed 6/6, slowest call 3.5 s. The
four-hour mark was not waited for; the laptop's archive-backed instance exercises the warm
path every day.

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

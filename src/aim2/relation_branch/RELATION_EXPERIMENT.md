# Real operating relations: incremental-signal screening

Optional extension: [same-direction partial overlap and relative skip-stop evidence](OVERLAP_EXPERIMENT.md).
Without `--expanded-relations`, the original three arms below remain unchanged.

This experiment asks whether operating relations explain additional **official
ETA residual** variation beyond the complete current LightGBM feature set.
It does not change the live agent, existing model bundles, labels, calibration
or test dates. It is not an experiment designed to make a GNN win.

## Three matched arms

| Arm | Inputs |
| --- | --- |
| `baseline` | All current `lgbm.build_matrix` fields, including tripfeat v3 and raw/GPS/revision history |
| `static_own` | Baseline + archived direction/shape/pattern and this vehicle's upstream deviation trend |
| `relations` | `static_own` + recently confirmed **other-vehicle** target-approach section events |

The extra middle arm separates better static/own-trip information from the
incremental value of other vehicles. Compare `relations` with BOTH controls.
All arms use identical sampled rows, seeds, training priors, quantile losses,
model-selection dates and training budgets. No row is excluded just because
the new feature is missing. Missing trip caches abort rather than silently
weakening the baseline. Raw string IDs are categorically encoded from training
only; unseen validation IDs remain missing.

The default is 25,000 revisions per training day (8 days) and 50,000 per
validation day (2 days), seeds 0/1/2, up to 1,500 boosting rounds with patience
50, and 2 CPU threads. The LightGBM capacity/hyperparameters follow the current
baseline (127 leaves, minimum 200 observations per leaf). This is a **sampled
screen**, not a numerical comparison with the older 6-million-row training run.

## Definitions and fields

Static semantics are read from an experiment-local sidecar built from one
archived GTFS package. The live newest-wins index is never used for the new
relations. `direction_id` is a within-route direction label, not a universal
compass bearing. A pattern is a hash of `shape_id` and ordered stop IDs, not
the arbitrary numeric spacing of `stop_sequence`.

A common directed section requires identical ordered stop endpoints, monotone
projection onto the shape within 120 m, shape lengths within 10%, and the 17
ordered geometry samples within 30 m. Sections shorter than 20 m are missing.
This deliberately excludes partial overlaps and express trips skipping stops.
Geometry agreement is an operational proxy, not proof of shared lanes.

For the section immediately approaching the predicted stop:

`excess_seconds = (confirmed arrival at B - confirmed departure at A)
                  - (scheduled arrival at B - scheduled departure at A)`

Only two consecutively scheduled, first-confirmed visits of the same vehicle
and snapshot form a section event. Actual duration must be in (0, 3600] seconds
and scheduled duration in [0, 3600]. GPS interpolation across gaps exceeding
300 seconds is disabled. A skipped stop is not silently treated as adjacent.

| Fields | Meaning |
| --- | --- |
| `rel_static_known`, `rel_direction`, `rel_shape`, `rel_pattern` | Point-in-time static availability and identity |
| `rel_approach_length_m` | Shape-derived target-approach section length, approximate metres |
| `own_up_n` | Number of this trip's confirmed visits strictly upstream of the target |
| `own_dev_delta_s` | Latest upstream schedule deviation minus the immediately preceding stop's deviation |
| `own_dev_slope_s_per_min` | That change per actual elapsed minute |
| `own_recovery_s` | `max(-own_dev_delta_s, 0)`; positive means recovery |
| `own_event_age_s` | Time since the latest upstream confirmation became available |
| `rel_5m_*`, `rel_15m_*` | Other-vehicle events measured within 5/15 minutes and already confirmed |
| suffix `n`, `vehicles`, `cross_route_n` | Section-event count, distinct vehicle count, cross-route event count |
| suffix `excess_p50_s`, `excess_p90_s` | Median and 90th percentile of observed section excess time |
| suffix `age_s`, `release_age_s` | Age of newest measurement and most recent confirmation, respectively |
| suffix `same_route_fraction`, `same_pattern_fraction` | Fractions of eligible events matching the query's route/pattern |
| suffix `common_path_m_mean` | Mean total length of common sections within the query's remaining path; not necessarily contiguous |

The query vehicle comes from GPS already available at issue time. If its
identity is unavailable, other-vehicle fields remain missing rather than
asserting that an event came from a different vehicle. Same vehicle IDs are
excluded even across different trip IDs. Same trip/day is excluded too.
GPS passage times remain reconstruction proxies. Near-simultaneous inferred
passages can make the un-clipped per-minute trend very large; it is not a
measurement of an exact physical recovery rate. A timing audit is distinct
from establishing the accuracy of those passage-time measurements.

## Causality, alignment and provenance

- GPS events use the existing first-confirmation replay. A fix becomes usable
  at the **next recorded collector cycle**; no next cycle means unavailable.
  There is no final flush of unfinished visits and no retrospective `observed`
  table or target residual used to construct these features.
- Actual event evidence must satisfy `known_ts <= prediction obs_ts`. Windows
  also check the measurement's actual time: an old visit confirmed late is
  not counted as a fresh measurement. Saved caches include each sample's
  maximum evidence timestamp and an explicit violation count.
- GTFS eligibility is the later of the zip filename's UTC release stamp and
  its preserved local mtime. This conservative **archive proxy is not an audit
  of historical download commit time**. Missing historical packages/trips
  remain missing; future packages are never used as a fallback.
- Existing residual NPZs do not contain trip IDs. Restore identity using
  `(issue time, route, stop, full stop sequence, predicted arrival, published
  delay)`. Do not use `y` or eventual arrival to pick a trip. Ambiguous keys
  fail closed and are counted. Duplicate sample rows are retained.
- Caches bind ordered source rows, observable input fields, code hashes,
  archive hashes/eligibility and node/route order. Collector prefix counts and
  row high-water marks detect historical backfill. They assume archive rows
  are append-only, not edited in place; they are not content signatures.
- Replay uses a three-hour warmup and the existing 04:00 service-day mapping
  for GPS. GTFS-RT prediction identity uses its explicit `start_date`. Coverage
  limitations around service-day boundaries must be disclosed.

The new features do not retroactively fix the existing baseline's separate
poll-start timing, newest-wins static priors/history, target reconstruction or
training-boundary limitations. Both arms inherit them equally; this screen
must not be advertised as fully validated deployment performance.

## Run and inspect

From `agent/src`:

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m unittest aim2.test_relation_features -v
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m aim2.relation_diagnostic --prepare-only
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m aim2.relation_diagnostic --resume /absolute/path/to/relation_signal_RUN
```

Without `--prepare-only`, preparation is followed by fitting. Reads are indexed,
chunked and throttled; an initially live collector becoming stale aborts the
build. Run one archive replay at a time. Completed experiment directories are
not overwritten. `protocol.json` and `design.npz` freeze the prepared design;
`progress.json` is incomplete work, and only `results.json` marks completion.

## Evaluation and interpretation

Report pinball .1/.5/.9, median MAE, raw PICP, width, quantile coverage and raw
crossings. The quantile postprocessing is identical to current LightGBM's
cumulative maximum. **No CQR is fitted here**; raw PICP need not equal 80%.
Report identical-row gains by date, density, horizon and availability of the
new other-vehicle signal. All baseline fields remain present in every arm.

Positive paired gain means reduced loss. Trip/day-identity cluster bootstrap
intervals exclude unmatched identities and disclose that coverage; they do not
treat every revision as independent. With only two validation dates, these
intervals cannot establish robustness to new dates. Validation also selects
boosting iterations, so these are exploratory selection scores, not an unbiased
final evaluation. Feature gain importance is descriptive, not causal proof.
Common corridor/day disturbances can also correlate different trip clusters;
the trip bootstrap does not remove that dependence.

If `relations` improves on `static_own` across seeds/dates, there is evidence
that this representation of cross-vehicle information adds predictive value.
If only `static_own` improves, do not attribute that gain to neighboring buses.
If neither improves, report “no incremental gain detected at this coverage and
budget,” not “no useful relation can exist.” Freeze the selected design before
independent calibration and an untouched future test in a later experiment.

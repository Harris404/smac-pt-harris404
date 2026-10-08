# Aim 2: causal history repair (3 September 2026)

New opt-in V2 (6 September; original training remains paused): [joint event records, feature pruning, and directed interval-event GNN — Chinese report](/Users/paris404/Desktop/REIT7820/agent/src/aim2/EVENT_V2_REPORT.zh.md). The independent [V2 calibration/test runner](/Users/paris404/Desktop/REIT7820/agent/src/aim2/EVENT_V2_EVALUATION.md) is now implemented and regression-tested; only a completed run's result manifest establishes that its held-out stages finished, not the presence of the runner or old smoke outputs.

Optional relation extension: [directed partial overlap, skip-stop evidence, and GPS subsegment durations](OVERLAP_EXPERIMENT.md).

Matched real-data rerun: [LightGBM and STGCN with independent calibration/test](COMPARISON_EXPERIMENT.md).

## Status

The original models used realised residuals (`y`) from recent prediction-issue
bins as dynamic features. Those outcomes were often still in the future.
The original results in `data/aim2/results/` must **not** be used as evidence
of deployable accuracy or graph benefit. They are preserved, not overwritten.

New training writes to
`data/aim2/results/causal-v4/independent-cal-v1/bound-calibration-v1/` and records
`feature_version = raw-feed-history-v4-causal-gps`. v3 added observed schedule
deviation, but its batch-generated `t_known` could precede confirmation and its
closest-pass match could change with future GPS. v3 is not valid deployment
evidence. Earlier result files are preserved. Rebuild history and retrain:
old caches are rejected, not silently reused. A successful unit or smoke test
does not supply replacement accuracy metrics.

## What changed

- `residuals_*.npz` remains the supervised target dataset:
  `y = GPS-reconstructed arrival - operator prediction`.
- `history.py` independently reads raw `stu_rev` records into `history_*.npz`.
  It never joins retrospective `observed` labels and never filters on `y`. Thus predictions
  with no eventual reconstructed arrival also contribute to history.
- Historical features are revision count, mean operator-published delay,
  mean prediction horizon, and explicit missing-delay masks/counts, plus
  causally confirmed schedule-deviation means/counts/masks at stop and route level.
- GPS features are replayed from raw `vpos`, using `CausalTripReplay`, also
  used by `reconstruct.py --stream`. Each fix updates only the trace prefix.
  The first visit is final only after a later segment is wholly outside the
  fence; no final flush invents events still inside. Later, closer passes
  cannot replace emitted visits. Projection coordinates use fixed stop data.
- The archive timestamps a collector cycle's START, not its commit. Offline
  replay releases each fix at the NEXT recorded cycle start, which proves the
  previous cycle committed under the existing single-collector loop. Missing
  successor cycles are not replaced by a guessed 60-second delay. Previous-day
  fixes are replayed too, for events released after the service-day boundary.
- Offline availability is a conservative, continuously running service replay,
  not a record of the actual stream process's uptime or publication latency.
  The live process stamps new publications with wall-clock time. Batch label
  reconstruction no longer invents `t_known` or overwrites an existing stamped
  publication. Legacy stamped rows remain, but Aim 2 no longer reads them.
- Both models consume only completed five-minute bins before the target bin.
  At 08:05 they can use records from 08:00–08:04:59, but cannot see either
  08:05 records or a realised error that becomes known at 08:25.
- Residual-based static priors are fitted on **training labels only**, then
  frozen for validation/calibration/test. They are learned offline priors, not
  recent observed residuals. Never refit them using held-out targets.
- Cache identity includes feature version, day, ordered stop IDs and route IDs.
  Missing or incompatible history fails closed; there is no leaky fallback.
- Fixed the 3600-second horizon boundary and monotonic quantile postprocessing;
  added an explicit STGCN seed and separate smoke-result names.

Keep three quantities distinct: published delay, causally confirmed schedule
deviation, and the target prediction residual. Historical observations must
not be replaced by the retrospective arrival labels, even when the latter
are geometrically closer matches.

## Reproduce

From the `agent/src` directory, using the existing virtual environment:

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m unittest discover -s aim2 -p 'test_*.py' -v
.venv/bin/python aim2/history.py --all
.venv/bin/python aim2/lgbm.py
.venv/bin/python aim2/stgcn.py --seed 0
.venv/bin/python aim2/stgcn.py --no-graph --seed 0
```

History construction scans the raw archive but does not rewrite it. Reads are
chunked into short transactions and throttled; if an initially live collector
becomes stale the build aborts rather than continuing to compete for I/O.
Run large preprocessing/training sequentially when sufficient resources are
available. To rebuild a single history day use `--date YYYY-MM-DD`.
There is no need to rerun batch `reconstruct.py` or regenerate residual labels
for this feature-only repair. It does not restart any running collector or
stream process. Restart a live stream separately to load changed source code.

## Regression coverage

Tests cover the 08:00/08:05/08:25 example, changed/absent held-out labels,
future/current-bin exclusion in both model paths, unseen-outcome history rows,
missing delays, raw archive pagination, cache mismatch, and tiny end-to-end
LightGBM/STGCN/graph-disabled runs with real libraries and synthetic data.
GPS tests additionally cover long gaps, delayed poll availability, no successor
poll, unfinished visits, closer future revisits, prefix invariance through both
feature consumers, deterministic ties, cross-day release, and preserving live
publications when retrospective labels are rebuilt.
Split tests reject missing, empty, overlapping or out-of-order date blocks.
End-to-end tests change calibration labels and test labels separately in real
LightGBM, graph STGCN and no-graph STGCN runs. Selected iterations/epochs, saved
model parameters and raw predictions must remain identical. Calibration labels
may change CQR shifts; test labels must not change shifts or any predictions.
Tests also check that calibration is not loaded until model selection finishes,
test is not loaded until shifts are fixed, and uncovered STGCN calibration rows
are excluded (with usable/total counts disclosed).

## Independent calibration split (4 September 2026)

Both training entry points use the same four chronological blocks:

| Split | Prediction-issue service dates | Permitted use |
| --- | --- | --- |
| `train` | 18–25 August 2026 | Fit model, residual priors, lookup and density strata |
| `val` | 26–27 August 2026 | LightGBM early stopping / STGCN best epoch only |
| `cal` | 28–29 August 2026 | Fit CQR shifts after freezing the selected model |
| `test` | 30 August–1 September 2026 | Final raw and calibrated scores only |

The final test dates are unchanged. The last two former training days become
validation, and the former validation block becomes calibration. No validation
rows are concatenated back into training, and the selected predictors are never
refitted or reselected after calibration. Label datasets and feature histories for `cal` are
loaded only after **all** LightGBM quantile boosters / the best STGCN checkpoint
are frozen; `test` is loaded only after CQR shifts have been fixed. Missing days
or too few eligible calibration rows fail explicitly; validation is never used
as a fallback calibration set.

LightGBM calibrates on the complete calibration block, not its capped validation
sample. STGCN calibrates on every row with an eligible history window, without
the per-window sample cap; `--smoke` still uses its disclosed 24-window subset.
Reports save exact split dates, `evaluation_protocol`, best iterations/epoch,
and calibration total/used sample counts. `independent-cal-v1` versions the
evaluation protocol, not the history features; compatible v4 caches can be
reused, but earlier three-way results cannot be relabelled as four-way results.

"Independent" here means **held out from this run's fitting and model
selection**, not that successive bus observations are statistically independent.
Time dependence, distribution shift and label availability at split boundaries
remain separate issues. Moreover, these historical dates were already used in
earlier training/diagnostics/test reports. Repartitioning does not erase that
exposure: a fresh untouched future holdout is needed for a confirmatory claim.
Do not select architectures, seeds, graph relations or calibration variants
using the new `cal` or `test` scores; those decisions belong to `val`.
The [CQR paper](https://arxiv.org/html/1905.03222v1) assumes exchangeability for
its standard marginal-coverage result. This pipeline does not assert that
assumption holds, or promise 80% coverage on every day, horizon or density group.

## Interpretation and remaining limits

- Evaluate `[q10, q90]` against nominal **80%** coverage, and each quantile
  separately against 10%/50%/90%. Report interval width and pinball loss too.
- Compare all models on identical held-out rows and density strata, with
  repeated seeds/day-level uncertainty before claiming a spatial advantage.
- Existing labelled samples still condition evaluation on successful GPS
  reconstruction, bus non-origin stops, and `|y| <= 3600s`. Coverage on that
  subset is not a guarantee for all buses, cancellations or severe outliers.
- The split is by prediction-issue service day. Audit outcome availability at
  split boundaries, archived GTFS versions, reconstruction quality and
  train-only priors before making a final deployment-accuracy claim.
- Replay holds the GTFS index fixed and assumes the single sequential collector
  in `data/collector/collect.py`. It does not recover exact commit timestamps or
  repair the separate poll-start timing of raw `stu_rev`/prediction samples.
- CQR now uses its own held-out chronological block, but that alone does not
  establish exchangeability or restore an untouched historical test set.
  Crossed bounds before output processing are guarded as described below.
- The live MCP agent still uses empirical lookup, not these trained models.
  Fixing offline feature history does not change live journey probabilities.

## Calibration output contract

`metrics.apply_conformal` applies **signed one-sided CQR with median anchoring**:

```
lower = min(raw_q10 - d_lo, raw_q50)
median = raw_q50
upper = max(raw_q90 + d_hi, raw_q50)
```

Negative shifts may still shrink a valid interval. Anchoring only expands the
signed-CQR set to contain the unchanged median; it is not a silent endpoint
sort. A crossed signed interval can become a zero-width point interval. Counts
of pre-anchor crossings, each anchored endpoint and zero-width intervals are
saved in `calibration_output` and must be disclosed when interpreting width.
Scores reject non-finite, mismatched or unordered quantiles rather than allowing
negative interval widths. Insufficient calibration samples for the requested
finite-sample rank raise an error rather than silently returning no correction.

LightGBM and both STGCN paths use this helper and save calibrated predictions.
The STGCN calibrated arrays cover only `cqr_row_index`, while its raw arrays
retain the original full-row layout. Calibration shifts are saved at full
precision. CQR does not alter q50, its MAE, or its pinball loss. This output
convention does **not** establish exchangeability or conditional coverage, and
does not retroactively repair earlier result files. The separate four-way
pipeline above addresses calibration/model-selection reuse.

## Bound forecasts and density-group (Mondrian) calibration

The new artifact protocol addresses three separate failure modes: mixing a
saved model with newly computed priors/data, inconsistent graph reconstruction,
and discarded calibration diagnostics. It does not change the split dates or
claim improved accuracy without rerunning the experiment.

At the end of model selection, each training entry point saves a frozen context:
ordered stop/route IDs, training-only density strata and the priors actually
used by that model. STGCN also saves the source graph arrays and ordered relation
configuration. A unique run ID and SHA-256 manifest bind this context to the
selected model files, feature versions, training/validation dataset fingerprints,
and full-row calibration/test forecasts. Dataset fingerprints cover inputs,
labels, derived fields, date lists, dtypes and row order. Prediction masks record
which rows were actually evaluated, including smoke subsets.

The manifest is published only after the complete run is written. Missing or
changed model/context/prediction files, reordered stop IDs, changed dates,
reordered samples or modified labels fail explicitly. These hashes guard against
accidental mixing; they are not signed provenance or a statistical guarantee.

Mondrian calibration now reads the **saved CAL forecasts** and the frozen
strata, validates their identities, and computes group-specific signed CQR
shifts. Only then are TEST labels/forecasts read and validated for scoring.
It never reloads training labels, recomputes priors or rebuilds a graph from the
current database. Consequently it no longer has a second, diverging STGCN
reconstruction path. Any checkpoint reconstruction should use the shared
`stgcn.build_adjacencies` function, including zero-hop and missing-directed-edge
fallbacks. No-graph remains self only; this repair does not change its capacity.

After training the bound artifacts, run:

```bash
.venv/bin/python aim2/mondrian.py --lgbm --stgcn stgcn_v4 --stgcn stgcn_v4_nograph
```

Use the tags actually passed to training (`stgcn` is the default, not
`stgcn_v4`). Calibration no longer imports the LightGBM or PyTorch runtime,
so the models can be calibrated in the same process. Output is per model tag:
`mondrian_<tag>.json` and `mondrian_<tag>_test_pred.npz`, preventing a no-graph
report from replacing the graph report. Saved calibrated arrays include their
source run ID, dataset fingerprint and original row indices.

Every group records full-precision shifts, its calibration row count, the count
of scores actually used and an explicit fallback reason. Fewer than 2,000
calibration rows use global shifts; unseen groups also use global shifts and
are reported separately. This threshold counts feed revisions, not independent
bus trips, and does not establish group-conditional coverage. Group and total
diagnostics retain pre-anchor crossings, lower/upper anchoring and zero-width
intervals. Integer input arrays are promoted to floating point before applying
fractional shifts. Both global and Mondrian reports preserve these diagnostics.

Earlier results in the parent directory remain untouched. They lack the
original frozen context and bound calibration forecasts, so they cannot safely
be retroactively certified by computing new hashes today. A new training run is
required to create the complete bundle; compatible v4 history caches can be
reused. No raw collector scan, history rebuild, full model retraining or service
restart is performed merely by this code repair.

Tests cover artifact round-trips and corruption, model/data mixing, row and
node-order changes, legacy/incomplete bundles, graph fallback reconstruction,
per-group/fallback behavior, integer inputs, precision and diagnostic counts.
Tiny real training runs for all three model paths also go through the actual
Mondrian entry point and must reproduce the original global-CQR scores without
reloading training data or feature history.

## Neighbour-signal diagnostic

```
.venv/bin/python aim2/neighbor_diagnostic.py
```

This is a fixed-budget **LightGBM feature ablation**, not a full STGCN benchmark.
It screens whether neighbouring published information has incremental value:
own/route history; +route neighbours; +same-heading spatial neighbours;
+transfer neighbours; and separate upstream/downstream route controls. Every
variant uses the same sampled rows, seeds, 120 boosting rounds and parameters.
Three quantiles are fitted, with no early stopping or CQR. The final training
day is an embargo; only the remaining training days and the current shared
validation days are accessed. Neither calibration nor final test is used.
Under the four-way protocol this means training on 18–24 August, embargoing
25 August and validating on 26–27 August. Previously saved diagnostics used
the former split and keep their original recorded dates; they are not rerun or
reinterpreted automatically.

Only the explicitly allowlisted raw fields of recognised history caches are
read, never the v3 outcome channels. Whole source bins are conservatively
released at the first recorded collector-cycle start at/after bin end. This
may delay history by another bin, so it is not numerically identical to the
production feature loader. Reusing raw fields here does not weaken v4's cache
rejection in model training.

Outputs under `data/aim2/diagnostics/neighbor_signal_<UTC timestamp>/` include
per-seed scores, paired per-day MAE gains, density/horizon strata, neighbour
availability (revision-weighted and unique-stop/time-cell weighted), graph
direction/topology counts, descriptive correlations and row-aligned predictions.
Static GTFS direction is not evidence of a shared road or causal propagation;
correlation with remaining prediction error is descriptive, not a partial
correlation proof. Two validation days cannot establish robust across-day
significance. Repeated revisions and the original label-selection filters remain
limitations. No result here establishes that a full-data STGCN must win.

## Real operating relations (6 September 2026)

The new `python -m aim2.relation_diagnostic` screen retains the complete current
LightGBM baseline, then adds archived shape/direction/path semantics, own-trip
deviation trends, and finally other vehicles' causally confirmed common-section
events. It uses train/validation only and leaves old model bundles and the live
index untouched. See [the feature dictionary, temporal contract and reproduction
instructions](RELATION_EXPERIMENT.md). This sampled screen is distinct from the
older neighbourhood-mean diagnostic above and from a full final-test benchmark.

# V2 independent calibration and final-test runner

The opt-in runner `aim2.event_evaluation` completes the V2 workflow without
resuming or modifying the paused V1 experiment. It is separate from the
earlier V2 smoke checks; smoke artifacts are explicitly rejected.

Completed single-seed run (7 September 2026): [result interpretation](/Users/paris404/Desktop/REIT7820/data/aim2/diagnostics/event_v2_full_20260906171859Z/RESULTS_SUMMARY.zh.md), [full metric report](/Users/paris404/Desktop/REIT7820/data/aim2/diagnostics/event_v2_full_20260906171859Z/EVALUATION_REPORT.zh.md). This run used 200,000 training, 100,000 validation, 100,000 calibration and 150,000 test rows, with 117 retained columns. Completion does not by itself establish GNN benefit or deployment accuracy.

## Fixed protocol

| Phase | Service dates of prediction issue | Use |
| --- | --- | --- |
| Training | 18–25 August 2026 | Fit models, numeric/category transforms; mechanical column audit |
| Validation | 26–27 August 2026 | Quantile booster early stopping / neural best epoch |
| Calibration | 28–29 August 2026 | Fit signed one-sided CQR after every model is frozen |
| Test | 30 August–1 September 2026 | Score frozen raw and calibrated predictions only |

The current run reuses the previous fixed train/validation sample identities:
25,000 training rows per date, 50,000 validation rows per date. Calibration
and test use at most 50,000 deterministic sampled rows per date. All models
use the same held-out rows. There is one predeclared seed, 0, not a seed chosen
after observing results. No new supervised feature-search pass is part of
this run; the training-only mechanical feature manifest is frozen.

Models are V2 LightGBM, the matched STGCN temporal + flat-event model, the
STGCN temporal + directed-event GNN, and a deterministic training-only
historical quantile lookup. Official uncorrected point ETA is scored for MAE
and pinball 0.5, not assigned an invented prediction interval.

LightGBM retains the V2 defaults (1,500 maximum rounds, patience 50). Neural
models retain 8 maximum epochs, patience 3, 16 temporal channels and a
32-dimensional event representation. Best-epoch-at-budget-limit and parameter
counts are disclosed. The event and flat branches are not parameter matched.

## Phase gates and artifact contracts

1. `evaluation_protocol.json` binds code, train/validation data, selected
   columns, training priors/context, dates and budgets.
2. All three trained models must be complete and from the same input,
   code, seed and budget before `frozen_models.json` is written.
3. Calibration inputs are constructed with frozen baseline priors,
   training-selected columns and training-fitted temporal normalization.
   Events are replayed using the same `known_ts <= issue_ts` contract.
4. Raw calibration forecasts are bound to checkpoint and row hashes. The
   calibration offsets are saved before any test dataset is prepared.
5. Test features and forecasts are bound to the fixed calibration artifact.
   Test labels influence scoring, not fitting, feature selection or shifts.
6. Model/source/data/schema changes fail closed. Completed stages can be
   verified and reused; partial held-out days have their own manifests.
   An interrupted incomplete model is preserved and requires an explicit
   restart decision, never silently treated as complete.

The runner owns its own `grids/` for held-out dates. It reads original
training grids and context from the frozen source run without changing them.
Inference processes are separate for Torch and LightGBM to avoid the native
OpenMP conflict in this environment.

## Calibration and reporting

The primary probability comparison is global CQR, with density × horizon
Mondrian CQR predeclared as a secondary comparison. Groups with fewer than
2,000 calibration rows and unseen groups fall back to the global shifts.
Both methods use the existing median-anchored signed-bound convention.
The q50 forecast is unchanged; negative interval widths are rejected.

The final report includes raw/global/Mondrian pinball 0.1/0.5/0.9, median MAE,
PICP, width and marginal quantile coverage error. Breakdowns include date,
density, horizon, event availability, candidate count, overlap quality,
freshness and GPS versus endpoint-only evidence. Calibration anchoring,
crossing, zero-width and fallback diagnostics are retained.

The paired event-GNN/flat comparison reports losses and calibration-error
gains on the identical rows, including each test day. It does not treat many
correlated ETA revisions as independent experimental replications or turn
three historical dates into a reliable across-date significance claim.

Outputs are `evaluation_results.json`, `EVALUATION_REPORT.zh.md`,
`calibration.json`, version-bound raw forecasts, and ordered test forecasts.
`pipeline_status.json` records the current phase, current model/date, failure,
interruption or completion. The original V1 run and automation remain paused.

## Entry points

From `/Users/paris404/Desktop/REIT7820/agent/src`, use the existing virtual
environment. Prepare a new full V2 design with `aim2.event_data --source-run`
before invoking the runner. Never use the earlier smoke directory.

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m aim2.event_evaluation --run /absolute/path/to/full-v2-run --stage all
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m aim2.event_evaluation --run /absolute/path/to/full-v2-run --stage cal
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m aim2.event_evaluation --run /absolute/path/to/full-v2-run --stage test
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m unittest aim2.test_event_evaluation -v
```

The single-model inference entry is used by the driver, not to bypass phase
gates: `--infer lgbm|stgcn_flat|stgcn_event|lookup --split cal|test`.

## Verification and limits

Native regression tests train all three models in separate processes, then
replay the held-out pipeline with changed calibration and test labels:
calibration labels may change offsets, but neither selected models nor raw
predictions; test labels may change scores, but not offsets or predictions.
Tests also reject early held-out access and changed bindings, and check that
calibration leaves q50 unchanged and outputs ordered intervals.

This is operational separation of fitting/selection/calibration/scoring,
not a proof that bus observations are exchangeable. The historical test dates
were inspected in earlier experiments; a new untouched period is needed for
confirmatory claims. Original label reconstruction, full-training-pool
prior encoding, static-index and GPS/GTFS availability proxy limitations
persist. Outcome availability at split boundaries remains unaudited;
disjoint issue-date blocks alone are not an exact deployment simulation.

# V2 relation ablation: training and validation only

Entry point: `python -m aim2.event_ablation --source <complete-v2-directory> --output <new-sibling-directory> --seed 0 --rounds 1500`.

This is a separate exploratory feature-selection experiment. It does not read calibration/test datasets, estimate CQR shifts, change the live agent, resume V1, or overwrite V2 artifacts. Existing full-model validation forecasts are verified by native booster reload and reused to save compute.

## Comparisons

All models share the exact training/validation rows, training-derived priors and mechanical feature audit. LightGBM uses the existing three quantile objectives, seed 0, up to 1,500 rounds per quantile and 50-round validation early stopping. Feature subsampling remains 0.9: changing columns consequently also changes sampled subsets; the result measures the reduced fitted pipeline, not a causal effect of a single field.

1. Original 65 candidate columns, after the same training-only duplicate removal.
2. Baseline plus six V2 context/own-trend candidate columns; no other-vehicle events or event counts.
3. Full V2, using the verified existing model.
4. Full V2 without strict interval relations.
5. Full V2 without partial-overlap relations.
6. Full V2 without skip-stop relations.

A relation deletion removes its payload, edge quality, presence flag **and candidate count**. If more than one relation independently qualifies for removal, their joint deletion must also be refitted and checked before becoming a candidate. No feature set is automatically promoted to production or to a new final evaluation.

## Decision rule

The saved protocol declares an engineering screen before any new fit:

- Primary metric: mean pinball across .1/.5/.9, with the existing median-anchored ordering convention, **without CQR**.
- Positive paired gain means the candidate is better than its reference on the same validation rows.
- Removal candidate: overall gain at least 0.1 seconds, non-negative gain on both validation dates, and no marginal density/horizon group with at least 1,000 rows loses more than 0.1 seconds.
- Retention supported in validation: the reverse comparison passes the same checks.
- Otherwise: inconclusive; do not equate failure to pass a threshold with proof of irrelevance.

This is not a significance, equivalence or non-inferiority test. Two validation dates and one seed do not establish stable future performance. The same validation period controls early stopping and exploratory feature selection, so selected scores are not confirmatory. Existing historical test dates have already been inspected; a later confirmation requires newly held-out dates.

## Artifacts and checks

`protocol.json` freezes the source hashes, implementation, columns, dates, budgets and decision rule. Each variant saves three boosters (unless reusing full V2), row-ordered raw validation forecasts, checksums, feature names and overall/date/density/horizon/event-availability scores. `results.json` contains paired gains and validation-only candidate decisions. `ABLATION_REPORT.zh.md` is the numeric report. Completed variants resume only after checksum and schema checks; incomplete output directories are not overwritten.

Regression tests: `python -m unittest aim2.test_event_ablation -v`. Tests cover whole-relation removal, baseline schema, date partition rejection, gain signs, daily/subgroup guards, native LightGBM refits, immutable-source checks, replay/resume, prediction tampering, and invalid held-out artifact sentinels that must never be opened.

The original reconstruction, training priors, outcome availability at split boundaries and static-index limitations remain unchanged; this experiment answers the feature-increment question, not every deployment-readiness question.

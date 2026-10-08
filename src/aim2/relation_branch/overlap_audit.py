"""Label-free archive integration audit on rows from a frozen strict experiment.

This is a bounded feature/coverage smoke check, not a model evaluation. It
does not load y, calibrate intervals, or access test dates.
"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from aim2 import artifacts as A, data as D
from aim2.relation_branch import relation_features as R, relation_overlap as O


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--strict-run', type=Path, required=True)
    ap.add_argument('--day', required=True)
    ap.add_argument('--start-hour', type=int, default=7)
    ap.add_argument('--hours', type=int, default=1)
    ap.add_argument('--rows', type=int, default=1000)
    args = ap.parse_args()
    if not 4 <= args.start_hour < 28 or args.hours <= 0 or args.start_hour+args.hours > 28 or args.rows <= 0:
        ap.error('Need a positive sample within one 04:00-cutover service day')
    protocol = json.loads((args.strict_run/'protocol.json').read_text())
    days = protocol['days']['train'] + protocol['days']['val']
    if args.day not in days or protocol['test_used'] or protocol['calibration_used']:
        ap.error('Only frozen train/validation rows are allowed')
    if A.file_digest(args.strict_run/'design.npz') != protocol['design_sha256']:
        raise ValueError('Frozen strict design checksum mismatch')
    low = R._midnight_epoch(args.day) + args.start_hour*3600
    high = low + args.hours*3600
    with np.load(args.strict_run/'design.npz', allow_pickle=False) as z:
        times = z['obs_ts']
        index = np.flatnonzero((z['day'] == days.index(args.day)) & (times >= low) & (times < high))
        rng = np.random.default_rng(0)
        index = np.sort(rng.choice(index, min(args.rows, len(index)), replace=False))
        if not len(index):
            raise ValueError('No frozen rows in requested interval')
        data = {k: z[k][index] for k in ('obs_ts','node','route','seq','h','delay')}
        data['days'] = [args.day]
        source_rows, strata = z['source_row'][index], z['strata'][index]
        strict_x = z['X'][index][:, [protocol['feature_names'].index(k) for k in R.FIELDS]]
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    output = D.OUT_DIR/'diagnostics'/f'overlap_audit_{stamp}'
    output.mkdir(parents=True, exist_ok=False)
    print(f'output: {output}; rows={len(index)}', flush=True)
    nodes = json.loads((D.OUT_DIR/'nodes.json').read_text())
    routes = json.loads((D.OUT_DIR/'routes.json').read_text())
    fields, _, _, audit = R.build(args.day,data,source_rows,[n['stop_id'] for n in nodes],routes,expanded=True)
    replayed = np.column_stack([fields[k] for k in R.FIELDS])
    equal = (strict_x == replayed) | (np.isnan(strict_x) & np.isnan(replayed))
    if not equal.all():
        mismatch = {k: int((~equal[:,i]).sum()) for i,k in enumerate(R.FIELDS) if not equal[:,i].all()}
        raise AssertionError(f'Strict control changed: {mismatch}')
    strict, partial, skip = (fields[k] > 0 for k in ('rel_15m_n','overlap_15m_n','skip_15m_n'))
    gps = (fields['overlap_15m_gps_subsegment_n']>0) | (fields['skip_15m_gps_subsegment_n']>0)
    groups = {}
    for label, mask in [('all',np.ones(len(index),bool))] + [(name,strata==i) for i,name in enumerate(('sparse','medium','dense'))]:
        groups[label] = {'n':int(mask.sum()), **{
            name: int(np.sum(mask & values)) for name,values in
            (('strict_n',strict),('partial_n',partial),('skip_n',skip),('union_n',strict|partial|skip),
             ('newly_covered_n',~strict & (partial|skip)),('gps_subsegment_n',gps))}}
    result = dict(status='complete',kind='label-free bounded feature integration audit',
                  strict_run=str(args.strict_run),strict_design_sha256=protocol['design_sha256'],
                  day=args.day,start_hour=args.start_hour,hours=args.hours,rows=len(index),
                  strict_columns_identical=True,target_labels_loaded=False,training_run=False,
                  new_field_count=len(O.FIELDS),policy=O.POLICY,groups=groups,feature_audit=audit)
    np.savez_compressed(output/'sample_rows.npz',frozen_design_row=index,source_row=source_rows,strata=strata)
    (output/'audit.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print(json.dumps({k:result[k] for k in ('rows','strict_columns_identical','groups')},indent=2),flush=True)
    print(f'complete: {output / "audit.json"}',flush=True)


if __name__ == '__main__':
    main()

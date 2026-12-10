#!/usr/bin/env python3
"""TRAIN-only summary of immutable 50-chart atlas using its frozen router.

Aggregates existing per-chart TRAIN_METRICS.csv; does not run inference,
read TEST, train, select charts by performance, or modify checkpoints.
"""
from pathlib import Path
import csv, hashlib, json, math, statistics, sys

if len(sys.argv) != 2:
    raise SystemExit('Usage: python -B train720_routed_aggregate_v1.py BASELINE_RELEASE_DIR')
base = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(base / 'scripts'))
from common import geometry, sha, load, read_rows, verify_source_lock
from evaluation_core import route

campaign = 'C50_N720_SPECTRAL_MODAL_FULL_01'
root = base / 'runs' / campaign
atlas_path = root / 'atlas/ATLAS.json'
atlas = load(atlas_path)
assert atlas['campaign'] == campaign
assert atlas['package_lock_sha256'] == verify_source_lock(), 'Source package changed'
assert atlas['campaign_manifest_sha256'] == sha(root / 'CAMPAIGN.json'), 'Campaign changed'
models = atlas['models']
charts = [r['chart'] for r in read_rows(base / 'configs/INDEX.tsv')]
assert len(models) == len(charts) == len(set(charts)) == 50
assert {m['chart'] for m in models} == set(charts)
accepted_hash = '199c1115ce9ee036cb7bce894e13907ff4c7e603a41e63bc6cd8c555776f4c09'
accepted_path = base/'adapted_references/TRAIN/train720_full_01/ACCEPTED_LABELS.json'
assert sha(accepted_path) == accepted_hash, 'Approved TRAIN labels changed'

anchors, mapping, usage = geometry()
assert len(anchors) == 720 and len(usage) == 864
by_anchor = {a['anchor_id']: a for a in anchors}
assert len(by_anchor) == 720
all_local = {}
file_hashes = {}
for chart in charts:
    file = root / chart / 'diagnostics/TRAIN_METRICS.csv'
    assert file.is_file(), f'Missing TRAIN metrics: {chart}'
    rows = read_rows(file)
    ids = {a['anchor_id'] for a in mapping[chart]}
    assert len(rows) == len(ids), (chart, len(rows), len(ids))
    assert {r['anchor_id'] for r in rows} == ids, f'Wrong anchor IDs: {chart}'
    for r in rows:
        assert r['chart'] == chart
        key = (r['anchor_id'], chart)
        assert key not in all_local, f'Duplicate evaluation {key}'
        # Verify the six historical metrics independently of the stored flag.
        numeric = ['ci_pred', 'ci_ref', 'ci_abs_err', 'ci_rel_err_reg',
                   'omega_abs_err', 'p_rel', 'q_rel', 'p_overlap', 'q_overlap']
        for name in numeric:
            assert math.isfinite(float(r[name])), (key, name, r[name])
        ci_ref = float(r['ci_ref'])
        ci_pred = float(r['ci_pred'])
        alpha = float(by_anchor[r['anchor_id']]['alpha'])
        assert math.isclose(abs(ci_pred-ci_ref), float(r['ci_abs_err']), rel_tol=1e-8, abs_tol=1e-10), key
        assert math.isclose(alpha*abs(ci_pred-ci_ref), float(r['omega_abs_err']), rel_tol=1e-8, abs_tol=1e-10), key
        passed = (
            float(r['ci_abs_err']) <= .01 and
            float(r['ci_rel_err_reg']) <= .1 and
            float(r['omega_abs_err']) <= .002 and
            float(r['p_rel']) <= .35 and
            float(r['p_overlap']) >= .9 and
            float(r['q_overlap']) >= .8
        )
        assert r['historical_six_threshold_pass'].lower() == str(passed).lower(), (key, 'six-criteria inconsistency')
        r['historical_six_threshold_pass'] = passed
        all_local[key] = r
    file_hashes[chart] = sha(file)
assert len(all_local) == 864

routed = []
for anchor in anchors:
    aid = anchor['anchor_id']
    winner = route(models, float(anchor['Mach']), float(anchor['eta']))['chart']
    assert aid in {a['anchor_id'] for a in mapping[winner]}, f'Router disagrees with chart coverage: {aid}'
    item = dict(all_local[(aid,winner)])
    item.update(Mach=anchor['Mach'], eta=anchor['eta'], alpha=anchor['alpha'],
                eligible_charts=anchor['eligible_charts'])
    routed.append(item)
assert len(routed) == len({r['anchor_id'] for r in routed}) == 720

fields = ['ci_abs_err','ci_rel_err_reg','omega_abs_err','p_rel','q_rel',
          'p_overlap','q_overlap','rho_rel','u_rel','v_rel','gamma_rel']
def summaries(rows):
    out = {'n':len(rows),
           'pass_count':sum(x['historical_six_threshold_pass'] for x in rows),
           'pass_rate':sum(x['historical_six_threshold_pass'] for x in rows)/len(rows) if rows else None}
    for field in fields:
        values = sorted(float(x[field]) for x in rows if field in x and str(x[field]).lower() not in ['', 'none', 'null', 'nan'])
        if not values: continue
        out[field] = {'mean':statistics.fmean(values),
                      'median':statistics.median(values),
                      'p95':values[math.ceil(.95*len(values))-1],
                      'max':max(values)}
    return out

by_chart = []
for chart in charts:
    entries = [r for r in routed if r['chart'] == chart]
    by_chart.append({'chart':chart, 'n_routed':len(entries),
                     'pass_count':sum(x['historical_six_threshold_pass'] for x in entries),
                     'pass_rate':sum(x['historical_six_threshold_pass'] for x in entries)/len(entries) if entries else ''})

out = root/'analysis_jobs/TRAIN_720_ROUTED_AUDIT_v1'
if out.exists():
    raise SystemExit(f'[STOP] Existing report: {out}')
out.mkdir(parents=True, exist_ok=False)
try:
    names = list(dict.fromkeys(k for r in routed for k in r))
    with (out/'ROUTED_720.csv').open('x',newline='') as f:
        writer = csv.DictWriter(f,names);writer.writeheader();writer.writerows(routed)
    with (out/'ROUTED_BY_CHART_50.csv').open('x',newline='') as f:
        writer = csv.DictWriter(f, list(by_chart[0]));writer.writeheader();writer.writerows(by_chart)
    summary = {'status':'COMPLETE', 'scope':'TRAIN only; no TEST read; no model selection',
               'campaign':campaign, 'unique_train_points':len(routed),
               'local_expert_predictions':len(all_local),
               'routing':atlas['routing'],
               'atlas_sha256':sha(atlas_path),
               'package_lock_sha256':atlas['package_lock_sha256'],
               'accepted_train_manifest_sha256':accepted_hash,
               'metric_protocol':'evaluation_core.metrics: historical six thresholds; modal_mask ymax=12, amplitude_floor=.02',
               'routed_metrics':summaries(routed),
               'all_local_metrics_for_diagnostic_only':summaries(list(all_local.values())),
               'train_metric_csv_sha256':file_hashes}
    (out/'SUMMARY.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
except Exception:
    print('[STOP] Partial output at',out)
    raise
print('[PASS] 50 local CSV, 864 local predictions, 720 unique routed TRAIN points')
print('Report:',out)
print('Historical six criteria: {}/720 ({:.2%})'.format(summary['routed_metrics']['pass_count'],summary['routed_metrics']['pass_rate']))
for name in ['ci_abs_err','p_rel','q_rel','p_overlap','q_overlap']:
    x = summary['routed_metrics'][name]
    print(f'{name:14s} mean={x["mean"]:.6g} median={x["median"]:.6g} p95={x["p95"]:.6g} max={x["max"]:.6g}')
print('Worst charts by routed success (excluding charts with 0 routed points):')
for x in sorted((x for x in by_chart if x['n_routed']>0), key=lambda x:(x['pass_rate'], x['chart']))[:10]:
    print(' ',x['chart'],x['pass_count'],'/',x['n_routed'])

#!/usr/bin/env python3
"""READ ONLY against frozen P1, targeted numerical repair experiment of failed spectral reruns.

Writes solely to --output-dir. Does not change original audit, code, or acceptance thresholds.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--p1', type=Path, required=True)
    ap.add_argument('--output-dir', type=Path, required=True)
    ap.add_argument('--task-index', type=int)
    ap.add_argument('--preflight', action='store_true')
    args = ap.parse_args()
    p1 = args.p1.resolve()
    code = p1 / 'code'
    sys.path.insert(0, str(code))
    import pandas as pd
    import numpy as np
    import scripts
    from scripts.evaluation import run_dense_supersonic_campaign as campaign
    for mod in (scripts, campaign):
        source = Path(mod.__file__).resolve()
        if not source.is_relative_to(code):
            raise RuntimeError(f'Unexpected module source: {source}')

    manifest = json.loads((p1/'SOURCE_SHA256.json').read_text())
    for item in manifest:
        path = p1/item['frozen']
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != item['sha256']:
            raise RuntimeError(f'Frozen source SHA mismatch: {path}')
    config = json.loads((p1/'audit/audit_config.json').read_text())
    candidates = pd.read_csv(p1/'audit/audit_points.csv')
    failure_points = [0, 1, 2]
    if args.preflight:
        print('[OK] Imports from frozen P1 snapshot')
        print('[OK] Source SHA256')
        print('[OK] Target points:', failure_points)
        for index in failure_points:
            path = p1 / 'audit/tasks' / f'task_{index:03d}' / 'spectral_runs.csv'
            if not path.is_file():
                raise FileNotFoundError(path)
            frame = pd.read_csv(path)
            failing = frame.loc[frame['accepted'].astype(str).str.lower()!='true','audit_setting'].tolist()
            strict = frame.loc[frame['audit_setting']=='box_L50']
            if len(strict)!=1 or not bool(strict.iloc[0]['accepted']):
                raise RuntimeError(f'{index}: missing accepted strict root')
            print('  task',index,'failed historical settings',failing)
        print('[OK] PREFLIGHT V2 PASSED (NO SOLVE)')
        return 0
    if args.task_index not in failure_points:
        raise ValueError(f'Task index must be in {failure_points}')
    index = args.task_index
    outdir = args.output_dir.resolve()/f'task_{index:03d}'
    outfile = outdir/'DIAGNOSTIC_V2.json'
    if outfile.exists():
        print('[SKIP] Versioned result exists:',outfile)
        return 0
    point = candidates.iloc[index]
    M,a = float(point['Mach']),float(point['alpha'])
    prev = pd.read_csv(p1/'audit/tasks'/f'task_{index:03d}'/'spectral_runs.csv')
    strict = prev.loc[prev['audit_setting']=='box_L50'].iloc[0]
    if str(strict['accepted']).lower()!='true':
        raise RuntimeError('No accepted strict L50 reference')
    strict_cr,strict_ci=float(strict['cr']),float(strict['ci'])
    production_cfg=json.loads((code/'configs/production/classical/dense_supersonic_campaign_config.json').read_text())
    failed = prev[prev['accepted'].astype(str).str.lower()!='true'].copy()
    outputs=[]
    for _,bad in failed.iterrows():
        label=str(bad['audit_setting'])
        setting_raw=[x for x in config['spectral_settings'] if x['id']==label]
        if len(setting_raw)!=1:raise RuntimeError(f'Unknown setting: {label}')
        item=setting_raw[0]
        setting=campaign.SolverSettings(label,float(item['extent']),float(item['matching_y']),
                                       float(item['max_step']),float(item['rtol']),float(item['atol']))
        objective=campaign.RootObjective(Mach=M,alpha=a,settings=setting,
                                        method=str(production_cfg.get('method','DOP853')),
                                        parameterization='linear_ci',direct_ci_scale=max(strict_ci,1e-4))
        at_strict=objective(np.array([strict_cr,strict_ci/objective.direct_ci_scale],dtype=float))
        direct_norm=float(np.linalg.norm(at_strict))
        attempt={'setting':label,'old_residual':float(bad['residual_norm']),
                 'old_cr':float(bad['cr']),'old_ci':float(bad['ci']),
                 'strict_cr':strict_cr,'strict_ci':strict_ci,
                 'direct_residual_at_strict_L50':direct_norm,
                 'direct_residual_components':[float(at_strict[0]),float(at_strict[1])],
                 'direct_integration_failures':int(objective.integration_failures),'restarts':[]}
        for step in [float(production_cfg.get('linear_ci_diff_step',.001)), .02]:
            cfg=dict(production_cfg,linear_ci_diff_step=step)
            try:
                res=campaign.solve_once(Mach=M,alpha=a,seed_cr=strict_cr,seed_ci=strict_ci,
                                         settings=setting,config=cfg,parameterization='linear_ci')
                delta=complex(float(res['cr'])-strict_cr,float(res['ci'])-strict_ci)
                attempt['restarts'].append({
                  'seed_source':'accepted_box_L50','linear_ci_diff_step':step,
                  'accepted':bool(res['accepted']),'residual_norm':float(res['residual_norm']),
                  'cr':float(res['cr']),'ci':float(res['ci']),
                  'delta_c_vs_strict':abs(delta),
                  'relative_ci_difference_vs_strict':abs(float(res['ci'])-strict_ci)/strict_ci,
                  'optimizer_success':bool(res['optimizer_success']),
                  'optimizer_nfev':int(res['optimizer_nfev']),
                  'optimizer_message':str(res['optimizer_message']),
                  'integration_failures':int(res['integration_failures']),
                  'active_lower_ci':bool(res['active_lower_ci']),
                  'active_upper_ci':bool(res['active_upper_ci']),
                })
            except Exception as exc:
                attempt['restarts'].append({'linear_ci_diff_step':step,
                    'error':f'{type(exc).__name__}: {exc}'})
        outputs.append(attempt)
        print(f'[TASK {index}] {label}: strict direct={direct_norm:.3e} ' +
              ' '.join(f"step={r.get('linear_ci_diff_step')} ok={r.get('accepted')} residual={r.get('residual_norm')}" for r in attempt['restarts']), flush=True)

    # This is only a targeted diagnosis, never a certificate.
    result={'version':'P1_TARGETED_REPAIR_V2','status':'DIAGNOSTIC_ONLY_NOT_CERTIFIED',
            'timestamp_utc':datetime.now(timezone.utc).isoformat(),
            'task_index':index,'Mach':M,'alpha':a,'original_audit_path':str(p1/'audit/tasks'/f'task_{index:03d}'),
            'frozen_code_dir':str(code),'failed_settings':outputs,
            'all_old_failed_settings_recovered':bool(outputs) and all(
                any(r.get('accepted') and r.get('delta_c_vs_strict',float('inf'))<=1e-5
                    for r in item['restarts']) for item in outputs),
            'conditions':'Unmodified classical equation/integration settings and 1e-8 residual threshold. Restarted from accepted L50, with diagnostic finite-difference variations; initial failures preserved.'}
    outdir.mkdir(parents=True,exist_ok=True)
    # exclusive create avoids clobbering an existing result in a race.
    with outfile.open('x',encoding='utf-8') as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write('\n')
    print('[WROTE]',outfile)
    return 0

if __name__=='__main__':
    try:
        sys.exit(main())
    except Exception as exc:
        print('[ERROR]',type(exc).__name__,str(exc),file=sys.stderr)
        sys.exit(1)

#!/usr/bin/env python3
"""Read-only, independent two-component diagnostic of KH_SUP_REF2000 P1 V5.

This does not certify any eigenpair, eigenbranch, or training/test split.
It compares reported solutions, not independent ODE re-integrations.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

SPEC_IDS = [
    'box_L20', 'box_L30', 'strict_L40_y1', 'box_L50',
    'accuracy_coarse', 'accuracy_nominal', 'matching_y0p5', 'matching_y1p5',
    'strict_L50_refined', 'box_L60',
]
MODAL_IDS = {'modal_coarse', 'modal_nominal', 'modal_strict'}

def read_csv(path):
    with path.open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))

def num(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else float('nan')
    except (ValueError, TypeError):
        return float('nan')

def flag(x):
    return str(x).lower() in ('true', '1', 'yes')

def fmt(x):
    return f'{x:.3e}' if math.isfinite(x) else 'NaN'

def write_csv(path, rows):
    if not rows:
        return
    with path.open('w', encoding='utf-8', newline='') as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader();w.writerows(rows)

def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def analyze(v5, out):
    if not v5.is_dir():
        raise RuntimeError(f'V5 not found: {v5}')
    if out == v5 or v5 in out.parents:
        raise RuntimeError('Write outside the V5 source directory, preserving V5 as immutable.')
    component_rows=[]; pair_rows=[]; modal_rows=[]; issues=[]; inputs={}
    for i in range(4):
        task=v5/'results'/f'task_{i:03d}'
        required=[task/'DONE.json',task/'spectral_runs.csv',task/'all_optimizer_attempts.json',task/'modal_runs.csv',task/'modal_errors.csv']
        absent=[str(x) for x in required if not x.is_file()]
        if absent:
            issues.append({'task':i,'error':'Missing inputs','details':absent})
            continue
        for file in required:
            inputs[str(file.relative_to(v5))]=fingerprint(file)
        meta=json.loads((task/'DONE.json').read_text(encoding='utf-8'))
        M=num(meta.get('Mach')); a=num(meta.get('alpha'))
        rows=read_csv(task/'spectral_runs.csv')
        by={x['audit_setting']:x for x in rows}
        if len(rows)!=10 or set(by)!=set(SPEC_IDS):
            issues.append({'task':i,'error':'Unexpected spectral settings','details':list(by)})
            continue
        ref=by['box_L50']; rref=num(ref['cr']); iref=num(ref['ci'])
        if not (math.isfinite(rref) and math.isfinite(iref) and iref>0):
            issues.append({'task':i,'error':'Invalid L50 reference root'})
            continue
        trials=json.loads((task/'all_optimizer_attempts.json').read_text(encoding='utf-8'))
        attempts_by={x.get('audit_setting'):x for x in trials}
        if len(trials)!=10 or set(attempts_by)!=set(SPEC_IDS):
            issues.append({'task':i,'error':'Incomplete optimizer diagnostics'})
        for setting in SPEC_IDS:
            x=by[setting]
            rr=num(x.get('cr')); ii=num(x.get('ci'))
            dr=abs(rr-rref);di=abs(ii-iref);dc=math.hypot(dr,di)
            residue=num(x.get('residual_norm'))
            component_rows.append({
                'task':i,'Mach':M,'alpha':a,'setting':setting,
                'cr':rr,'ci':ii,'residual':residue,
                'accepted':flag(x.get('accepted')),'optimizer_success':flag(x.get('optimizer_success')),
                'robust_agreement':flag(x.get('robust_agreement_confirmed')),
                'delta_cr_vs_L50':dr,'delta_ci_vs_L50':di,'delta_c_vs_L50':dc,
                'relative_cr_vs_L50_regularized':dr/max(abs(rref),0.01),
                'relative_ci_vs_L50_regularized':di/max(abs(iref),1e-8),
                'rel_ci_reference_floor_active':iref<1e-8,
            })
            diagnostic=attempts_by.get(setting,{})
            attemptlist=diagnostic.get('attempts',[])
            selected=str(x.get('confirming_attempts',''))
            labels=selected.split('|')
            attempt_index={z.get('attempt_id'):z for z in attemptlist}
            left,right=(attempt_index.get(labels[0]),attempt_index.get(labels[1])) if len(labels)==2 else (None,None)
            if left is None or right is None:
                issues.append({'task':i,'setting':setting,'error':'Cannot recover confirming pair', 'details':selected})
                continue
            lcr=num(left.get('cr'));rcr=num(right.get('cr'))
            lci=num(left.get('ci'));rci=num(right.get('ci'))
            pdr=abs(lcr-rcr);pdi=abs(lci-rci)
            # A 'distinct ci seed' is not an independent cr perturbation.
            pair_rows.append({
                'task':i,'Mach':M,'alpha':a,'setting':setting,
                'confirming_attempts':selected,
                'pair_delta_cr':pdr,'pair_delta_ci':pdi,'pair_delta_c':math.hypot(pdr,pdi),
                'pair_relative_ci':pdi/max(min(abs(lci),abs(rci)),1e-12),
                'seed_delta_cr':abs(num(left.get('seed_cr'))-num(right.get('seed_cr'))),
                'seed_delta_ci':abs(num(left.get('seed_ci'))-num(right.get('seed_ci'))),
                'all_attempts_count':len(attemptlist),
                'accepted_attempts_count':sum(bool(z.get('numeric_pass')) for z in attemptlist),
            })
        modes=read_csv(task/'modal_runs.csv')
        errs=read_csv(task/'modal_errors.csv')
        if {r.get('modal_setting') for r in modes}!=MODAL_IDS:
            issues.append({'task':i,'error':'Unexpected modal settings'})
        for x in errs:
            modal_rows.append({
                'task':i,'Mach':M,'alpha':a,
                'setting':x.get('modal_setting'),
                'p_rel_l2_core':num(x.get('p_rel_l2_core')),
                'other_columns':json.dumps({k:v for k,v in x.items() if k not in ('modal_setting','p_rel_l2_core')},ensure_ascii=False),
            })
    if not component_rows:
        raise RuntimeError(f'No usable V5 results at {v5}')
    out.mkdir(parents=True,exist_ok=True)
    write_csv(out/'01_COMPONENT_STABILITY.csv',component_rows)
    write_csv(out/'02_CONFIRMED_PAIRS.csv',pair_rows)
    write_csv(out/'03_MODAL_COMPARISONS.csv',modal_rows)
    def max_in(rs,field):
        values=[r[field] for r in rs if math.isfinite(r[field])]
        return max(values) if values else None
    summary={
        'purpose':'P1 V5 forensic diagnostics only - NOT production certification',
        'v5_source':str(v5),
        'task_count':len({r['task'] for r in component_rows}),
        'settings_per_point':len(SPEC_IDS),
        'all_selected_residuals_pass_1e-8':all(r['accepted'] and r['optimizer_success'] and r['robust_agreement'] and r['residual']<=1e-8 for r in component_rows),
        'strict_refinement_checks':{},
        'maximum_pair_delta_cr':max_in(pair_rows,'pair_delta_cr'),
        'maximum_pair_delta_ci':max_in(pair_rows,'pair_delta_ci'),
        'maximum_pair_delta_c':max_in(pair_rows,'pair_delta_c'),
        'cr_initialization_diversity_confirmed':any(r['seed_delta_cr']>0 for r in pair_rows),
        'input_sha256':inputs,
        'issues':issues,
        'limitations':[
            'V5 roots use historical L50 warm starts and a distance-to-seed filter.',
            'Confirmed pairs vary the ci seed, not independently cr.',
            'This read-only report does not reintegrate the Riccati equations.',
            'The modal metric is a nominal-vs-strict self-consistency check, not full eigenmode accuracy.',
            'No independent branch or neutral-boundary validation is performed.',
            'Relative errors use diagnostic regularization floors; NO new acceptance thresholds are imposed.',
        ],
    }
    for s in ('accuracy_coarse','accuracy_nominal','strict_L50_refined','box_L60'):
        subset=[r for r in component_rows if r['setting']==s]
        summary['strict_refinement_checks'][s]={
            'max_delta_cr':max_in(subset,'delta_cr_vs_L50'),
            'max_delta_ci':max_in(subset,'delta_ci_vs_L50'),
            'max_delta_c':max_in(subset,'delta_c_vs_L50'),
            'max_relative_ci':max_in(subset,'relative_ci_vs_L50_regularized'),
        }
    (out/'00_SUMMARY.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    print('P1 V5 TWO-COMPONENT DIAGNOSTIC (READ ONLY)')
    print('Points:',summary['task_count'],'settings:',len(component_rows),'pairs:',len(pair_rows))
    print('All selected residuals <=1e-8:',summary['all_selected_residuals_pass_1e-8'])
    print('Independent initial cr variation in confirmed pairs:',summary['cr_initialization_diversity_confirmed'])
    for s in ('accuracy_coarse','accuracy_nominal','strict_L50_refined','box_L60'):
        x=summary['strict_refinement_checks'][s]
        print(f"{s:22s} max Δcr={fmt(x['max_delta_cr'])}  max Δci={fmt(x['max_delta_ci'])}  max |Δc|={fmt(x['max_delta_c'])}  max rel ci={x['max_relative_ci']:.3%}")
    for i in sorted({r['task'] for r in component_rows}):
        print(f'\nCASE {i}')
        for s in ('accuracy_coarse','accuracy_nominal','strict_L50_refined','box_L60'):
            r=next(r for r in component_rows if r['task']==i and r['setting']==s)
            print(f"  {s:22s} Δcr={fmt(r['delta_cr_vs_L50'])} Δci={fmt(r['delta_ci_vs_L50'])}  ci rel={r['relative_ci_vs_L50_regularized']:.3%}")
    print('\nOUTPUT:',out)
    return 0 if not issues else 2

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--v5',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    return analyze(args.v5.resolve(),args.out.resolve())

if __name__=='__main__':
    try:sys.exit(main())
    except Exception as exc:
        print(f'[ERROR] {type(exc).__name__}: {exc}',file=sys.stderr)
        sys.exit(1)

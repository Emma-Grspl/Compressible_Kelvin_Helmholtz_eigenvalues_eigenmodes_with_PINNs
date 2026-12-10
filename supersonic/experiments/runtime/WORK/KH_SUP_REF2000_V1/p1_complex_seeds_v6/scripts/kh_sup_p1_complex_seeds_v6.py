#!/usr/bin/env python3
"""P1-V6: 2D complex-seed sensitivity for supersonic Riccati shooting.

Diagnostic ONLY. Reuses verified frozen P1 solver via V5 helper. Strict L50,
refined L50 and L60 are rerun from independently varied cr and ci seeds.
Does not claim independent branch identification or production certification.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import importlib.util
import io
import json
import math
import sys
from pathlib import Path

sys.dont_write_bytecode = True  # preserve frozen helper/package directories

SETTINGS = ('box_L50','strict_L50_refined','box_L60')
TOL_RES = 1e-8
NEAR_RADIUS = 5e-5  # diagnostic clustering radius, NOT a certificate criterion


def load_v5(v5):
    f = v5 / 'scripts' / 'kh_sup_p1_robust_reaudit_v5.py'
    if not f.is_file(): raise RuntimeError(f'Missing verified V5 helper: {f}')
    spec=importlib.util.spec_from_file_location('kh_frozen_p1_v5_helper',f)
    if spec is None or spec.loader is None: raise RuntimeError('V5 helper import spec failed')
    m=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=m
    spec.loader.exec_module(m)
    return m


def rows(path):
    with path.open(newline='',encoding='utf-8') as f: return list(csv.DictReader(f))


def jsonstr(data):
    return json.dumps(data,indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False,default=str)+'\n'


def csvstr(data):
    f=io.StringIO()
    w=csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in data for k in r)), lineterminator='\n')
    w.writeheader();w.writerows(data)
    return f.getvalue()


def seed_grid(cr,ci):
    # Pure-cr starts, pure-ci starts, and four 2D corners.
    variants=[('baseline',0.0,0.0)]
    for d in (5e-4,2e-3,1e-2):
        variants.extend([(f'cr_plus_{d:g}', d,0.0), (f'cr_minus_{d:g}',-d,0.0)])
    for r in (0.002,0.02):
        variants.extend([(f'ci_plus_{r:g}',0.0,ci*r),(f'ci_minus_{r:g}',0.0,-ci*r)])
    for sc in (-1,1):
        for si in (-1,1):
            variants.append((f'corner_cr{sc:+d}_ci{si:+d}',sc*2e-3,si*ci*.02))
    return [(name,cr+dr,ci+di) for name,dr,di in variants]


def resolve(p1,v5,scientific=True):
    helper=load_v5(v5)
    cfg,pts,campaign,audit,modal=helper.validate_and_load(p1,import_science=scientific)
    if len(pts)!=4: raise RuntimeError('P1 pilot coordinate count changed')
    for i in range(4):
        task=v5/'results'/f'task_{i:03d}'
        if not (task/'DONE.json').is_file(): raise RuntimeError(f'V5 task missing: {task}')
        rr=[r for r in rows(task/'spectral_runs.csv') if r.get('audit_setting')=='box_L50']
        if len(rr)!=1 or rr[0].get('accepted','').lower()!='true':
            raise RuntimeError(f'V5 strict seed unavailable for task {i}')
    return helper,cfg,pts,campaign


def get_settings(helper,cfg,campaign):
    settings={r['id']:r for r in (list(cfg['spectral_settings'])+helper.extra_settings())}
    return {name:campaign.SolverSettings(name,float(settings[name]['extent']),
        float(settings[name]['matching_y']),float(settings[name]['max_step']),
        float(settings[name]['rtol']),float(settings[name]['atol'])) for name in SETTINGS}


def task_run(p1,v5,out,i):
    helper,cfg,pts,campaign=resolve(p1,v5,True)
    if i<0 or i>=4: raise ValueError('Task index must be 0..3')
    task=out/'results'/f'task_{i:03d}'
    if task.exists(): raise RuntimeError(f'V6 output exists; no overwrite: {task}')
    point=pts[i]; M=float(point['Mach']);a=float(point['alpha'])
    baseline=next(r for r in rows(v5/'results'/f'task_{i:03d}'/'spectral_runs.csv') if r['audit_setting']=='box_L50')
    cr0=float(baseline['cr']);ci0=float(baseline['ci'])
    prod=json.loads((p1/'code/configs/production/classical/dense_supersonic_campaign_config.json').read_text())
    data=[]; setdict=get_settings(helper,cfg,campaign)
    for sname,settings in setdict.items():
        for seed_label,scr,sci in seed_grid(cr0,ci0):
            rec={'task':i,'Mach':M,'alpha':a,'setting':sname,'seed_id':seed_label,
                 'seed_cr':scr,'seed_ci':sci,'baseline_cr':cr0,'baseline_ci':ci0,
                 'fd_step':.02,'rtol':settings.rtol,'atol':settings.atol,
                 'max_step':settings.max_step,'extent':settings.extent}
            try:
                solver_cfg=dict(prod,linear_ci_diff_step=.02,log_ci_diff_step=.02,
                                max_nfev=max(200,int(prod.get('max_nfev',100))))
                result=campaign.solve_once(Mach=M,alpha=a,seed_cr=scr,seed_ci=sci,
                    settings=settings,config=solver_cfg,
                    parameterization=campaign.solver_parameterization(sci,prod))
                cr=float(result['cr']);ci=float(result['ci']);res=float(result['residual_norm'])
                dcr=cr-cr0;dci=ci-ci0;dc=math.hypot(dcr,dci)
                good=bool(result['accepted'] and result['optimizer_success'] and math.isfinite(res) and res<=TOL_RES and math.isfinite(cr) and math.isfinite(ci) and ci>0)
                rec.update(cr=cr,ci=ci,residual_norm=res,accepted=bool(result['accepted']),
                    optimizer_success=bool(result['optimizer_success']),
                    numeric_pass=good,near_L50=(good and dc<=NEAR_RADIUS),
                    delta_cr=dcr,delta_ci=dci,delta_c=dc,
                    nfev=result.get('nfev'),error='')
            except Exception as exc:
                rec.update(numeric_pass=False,near_L50=False,accepted=False,
                           optimizer_success=False,error=f'{type(exc).__name__}: {exc}')
            data.append(rec)
            print(f'[task {i}] {sname:19s} {seed_label:24s} pass={rec["numeric_pass"]} '
                  f'near={rec["near_L50"]} residual={rec.get("residual_norm")}',flush=True)
    task.mkdir(parents=True,exist_ok=False)
    (task/'all_complex_seed_attempts.csv').write_text(csvstr(data),encoding='utf-8')
    (task/'DONE.json').write_text(jsonstr({'version':'P1_COMPLEX_SEEDS_V6','task':i,'Mach':M,'alpha':a,
        'n_attempts':len(data),'settings':list(SETTINGS),
        'reference':'V5 box_L50 warm start; diagnostic neighborhood only',
        'status':'DIAGNOSTIC_NOT_A_CERTIFICATE'}),encoding='utf-8')
    print('[DONE]',task,flush=True)


def summarize(out):
    per=[]; problems=[]
    for i in range(4):
        task=out/'results'/f'task_{i:03d}'
        if not (task/'DONE.json').is_file():
            problems.append(f'task_{i:03d}: missing');continue
        data=rows(task/'all_complex_seed_attempts.csv')
        for s in SETTINGS:
            rs=[r for r in data if r['setting']==s]
            if len(rs)!=15:
                problems.append(f'task_{i:03d}: {s} unexpected attempts {len(rs)}')
            near=[r for r in rs if r['near_L50']=='True']
            success=[r for r in rs if r['numeric_pass']=='True']
            crperturbed=[r for r in near if abs(float(r['seed_cr'])-float(r['baseline_cr']))>1e-12]
            coords=[complex(float(r['cr']),float(r['ci'])) for r in near]
            spread=max((abs(x-y) for x in coords for y in coords),default=None)
            per.append({'task':i,'Mach':float(rs[0]['Mach']),'alpha':float(rs[0]['alpha']),
                'setting':s,'attempts':len(rs),'numeric_pass':len(success),
                'near_V5_L50':len(near),'near_with_cr_seed_shift':len(crperturbed),
                'other_valid_roots':len(success)-len(near),
                'near_solution_pairwise_max_delta_c':spread,
                'note':'Diagnostic local only; seed proximity does NOT establish branch identity'})
    summary={'version':'P1_COMPLEX_SEEDS_V6','status':'DIAGNOSTIC_ONLY_NOT_REF2000_CERTIFICATE',
             'n_tasks_done':4-len({s.split(':')[0] for s in problems}),
             'n_settings':len(per),'problems':problems,'results':per,
             'limitations':['All seeds centered on V5 strict L50; not independent branch discovery',
                            'No modal reconstruction or far-field assessment in V6',
                            '5e-5 radius is diagnostic, not a certified branch discriminator',
                            'No frozen absolute or relative cr/ci convergence thresholds are imposed']}
    out.mkdir(parents=True,exist_ok=True)
    (out/'V6_SUMMARY.json').write_text(jsonstr(summary),encoding='utf-8')
    for r in per:
        print(f"task {r['task']} M={r['Mach']:.3f} {r['setting']:19s}: "
              f"{r['numeric_pass']}/{r['attempts']} numeric; "
              f"{r['near_with_cr_seed_shift']} near from cr-varied seeds; "
              f"{r['other_valid_roots']} other roots; max spread {r['near_solution_pairwise_max_delta_c']}")
    if problems: print('[PENDING]',problems)
    print('[SUMMARY]',out/'V6_SUMMARY.json')
    return 0 if not problems else 2


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--p1',type=Path,required=True)
    p.add_argument('--v5',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--preflight',action='store_true')
    g.add_argument('--task-index',type=int)
    g.add_argument('--summarize',action='store_true')
    args=p.parse_args()
    p1,v5,out=(getattr(args,k).resolve() for k in ('p1','v5','out'))
    if out==p1 or out==v5 or p1 in out.parents or v5 in out.parents:
        raise RuntimeError('Output MUST be outside immutable P1 and V5 roots')
    if args.preflight:
        helper,cfg,pts,campaign=resolve(p1,v5,True)
        print('[OK] frozen P1 source SHA256 checks')
        print('[OK] imports limited to frozen P1 science snapshot')
        print('[OK] four V5 strict spectral seeds available')
        print('[OK] selected settings',list(get_settings(helper,cfg,campaign)))
        print('[OK] independent cr and ci seed perturbations defined')
        print('[OK] PREFLIGHT V6 PASSED (NO SOLVES)')
        return 0
    if args.task_index is not None: return task_run(p1,v5,out,args.task_index) or 0
    return summarize(out)


if __name__=='__main__':
    try:sys.exit(main())
    except Exception as exc:
        print(f'[ERROR] {type(exc).__name__}: {exc}',file=sys.stderr)
        sys.exit(1)

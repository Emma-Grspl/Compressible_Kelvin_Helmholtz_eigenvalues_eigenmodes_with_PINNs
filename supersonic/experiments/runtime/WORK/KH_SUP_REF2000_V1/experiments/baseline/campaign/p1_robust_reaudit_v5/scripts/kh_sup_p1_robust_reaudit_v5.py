#!/usr/bin/env python3
"""KH supersonic P1 V5: deterministic multi-start FULL numerical re-audit on four pilot cases.

Frozen P1 inputs are read-only; all new outputs live under a new V5 directory.
NOT a production REF2000 certificate or an independent branch-identity proof.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, math, os, sys
from datetime import datetime, timezone
from pathlib import Path

HIST_TOL=1e-8
SPECTRAL_IDS=("box_L20","box_L30","strict_L40_y1","box_L50", "accuracy_coarse", "accuracy_nominal", "matching_y0p5","matching_y1p5")
EXTRA_IDS=("strict_L50_refined","box_L60")
MODAL_IDS=("modal_coarse","modal_nominal","modal_strict")


def now():
    return datetime.now(timezone.utc).isoformat()


def read_rows(path):
    with path.open(newline='',encoding='utf-8') as f:
        return list(csv.DictReader(f))


def write_once(path, data):
    path.parent.mkdir(parents=True,exist_ok=True)
    encoded=data.encode('utf-8') if isinstance(data,str) else data
    try:
        with path.open('xb') as f: f.write(encoded)
    except FileExistsError:
        if path.read_bytes()!=encoded:
            raise RuntimeError(f'Existing immutable V5 output differs: {path}')


def json_text(payload):
    return json.dumps(payload,indent=2,ensure_ascii=False,sort_keys=True,allow_nan=False,default=str)+'\n'


def csv_text(rows):
    import io
    buff=io.StringIO()
    keys=list(dict.fromkeys(k for row in rows for k in row))
    if not keys:return ''
    writer=csv.DictWriter(buff,fieldnames=keys,lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return buff.getvalue()


def validate_and_load(p1, import_science=True):
    code=p1/'code'
    assert code.is_dir(),f'Missing P1 snapshot: {code}'
    manifest=json.loads((p1/'SOURCE_SHA256.json').read_text())
    for item in manifest:
        p=(p1/item['frozen']).resolve()
        if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=item['sha256']:
            raise RuntimeError(f'FROZEN SOURCE CHECK FAILED: {p}')
    config=json.loads((p1/'audit/audit_config.json').read_text())
    assert tuple(x['id'] for x in config['spectral_settings'])==SPECTRAL_IDS
    assert tuple(x['id'] for x in config['modal_settings'])==MODAL_IDS
    points=read_rows(p1/'audit/audit_points.csv')
    assert len(points)==4
    if not import_science:return config,points,None,None,None
    # Avoid implicit import of an unrelated scripts package from the current repo.
    sys.dont_write_bytecode = True
    sys.path.insert(0,str(code))
    # Imports already loaded by this process are allowed only when sourced from P1/code.
    from scripts.evaluation import run_dense_supersonic_campaign as campaign
    from scripts.evaluation import run_dense_supersonic_convergence_audit as audit
    from scripts.shooting import solve_reconstruct_dense_supersonic_modes as modal
    for mod in (campaign,audit,modal):
        if not Path(mod.__file__).resolve().is_relative_to(code.resolve()):
            raise RuntimeError(f'Import escaped P1 snapshot: {mod.__file__}')
    return config,points,campaign,audit,modal


def get_seed(p1,i):
    prev=read_rows(p1/'audit/tasks'/f'task_{i:03d}'/'spectral_runs.csv')
    entries=[r for r in prev if r['audit_setting']=='box_L50']
    if len(entries)!=1 or entries[0].get('accepted','').lower()!='true':
        raise RuntimeError(f'task {i}: accepted strict seed unavailable')
    return float(entries[0]['cr']),float(entries[0]['ci'])


def extra_settings():
    return [
        dict(id='strict_L50_refined',extent=50.0,matching_y=1.0,max_step=.0625,rtol=5e-12,atol=5e-14,sweep='extra',level=50),
        dict(id='box_L60',extent=60.0,matching_y=1.0,max_step=.125,rtol=1e-11,atol=1e-13,sweep='extra',level=60),
    ]




def robust_solve(campaign, M, a, settings, prod, seed_cr, seed_ci):
    """All attempted roots retained. Two agreeing valid solutions with distinct ci seeds required.

    The numerical settings for the ODE (rtol, atol, max_step, extent, match)
    stay EXACTLY the requested audit settings. Optimizer settings / initial
    points alone are varied; positive ci is maintained.
    """
    variants = [
        ('seed_default', seed_cr, seed_ci, .001),
        ('seed_fd005', seed_cr, seed_ci, .005),
        ('seed_fd020', seed_cr, seed_ci, .02),
        ('ci_plus_0p2pct', seed_cr, seed_ci * 1.002, .02),
        ('ci_minus_0p2pct', seed_cr, seed_ci * .998, .02),
        ('ci_plus_0p5pct', seed_cr, seed_ci * 1.005, .005),
        ('ci_minus_0p5pct', seed_cr, seed_ci * .995, .005),
    ]
    attempts=[]
    for label,cr,ci,fd in variants:
        cfg=dict(prod,linear_ci_diff_step=fd,log_ci_diff_step=fd,max_nfev=max(200,int(prod.get('max_nfev',100))))
        rec={'attempt_id':label,'seed_cr':cr,'seed_ci':ci,'linear_ci_diff_step':fd}
        try:
            res=campaign.solve_once(Mach=M,alpha=a,seed_cr=cr,seed_ci=ci,
                                    settings=settings,config=cfg,
                                    parameterization=campaign.solver_parameterization(seed_ci,prod))
            rec.update(res)
            dc=abs(complex(float(res['cr'])-seed_cr,float(res['ci'])-seed_ci))
            rec['delta_c_vs_reference_seed']=dc
            rec['near_reference_branch']=bool(dc <= 5.e-5)
            rec['numeric_pass']=bool(res['accepted'] and res['optimizer_success']
                        and math.isfinite(float(res['residual_norm']))
                        and float(res['residual_norm']) <= HIST_TOL
                        and float(res['ci'])>0 and dc <= 5.e-5)
        except Exception as exc:
            rec.update({'accepted':False,'optimizer_success':False,'numeric_pass':False,
                        'error':f'{type(exc).__name__}: {exc}'})
        attempts.append(rec)

    good=[a for a in attempts if a.get('numeric_pass')]
    pairs=[]
    for ia,left in enumerate(good):
        for right in good[ia+1:]:
            # Distinct initial imaginary-part seeds: not merely different FD steps.
            if abs(float(left['seed_ci'])-float(right['seed_ci'])) <= max(1.e-15,1.e-10*seed_ci):
                continue
            c1=complex(float(left['cr']),float(left['ci']))
            c2=complex(float(right['cr']),float(right['ci']))
            distance=abs(c1-c2)
            rel_ci=abs(float(left['ci'])-float(right['ci']))/max(min(float(left['ci']),float(right['ci'])),1.e-12)
            if distance <= 1.e-5 and rel_ci <= .01:
                pairs.append((distance,rel_ci,left,right))
    if not pairs:
        return None,attempts,{'confirmed':False,'valid_attempt_count':len(good),
                      'reason':'Fewer than two agreeing solutions from distinct ci seeds'}
    # Select lowest-residual solution from the most agreeing pair.
    pairs.sort(key=lambda x:(x[0], x[1], min(float(x[2]['residual_norm']),float(x[3]['residual_norm']))))
    distance,rel_ci,left,right=pairs[0]
    chosen=min((left,right),key=lambda x:float(x['residual_norm']))
    selected={key:value for key,value in chosen.items() if key not in ('numeric_pass','near_reference_branch','attempt_id','linear_ci_diff_step','delta_c_vs_reference_seed')}
    selected['accepted']=True
    selected['optimizer_success']=True
    selected['robust_agreement_confirmed']=True
    selected['confirming_attempts']=left['attempt_id']+'|'+right['attempt_id']
    selected['confirming_delta_c']=distance
    selected['confirming_relative_ci']=rel_ci
    selected['selection_basis']='two accepted agreeing roots, different ci seeds, same requested ODE settings'
    return selected,attempts,{'confirmed':True,'valid_attempt_count':len(good),
                      'confirming_attempts':[left['attempt_id'],right['attempt_id']],
                      'delta_c':distance,'relative_ci':rel_ci}

def calc(p1,out,i):
    import numpy as np
    import pandas as pd
    cfg,pts,campaign,audit,modal=validate_and_load(p1)
    task=out/'results'/f'task_{i:03d}'
    if (task/'DONE.json').exists():
        print('[EXISTS]',task/'DONE.json');return
    if task.exists() and any(task.iterdir()):
        raise RuntimeError(f'Incomplete V5 directory exists; do not overwrite: {task}')
    pt=pts[i];M=float(pt['Mach']);a=float(pt['alpha'])
    seed_cr,seed_ci=get_seed(p1,i)
    prod=json.loads((p1/'code/configs/production/classical/dense_supersonic_campaign_config.json').read_text())
    settings=list(cfg['spectral_settings'])+extra_settings()
    spec=[]
    detailed_attempts=[]
    for item in settings:
        s=campaign.SolverSettings(item['id'],float(item['extent']),float(item['matching_y']),float(item['max_step']),float(item['rtol']),float(item['atol']))
        row={'audit_setting':item['id'],'extent':s.extent,'matching_y':s.matching_y,'max_step':s.max_step,'rtol':s.rtol,'atol':s.atol,
             'seed_source':'V1_accepted_box_L50','seed_cr':seed_cr,'seed_ci':seed_ci}
        try:
            r, trials, confirmation=robust_solve(campaign,M,a,s,prod,seed_cr,seed_ci)
            detailed_attempts.append({'audit_setting':s.name,'attempts':trials,'confirmation':confirmation})
            if r is None:
                row.update({'accepted':False,'optimizer_success':False,
                            'robust_agreement_confirmed':False,
                            'error':confirmation['reason']})
                print(f'[task {i}] {s.name}: FAIL; no agreed pair, valid_attempts={confirmation["valid_attempt_count"]}',flush=True)
            else:
                row.update(r)
                delta=complex(float(r['cr'])-seed_cr,float(r['ci'])-seed_ci)
                row['delta_c_vs_seed']=abs(delta)
                row['relative_ci_vs_seed']=abs(float(r['ci'])-seed_ci)/seed_ci
                row['error']=''
                print(f'[task {i}] {s.name}: CONFIRMED residual={r["residual_norm"]:.4e} delta={abs(delta):.4e} pair={r["confirming_attempts"]}',flush=True)
        except Exception as exc:
            row.update({'accepted':False,'optimizer_success':False,
                        'robust_agreement_confirmed':False,
                        'error':f'{type(exc).__name__}: {exc}'})
            print(f'[task {i}] {s.name} ERROR {exc}',flush=True)
        spec.append(row)
    # Modal reconstruction deliberately uses the independently recomputed strict L50 root.
    byid={r['audit_setting']:r for r in spec}
    r=byid['box_L50']
    modal_rows=[];modal_arrays={}
    if str(r.get('accepted','')).lower()=='true':
        spectral_row=pd.Series({'alpha':a,'cr':float(r['cr']),'ci':float(r['ci']),'matching_y':1.0})
        for item in cfg['modal_settings']:
            try:
                mode_config=dict(prod,**item)
                arrays,meta=modal.reconstruct_mode(row=spectral_row,Mach=M,config=mode_config)
                modal_arrays[item['id']]=arrays
                modal_rows.append({'modal_setting':item['id'],'modal_success':True,**meta,'error':''})
                print(f'[task {i}] {item["id"]} match={meta["gamma_mismatch_at_match"]:.4e}',flush=True)
            except Exception as exc:
                modal_rows.append({'modal_setting':item['id'],'modal_success':False,'error':f'{type(exc).__name__}: {exc}'})
    else:
        modal_rows=[{'modal_setting':item['id'],'modal_success':False,'error':'box_L50 rerun not accepted'} for item in cfg['modal_settings']]
    errs=audit.modal_errors(modal_arrays,cfg)
    task.mkdir(parents=True,exist_ok=False)
    write_once(task/'spectral_runs.csv',csv_text(spec))
    write_once(task/'all_optimizer_attempts.json',json_text(detailed_attempts))
    write_once(task/'modal_runs.csv',csv_text(modal_rows))
    write_once(task/'modal_errors.csv',csv_text(errs))
    if modal_arrays:
        payload={f'{key}__{field}':values for key,arr in modal_arrays.items() for field,values in arr.items()}
        with (task/'modal_arrays.npz').open('xb') as f:np.savez_compressed(f,**payload)
    manifest={'version':'P1_ROBUST_REAUDIT_V5','task_index':i,'Mach':M,'alpha':a,'seed_source':'V1_box_L50; deterministic multi-start recovery',
              'spectral_attempts':len(spec),'modal_attempts':len(modal_rows),'date_utc':now(),
              'note':'Multi-start convergence calibration only. Not independent branch validation or REF2000 certificate.'}
    write_once(task/'DONE.json',json_text(manifest))
    print('[DONE]',task,flush=True)


def flag(x):return str(x).strip().lower() in ('true','1','yes')
def num(v):
    try:return float(v)
    except (TypeError,ValueError):return float('nan')

def delta(a,b):return abs(complex(num(a['cr']),num(a['ci']))-complex(num(b['cr']),num(b['ci'])))

def summarize(p1,out):
    cfg,pts,*_=validate_and_load(p1,import_science=False)
    result=[]
    for i,p in enumerate(pts):
        task=out/'results'/f'task_{i:03d}'
        entry={'task_index':i,'Mach':float(p['Mach']),'alpha':float(p['alpha'])}
        if not (task/'DONE.json').is_file():
            result.append({**entry,'status':'PENDING','reasons':['DONE.json absent']});continue
        spectral=read_rows(task/'spectral_runs.csv');modals=read_rows(task/'modal_runs.csv');errors=read_rows(task/'modal_errors.csv')
        by={r['audit_setting']:r for r in spectral}
        reasons=[]
        if len(spectral)!=10 or set(by)!=set(SPECTRAL_IDS+EXTRA_IDS):
            reasons.append('Missing or duplicate spectral settings')
        for key in SPECTRAL_IDS+EXTRA_IDS:
            r=by.get(key)
            if r is None:continue
            if not flag(r.get('accepted')) or not flag(r.get('optimizer_success')):
                reasons.append(f'{key} not accepted/optimizer_success')
            if not flag(r.get('robust_agreement_confirmed')):
                reasons.append(f'{key} not confirmed by distinct seeds')
            if not math.isfinite(num(r.get('residual_norm'))) or num(r.get('residual_norm'))>HIST_TOL:
                reasons.append(f'{key} residual exceeds {HIST_TOL:g}')
            if not num(r.get('ci'))>0: reasons.append(f'{key} ci<=0')
        if not math.isfinite(num(p['reference_residual_norm'])) or num(p['reference_residual_norm'])>HIST_TOL:
            reasons.append('Frozen reference residual exceeded threshold')
        pairs=[('L40_L50','strict_L40_y1','box_L50',1e-5),('nominal_strict','accuracy_nominal','strict_L40_y1',1e-5),
               ('matching_y0p5','matching_y0p5','strict_L40_y1',1e-5),('matching_y1p5','matching_y1p5','strict_L40_y1',1e-5)]
        diffs={}
        for name,left,right,limit in pairs:
            if left in by and right in by:
                d=delta(by[left],by[right]);diffs[name]=d
                if not math.isfinite(d) or d>limit:reasons.append(f'{name}={d:.4e} > {limit:g}')
        modalby={r['modal_setting']:r for r in modals}
        if len(modals)!=3 or set(modalby)!=set(MODAL_IDS):reasons.append('Missing modal settings')
        for key in MODAL_IDS:
            if not flag(modalby.get(key,{}).get('modal_success')):reasons.append(f'{key} failed')
        errby={r['modal_setting']:r for r in errors}
        mr=errby.get('modal_nominal',{})
        mval=num(mr.get('p_rel_l2_core'))
        if not math.isfinite(mval) or mval>0.005:reasons.append(f'modal_nominal_p_rel_l2_core={mval} > .005')
        metrics={'historical_comparisons':diffs,'modal_nominal_rel_l2_core':mval if math.isfinite(mval) else None}
        for key in ('accuracy_coarse','accuracy_nominal','strict_L50_refined','box_L60'):
            if key in by and 'box_L50' in by:
                d=delta(by[key],by['box_L50'])
                ref_ci=num(by['box_L50']['ci'])
                metrics[f'{key}_vs_box_L50_abs_c']=d if math.isfinite(d) else None
                metrics[f'{key}_vs_box_L50_relative_ci']=(abs(num(by[key]['ci'])-ref_ci)/ref_ci if ref_ci>0 else None)
        result.append({**entry,'status':'PASS_HISTORICAL_GATES_ROBUST_V5' if not reasons else 'FAIL',
                       'reasons':reasons,'metrics':metrics,
                       'caveat':'Warm-start pilot; all attempts logged. Full branch identity, far-field mode and a frozen ci-refinement gate still need independent validation'})
    summary={'version':'P1_ROBUST_REAUDIT_V5','n':len(result),'pass_count':sum(x['status'].startswith('PASS_') for x in result),
             'fail_count':sum(x['status']=='FAIL' for x in result),'pending_count':sum(x['status']=='PENDING' for x in result),
             'status':'CALIBRATION_ONLY_NOT_REF2000_CERTIFICATE','points':result}
    output=out/'P1_V5_SUMMARY.json'
    # summary may be rerun as tasks finish; it is not an immutable scientific record.
    output.write_text(json_text(summary),encoding='utf-8')
    print(f'[SUMMARY] {summary["pass_count"]} PASS historical / {summary["fail_count"]} FAIL / {summary["pending_count"]} PENDING')
    for x in result:
        print(' ',x['task_index'],f'M={x["Mach"]:.3f}',f'alpha={x["alpha"]:.4f}',x['status'])
        for item in x.get('reasons',[]):print('   -',item)
        for k,v in x.get('metrics',{}).items():
            if k.endswith('relative_ci'):print(f'   - {k}: {v:.3%}' if v is not None else f'   - {k}: unavailable')
    print('[REPORT]',output)
    return 0


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--p1',type=Path,required=True)
    ap.add_argument('--output-dir',type=Path,required=True)
    group=ap.add_mutually_exclusive_group(required=True)
    group.add_argument('--preflight',action='store_true')
    group.add_argument('--task-index',type=int)
    group.add_argument('--summarize',action='store_true')
    args=ap.parse_args()
    p1=args.p1.resolve();out=args.output_dir.resolve()
    if out==p1 or p1 in out.parents:raise RuntimeError('V5 outputs must be outside frozen P1')
    if args.summarize:return summarize(p1,out)
    cfg,pts,_,_,_=validate_and_load(p1,import_science=True)
    for i in range(4):
        cr,ci=get_seed(p1,i)
        print(f'[SEED] task={i} M={float(pts[i]["Mach"]):.3f} a={float(pts[i]["alpha"]):.4f} L50 c={cr:.12g}+{ci:.8g}i')
    if args.preflight:
        print('[OK] V5 preflight: 8 historical + 2 extra spectral settings, 3 modal levels, source SHA256, imports')
        print('[OK] NO SOLVES EXECUTED')
        return 0
    if args.task_index not in range(4):raise ValueError('task-index must be 0..3')
    return calc(p1,out,args.task_index) or 0

if __name__=='__main__':
    try:raise SystemExit(main())
    except Exception as e:
        print('[ERROR]',type(e).__name__,str(e),file=sys.stderr)
        raise SystemExit(1)

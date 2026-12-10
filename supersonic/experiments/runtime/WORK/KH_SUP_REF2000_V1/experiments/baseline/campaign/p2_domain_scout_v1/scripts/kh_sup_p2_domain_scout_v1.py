#!/usr/bin/env python3
"""Supersonic KH P2: 40-coordinate exploratory coverage, NOT REF2000 certification.

32 older-reference witness coordinates on 8 Machs; four continuation chains
M1.90->1.925->1.95->1.975->2.00, at four specified alphas. 
Writes only new P2 directory. Old sources, results, and sealed tests untouched.
"""
from __future__ import annotations
import argparse, csv, hashlib, importlib.util, io, json, math, os, sys, tempfile
from pathlib import Path
sys.dont_write_bytecode = True

OLDER_MACH = (1.,1.05,1.10,1.20,1.40,1.60,1.80,1.90)
BOUNDARY_ALPHA = (.05,.09,.14,.19)
STAGES = ('box_L50','strict_L50_refined','box_L60')
TOL = 1.e-8
RADIUS = .02     # Only a local scout heuristic, NOT branch verification.


def dump(data):
    return json.dumps(data,indent=2,sort_keys=True,allow_nan=False,ensure_ascii=False,default=str)+'\n'

def atomic(path, data):
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,prefix='.'+path.name+'.',suffix='.tmp',mode='w',encoding='utf-8',delete=False) as f:
        f.write(data); tmp=Path(f.name)
    os.replace(tmp,path)

def once(path,data):
    if path.exists():
        if path.read_text(encoding='utf-8')!=data: raise RuntimeError(f'Frozen P2 input differs: {path}')
    else: atomic(path,data)

def table(rows,fields):
    f=io.StringIO();w=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');w.writeheader();w.writerows(rows);return f.getvalue()

def read_csv(p):
    with p.open(newline='',encoding='utf-8') as f: return list(csv.DictReader(f))

def find_ref(root):
    paths=sorted((root/'reports').glob('KH_SUP_REF2000_PREFLIGHT_V1_*/02_HISTORICAL_REFERENCE_POINTS.csv'))
    if len(paths)!=1: raise RuntimeError(f'Expected exactly one P0 historical CSV, got {len(paths)}: {paths}')
    return paths[0]

def build_tasks(ref):
    rows=read_csv(ref)
    if len(rows)!=895: raise RuntimeError(f'Expected 895 preliminary reference points; found {len(rows)}')
    db={}
    for r in rows:
        m=round(float(r['Mach']),7);a=round(float(r['alpha']),9)
        if (m,a) in db: raise RuntimeError(f'Duplicate historical coord {(m,a)}')
        db[(m,a)]=r
    tasks=[];targets=[]
    for m in OLDER_MACH:
        candidates=sorted((r for (mm,a),r in db.items() if abs(mm-m)<1e-8),key=lambda z:float(z['alpha']))
        if len(candidates)<20: raise RuntimeError(f'Not enough historical candidates for {m}')
        positions=[0,round(.30*(len(candidates)-1)),round(.65*(len(candidates)-1)),len(candidates)-1]
        for pos in positions:
            r=candidates[pos];i=len(tasks)
            entry={'task_index':i,'type':'historical','Mach':m,'alpha':float(r['alpha']),
                'seed_cr':float(r['cr']),'seed_ci':float(r['ci']),'seed_source':'P0 historical witness, preliminary',
                'historical_cr':float(r['cr']),'historical_ci':float(r['ci'])}
            tasks.append(entry);targets.append({'target_id':len(targets),'task_index':i,'Mach':m,'alpha':entry['alpha'],'type':'historical'})
    for alpha in BOUNDARY_ALPHA:
        a=round(alpha,9);r85=db.get((1.85,a));r90=db.get((1.90,a))
        if r85 is None or r90 is None:raise RuntimeError(f'Missing M1.85/1.90 history at alpha={alpha}')
        i=len(tasks)
        tasks.append({'task_index':i,'type':'boundary_chain','Mach':None,'alpha':alpha,
            'seed_cr':float(r90['cr']),'seed_ci':float(r90['ci']),
            'previous_cr':float(r85['cr']),'previous_ci':float(r85['ci']),
            'seed_source':'M=1.85,1.90 extrapolation (hypothesis only)'})
        for m in (1.95,2.0):
            targets.append({'target_id':len(targets),'task_index':i,'Mach':m,'alpha':alpha,'type':'boundary_continuation'})
    assert len(tasks)==36 and len(targets)==40
    return tasks,targets,rows

def import_science(p1,v5):
    path=v5/'scripts'/'kh_sup_p1_robust_reaudit_v5.py'
    if not path.is_file():raise RuntimeError(f'No V5 helper: {path}')
    spec=importlib.util.spec_from_file_location('p2_v5_readonly_helper',path)
    helper=importlib.util.module_from_spec(spec);sys.modules[spec.name]=helper;spec.loader.exec_module(helper)
    config,points,campaign,audit,modal=helper.validate_and_load(p1,import_science=True)
    return helper,config,campaign

def settings_map(helper,p1,campaign):
    cfg=json.loads((p1/'audit/audit_config.json').read_text(encoding='utf-8'))
    records={d['id']:d for d in cfg['spectral_settings']+helper.extra_settings()}
    out={}
    for name in STAGES:
        item=records[name]
        out[name]=campaign.SolverSettings(name,float(item['extent']),float(item['matching_y']),
                                         float(item['max_step']),float(item['rtol']),float(item['atol']))
    return out

def seeded_solve(campaign,production,setting,M,a,cr,ci):
    attempts=[]
    if not all(math.isfinite(t) for t in (M,a,cr,ci)) or ci<=0: return None,[{'error':'nonfinite or nonpositive seed'}]
    # Real and imaginary perturbations, same numeric integrator and FD step.
    variants=[('baseline',cr,ci),('cr_plus_0p002',cr+.002,ci),('cr_minus_0p002',cr-.002,ci),
              ('ci_plus_0p5pct',cr,ci*1.005),('ci_minus_0p5pct',cr,ci*.995)]
    params=dict(production,linear_ci_diff_step=.02,log_ci_diff_step=.02,
                max_nfev=max(200,int(production.get('max_nfev',100))))
    valid=[]
    for label,x,y in variants:
        record={'seed_id':label,'seed_cr':x,'seed_ci':y}
        try:
            r=campaign.solve_once(Mach=M,alpha=a,seed_cr=x,seed_ci=y,settings=setting,
                      config=params,parameterization=campaign.solver_parameterization(y,production))
            c=complex(float(r['cr']),float(r['ci'])); residual=float(r['residual_norm'])
            good=(bool(r['accepted']) and bool(r['optimizer_success']) and math.isfinite(residual)
                  and residual<=TOL and math.isfinite(c.real) and math.isfinite(c.imag) and c.imag>0)
            distance=abs(c-complex(cr,ci))
            record.update(cr=c.real,ci=c.imag,residual_norm=residual,nfev=r.get('nfev'),
                optimizer_success=bool(r['optimizer_success']),accepted=bool(r['accepted']),
                numeric_pass=good,delta_to_predictor=distance,near_predictor=good and distance<=RADIUS)
            if good and distance<=RADIUS:valid.append(record)
        except Exception as e:record.update(numeric_pass=False,near_predictor=False,error=f'{type(e).__name__}: {e}')
        attempts.append(record)
    if not valid:return None,attempts
    # Closest to provisional predictor. Tie-break by lower residual.
    best=min(valid,key=lambda z:(z['delta_to_predictor'],z['residual_norm']))
    return best,attempts

def numerical_point(campaign,settings,production,M,a,seed_cr,seed_ci,full=True):
    tested=STAGES if full else ('box_L50',)
    all_attempts=[];solutions={};chosen_l50=None
    for name in tested:
        # Refined solves start from the L50 candidate, but remain independently optimized.
        xs,ys=(float(chosen_l50['cr']),float(chosen_l50['ci'])) if chosen_l50 and name!='box_L50' else (seed_cr,seed_ci)
        result,attempts=seeded_solve(campaign,production,settings[name],M,a,xs,ys)
        all_attempts.extend([dict(setting=name,**r) for r in attempts])
        solutions[name]=result
        if name=='box_L50':chosen_l50=result
        print(f'[SCOUT] M={M:.3f} a={a:.4f} {name} numeric={result is not None} '
              f'res={None if result is None else result["residual_norm"]}',flush=True)
    discrepancies={}
    if full and all(solutions.get(k) is not None for k in STAGES):
        c0=complex(solutions['box_L50']['cr'],solutions['box_L50']['ci'])
        for name in STAGES[1:]:
            c=complex(solutions[name]['cr'],solutions[name]['ci'])
            discrepancies[name]={'delta_cr':abs(c.real-c0.real),'delta_ci':abs(c.imag-c0.imag),
                                 'delta_c':abs(c-c0),'relative_ci':abs(c.imag-c0.imag)/max(c0.imag,1e-12)}
    status='SCOUT_CANDIDATE' if len(discrepancies)==2 else ('INTERMEDIATE_CANDIDATE' if not full and chosen_l50 else 'UNRESOLVED')
    return {'Mach':M,'alpha':a,'status':status,'solutions':solutions,'refinement':discrepancies,'attempts':all_attempts,
            'caveat':'Not independent branch identification, not a modal or REF2000 certificate'}

def task_run(p1,v5,out,i):
    tasks=json.loads((out/'P2_TASKS.json').read_text(encoding='utf-8'))
    if i<0 or i>=len(tasks):raise RuntimeError('Invalid task index')
    dst=out/'results'/f'task_{i:03d}'
    if dst.exists():raise RuntimeError(f'P2 output already exists, refusing overwrite: {dst}')
    helper,cfg,campaign=import_science(p1,v5)
    settings=settings_map(helper,p1,campaign)
    production=json.loads((p1/'code/configs/production/classical/dense_supersonic_campaign_config.json').read_text())
    task=tasks[i];a=float(task['alpha']);records=[]
    if task['type']=='historical':
        records.append(numerical_point(campaign,settings,production,float(task['Mach']),a,float(task['seed_cr']),float(task['seed_ci'])))
    else:
        m_prevprev=1.85;c_prevprev=complex(float(task['previous_cr']),float(task['previous_ci']))
        m_prev=1.90;c_prev=complex(float(task['seed_cr']),float(task['seed_ci']))
        for M in (1.925,1.95,1.975,2.0):
            step=(M-m_prev)/(m_prev-m_prevprev)
            extrap=c_prev+step*(c_prev-c_prevprev)
            extrap=complex(extrap.real,max(extrap.imag,1e-8))
            record=numerical_point(campaign,settings,production,M,a,extrap.real,extrap.imag,full=M in (1.95,2.0))
            records.append(record)
            chosen=record['solutions'].get('box_L50')
            if chosen is None:
                print(f'[STOP] M continuation failed at M={M:.3f}, alpha={a}',flush=True)
                break
            m_prevprev,c_prevprev=m_prev,c_prev
            m_prev,c_prev=M,complex(chosen['cr'],chosen['ci'])
    dst.mkdir(parents=True,exist_ok=False)
    atomic(dst/'SCOUT.json',dump({'task':i,'task_type':task['type'],'records':records,'version':'P2_DOMAIN_SCOUT_V1',
                            'status':'DIAGNOSTIC_ONLY_NOT_CERTIFICATE'}))
    atomic(dst/'DONE.json',dump({'task':i,'record_count':len(records),'completed':True,'scientific_failures_are_recorded':True}))
    print('[DONE]',dst,flush=True)

def summary(out):
    tasks=json.loads((out/'P2_TASKS.json').read_text());targets=json.loads((out/'P2_TARGETS_40.json').read_text())
    table_rows=[];missing=[]
    for task in tasks:
        i=task['task_index'];p=out/'results'/f'task_{i:03d}'/'SCOUT.json'
        if not p.is_file():missing.append(i);continue
        d=json.loads(p.read_text());recs={(round(float(r['Mach']),5),round(float(r['alpha']),7)):r for r in d['records']}
        for target in (t for t in targets if t['task_index']==i):
            m,a=float(target['Mach']),float(target['alpha']);r=recs.get((round(m,5),round(a,7)))
            row={'target_id':target['target_id'],'task':i,'Mach':m,'alpha':a,
                 'status':'NOT_REACHED' if r is None else r['status'],'cr':'','ci':'','res_L50':'',
                 'delta_cr_refined':'','delta_ci_refined':'','delta_c_refined':'','relative_ci_refined':'',
                 'delta_cr_L60':'','delta_ci_L60':'','delta_c_L60':'','relative_ci_L60':''}
            if r:
                l50=r['solutions'].get('box_L50')
                if l50:row.update(cr=l50['cr'],ci=l50['ci'],res_L50=l50['residual_norm'])
                for name,suffix in [('strict_L50_refined','refined'),('box_L60','L60')]:
                    diff=r['refinement'].get(name)
                    if diff:
                        for f in ('delta_cr','delta_ci','delta_c','relative_ci'):row[f+'_'+suffix]=diff[f]
            table_rows.append(row)
    table_rows.sort(key=lambda x:x['target_id'])
    count={name:sum(1 for r in table_rows if r['status']==name) for name in ('SCOUT_CANDIDATE','UNRESOLVED','NOT_REACHED')}
    report={'version':'P2_DOMAIN_SCOUT_V1','scope':'40 exploratory coordinates, NOT certified references',
           'expected_tasks':36,'finished_tasks':36-len(missing),'missing_task_indices':missing,
           'expected_targets':40,'reported_targets':len(table_rows),'status_counts':count,
           'reference':'P0 historical table is only provisional, and M=1.95/2 continuation is not globally independent',
           'limitations':['No eigenmodes here','No independent multibranch/root identity proof',
                          'No neutral boundary mapped','No frozen cr/ci error tolerance','No 2000-point data certification']}
    atomic(out/'P2_SCOUT_SUMMARY.json',dump(report))
    if table_rows:atomic(out/'P2_SCOUT_TABLE.csv',table(table_rows,list(table_rows[0])))
    print('[P2]',dump(report));return 0 if not missing else 2

def prepare(p1,v5,out):
    root=p1.parent
    rfile=find_ref(root)
    tasks,targets,hist=build_tasks(rfile)
    out.mkdir(parents=True,exist_ok=True)
    once(out/'P2_TASKS.json',dump(tasks))
    once(out/'P2_TARGETS_40.json',dump(targets))
    once(out/'P2_SOURCE_PROVENANCE.json',dump({'p0_reference_csv':str(rfile),
           'sha256':hashlib.sha256(rfile.read_bytes()).hexdigest(),
           'p1_snapshot':str(p1),'v5_helper':str(v5),'task_count':len(tasks),'target_count':len(targets),
           'status':'PRELIMINARY_CALIBRATION_ONLY'}))
    print('[PREPARED]',len(tasks),'array tasks,',len(targets),'scouting targets')
    for m in OLDER_MACH:print('[HISTORY] M',m,[t['alpha'] for t in tasks if t.get('Mach')==m])
    print('[BOUNDARY] M=1.95/2.0; alpha=',list(BOUNDARY_ALPHA))
    print('[WARNING] Historical roots are only predictors, not branch certification.')

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--p1',type=Path,required=True);ap.add_argument('--v5',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    group=ap.add_mutually_exclusive_group(required=True)
    group.add_argument('--prepare',action='store_true');group.add_argument('--preflight',action='store_true')
    group.add_argument('--task-index',type=int);group.add_argument('--summarize',action='store_true')
    args=ap.parse_args();p1,v5,out=(getattr(args,n).resolve() for n in ('p1','v5','out'))
    if any(out==r or r in out.parents for r in (p1,v5)):
        raise RuntimeError('New P2 output must not be inside immutable P1 or V5')
    if args.prepare:prepare(p1,v5,out);return 0
    if args.preflight:
        if not (out/'P2_TASKS.json').is_file():raise RuntimeError('Run --prepare first')
        helper,cfg,campaign=import_science(p1,v5)
        settings_map(helper,p1,campaign)
        t=json.loads((out/'P2_TASKS.json').read_text());p=json.loads((out/'P2_TARGETS_40.json').read_text())
        assert len(t)==36 and len(p)==40
        print('[OK] 36 tasks / 40 targets prepared')
        print('[OK] P1 source hashes and private imports verified')
        print('[OK] Strict L50/L50 refined/L60 settings available')
        print('[OK] PRE-FLIGHT PASSED; NO NUMERICAL SOLVE')
        return 0
    if args.task_index is not None:task_run(p1,v5,out,args.task_index);return 0
    return summary(out)

if __name__=='__main__':
    try:sys.exit(main())
    except Exception as e:
        print(f'[ERROR] {type(e).__name__}: {e}',file=sys.stderr)
        sys.exit(1)

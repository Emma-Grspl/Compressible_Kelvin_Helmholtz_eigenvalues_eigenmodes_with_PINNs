#!/usr/bin/env python3
"""REF2000 4-method comparison, physical c_r>=0, no training, no reference-seeded roots.

Modes: preflight, prepare, pilot, worker --index 0..479, report.
All numerical source campaigns remain unmodified. This is a NEW versioned campaign.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

OUT_NAME='S4AB_FINAL_4METHODS_REF2000_V1_1_20261116'
STUDY='S4AB_SEEDROBUST_N120_N125_N127_REF2000_V1_20261115'
REF_SHA='6416310026857048601eb17a12f0eee4919be87ad76737dbf3c081b9e4473ead'
DIRECT_SHA='114f33ce0a8a500bef00016a6de04e365a713c12651f3f98810135fb808f504c'
P1_SHA='cb7f88325e24d8bd4991bd41fd9f5872970e12b815610cc5a873ff0ab2a48564'
PHYS_SHA='655695d1fe44b2fd6094292cc587371674a7fc9029751d94943135d93fcad8cf'
SR_SHA='66143ba47ce65e0b58bdd4bfa775360da2953eac575b804e9883653cb98abeac' # completed 9-atlas evaluator
CR_RANGE=0.5303116409469731
CI_RANGE=0.1832481158506915
CHUNK=50
N_CHUNK=40
METHODS=(('classical',0),('pinn_direct_120',0),('pinn_direct_127',0),
         ('random_seeded',1),('random_seeded',2),('random_seeded',3),
         ('pinn_seeded_120',1),('pinn_seeded_120',2),('pinn_seeded_120',3),
         ('pinn_seeded_127',1),('pinn_seeded_127',2),('pinn_seeded_127',3))
SEEDS={1:11939,2:24471,3:39077}
GENERIC_SEEDS=((.10,1.e-4),(.50,1.e-4),(.90,1.e-4),(.10,2.e-3),(.50,2.e-3),(.90,2.e-3))
# Same Riccati numerical settings for all root solvers, only initial guesses differ.
ROOTCFG={
    'method':'DOP853','root_tolerance':1e-8,'ci_floor':1e-12,'ci_upper':0.20,
    'cr_half_width':0.20,'ci_factor':100.,'direct_ci_switch':1.e-3,
    'direct_ci_scale_floor':1e-4,'log_ci_diff_step':1.e-4,
    'linear_ci_diff_step':1.e-3,'optimizer_xtol':1.e-11,
    'optimizer_ftol':1.e-11,'optimizer_gtol':1.e-11,'max_nfev':100,
}

def require(condition,message):
    if not condition: raise RuntimeError('STOP: '+str(message))

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def json_read(path):return json.loads(Path(path).read_text())

def write_json_new(path,obj):
    with Path(path).open('x') as f:json.dump(obj,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n')

def load_module(path,name):
    spec=importlib.util.spec_from_file_location(name,str(path)); require(spec and spec.loader,'cannot import '+str(path))
    mod=importlib.util.module_from_spec(spec);sys.modules[name]=mod;spec.loader.exec_module(mod)
    return mod

def paths():
    require(os.environ.get('WORK'),'missing WORK')
    root=Path(os.environ['WORK'])/'KH_SUP_REF2000_V1'
    s4=root/'experiments/stage4_expert_tuning'
    exp=s4/'experiments'
    old=exp/STUDY
    src=s4/'blumen_ref2000_196_198_S4AB_v1_3fxI3pAI/03_REF2000_CORRECTED_ID196_198.csv'
    p1=root/'experiments/baseline/campaign/p1_calibration_v1/code/scripts/evaluation/run_dense_supersonic_campaign.py'
    return dict(root=root, s4=s4, exp=exp, out=exp/OUT_NAME, old=old, ref=src, p1=p1,
                sr=old/'code/s4ab_seedrobust_ref2000_v1.py')

def package_dir(prepared=False):
    return paths()['out']/'code' if prepared else Path(__file__).resolve().parent

def validate_source(prepared=False):
    p=paths();pkg=package_dir(prepared)
    require(p['ref'].is_file() and sha(p['ref'])==REF_SHA,'REF2000 SHA drift')
    require(p['p1'].is_file() and sha(p['p1'])==P1_SHA,'production P1 source SHA drift')
    require((pkg/'p1_riccati_physical_v1.py').is_file() and
            sha(pkg/'p1_riccati_physical_v1.py')==PHYS_SHA,'physical copy source drift')
    direct=pkg/'PINN_DIRECT_N120_N127_S1_REF2000_4000.csv'
    require(direct.is_file() and sha(direct)==DIRECT_SHA,'PINN direct points source drift')
    require(p['sr'].is_file() and sha(p['sr'])==SR_SHA,
            'completed seed-robust evaluator source SHA drift')
    if prepared and (p['out']/'MANIFEST.json').is_file():
        expected=json_read(p['out']/'MANIFEST.json')['runner_sha256']
        require(sha(pkg/'s4ab_final_4methods_v1_1.py')==expected,
                'prepared campaign code changed')
    require((p['old']/'results/03_SEED_ROBUSTNESS_REPORT.json').is_file(),
            'completed seed robustness report missing')
    sr_rep=json_read(p['old']/'results/03_SEED_ROBUSTNESS_REPORT.json')
    require(sr_rep.get('status')=='COMPLETE' and sr_rep.get('n_predictions')==18000,
            'seed-robust REF2000 evaluation incomplete')
    assert len(METHODS)==12
    ref=pd.read_csv(p['ref'])
    require(len(ref)==2000 and ref.target_id.nunique()==2000,'invalid REF2000')
    require(ref[['Mach','alpha','cr','ci']].notna().all().all(),'nonfinite ref')
    # Certified historical classical roots may carry an infinitesimal negative
    # phase speed from solver roundoff at c_r=0; NEVER rewrite REF2000 values.
    # A genuinely negative reference or neutral/stable c_i remains a hard stop.
    cr=np.asarray(ref['cr'],dtype=float)
    ci=np.asarray(ref['ci'],dtype=float)
    require(np.isfinite(cr).all() and np.isfinite(ci).all(),
            'nonfinite classical reference c_r or c_i')
    negative=cr[cr<0]
    print('REFERENCE_CR_MIN',float(cr.min()),
          'REFERENCE_CR_NEGATIVE_COUNT',int(len(negative)),
          'REFERENCE_CI_MIN',float(ci.min()),flush=True)
    require((cr>=-1.0e-7).all() and (ci>0).all(),
            'REF2000 contains c_r below -1e-7 or nonpositive c_i; '
            'inspect reference branch before starting jobs')
    if len(negative):
        print('REFERENCE_NEAR_ZERO_NEGATIVE_CR_ROUNDOFF',len(negative),
              'most_negative',float(negative.min()),
              'tolerance',-1.0e-7,
              'original_reference_unchanged=True',flush=True)
    pred=pd.read_csv(direct)
    require(len(pred)==4000 and not pred.duplicated(['budget','target_id']).any() and
            set(pred.budget.astype(int))=={120,127},'expected 4000 direct predictions')
    for n in (120,127):
        part=pred[pred.budget==n]
        require(len(part)==2000 and set(part.target_id.astype(int))==set(ref.target_id.astype(int)),
                'PINN direct missing points N'+str(n))
        merged=part.merge(ref[['target_id','Mach','alpha']],on='target_id',suffixes=('_p','_ref'),validate='one_to_one')
        require((np.abs(merged.Mach_p-merged.Mach_ref)<1e-10).all() and
                (np.abs(merged.alpha_p-merged.alpha_ref)<1e-10).all(),
                'coordinates mismatch N'+str(n))
    return p,ref,pred

def load_runtime():
    p,ref,direct=validate_source(prepared=True)
    # Reuse the exact scientific implementation that produced the completed 9-atlas audit.
    sr=load_module(p['sr'],'s4ab_existing_seed_robust_evaluator')
    _,_,frozen,original,man,v2,science,trainers=sr.build_context()
    require(set(original['ref'].target_id.astype(int))==set(ref.target_id.astype(int)),
            'baseline REF2000 target IDs mismatch')
    # P1 imports 'scripts.evaluation.test_kappa_q_modulus_reconstruction' after SR
    # configures its validated Python package paths. Production file is never touched.
    solver=load_module(p['out']/'code/p1_riccati_physical_v1.py','s4ab_physical_riccati_v1')
    require(solver.solve_with_fallbacks.__code__.co_filename.endswith('p1_riccati_physical_v1.py'),
            'physical solver not selected')
    return p,ref,direct,sr,original,man,v2,science,trainers,solver

def preflight():
    p,ref,direct=validate_source(prepared=False)
    print('REF2000_2000_SHA_PASS',REF_SHA)
    print('PINN_DIRECT_4000_SHA_PASS',DIRECT_SHA)
    print('CLASSICAL_P1_SOURCE_SHA_PASS',P1_SHA)
    print('PHYSICAL_SOLVER_COPY_SHA_PASS',PHYS_SHA)
    print('METHODS',len(METHODS),'scenarios x 2000 =',len(METHODS)*2000)
    print('NO_SCIENTIFIC_JOBS_SUBMITTED')

def prepare():
    p,ref,direct=validate_source(prepared=False)
    require(not p['out'].exists(),'new campaign already exists '+str(p['out']))
    for sub in ('code','results','logs','jobs'):(p['out']/sub).mkdir(parents=True,exist_ok=False)
    for f in ('p1_riccati_physical_v1.py','PINN_DIRECT_N120_N127_S1_REF2000_4000.csv',
              's4ab_final_4methods_v1_1.py'):
        shutil.copy2(Path(__file__).resolve().parent/f,p['out']/'code'/f)
    manifest={'runner_sha256':sha(Path(__file__).resolve()),'status':'PREPARED','n_ref2000':2000,'n_scenarios':12,'n_inferences':24000,
              'n_worker_tasks':480,'n_chunk':N_CHUNK,'chunk_size':CHUNK,
              'reference_SHA256':REF_SHA,'direct_predictions_SHA256':DIRECT_SHA,
              'production_solver_SHA256':P1_SHA,'physical_copy_SHA256':PHYS_SHA,
              'physical_cr_constraint':'cr>=0,ci>0 enforced in bounded root solver',
              'classical_initializations':list(map(list,GENERIC_SEEDS)),
              'shooting_seeds':SEEDS,'root_config':ROOTCFG,'methods':list(map(list,METHODS)),
              'no_reference_seed_selection':True,
              'latencies':'warm CPU per-point, separate root time, mode reconstruction time; excludes dataset/weights loading',
              'qualification':'Reference already used during router tuning: no independent held-out claim.'}
    write_json_new(p['out']/'MANIFEST.json',manifest)
    print('PREPARE_PASS',p['out'],'12 configs 480 CPU array jobs; no job submitted')

def reference_mode(v2,science,row):
    y,pr,delta=v2.classical_mode(row,science)
    return y,pr,float(delta)

def modal_difference(y_src,p_src,y_ref,p_ref):
    # Same phase-and-amplitude alignment, core grid and L2 normalization as the
    # frozen evaluator, for full Riccati-reconstructed (rather than PINN) modes.
    y_src=np.asarray(y_src,float);p_src=np.asarray(p_src,complex)
    y_ref=np.asarray(y_ref,float);p_ref=np.asarray(p_ref,complex)
    ordered=np.argsort(y_src);y_src=y_src[ordered];p_src=p_src[ordered]
    mask=np.isfinite(y_src)&np.isfinite(p_src.real)&np.isfinite(p_src.imag)
    y_src=y_src[mask];p_src=p_src[mask]
    require(len(y_src)>50 and np.min(y_src)<=-20 and np.max(y_src)>=20,
            'shooting mode does not cover classical core [-20,20]')
    y=np.asarray(y_ref,float);p=np.asarray(p_ref,complex)
    ok=np.isfinite(y)&np.isfinite(p.real)&np.isfinite(p.imag)&(np.abs(y)<=20)
    y=y[ok];p=p[ok]
    ordered=np.argsort(y);y=y[ordered];p=p[ordered]
    if len(y)>1201:
        ix=np.unique(np.linspace(0,len(y)-1,1201).round().astype(int));y=y[ix];p=p[ix]
    need=np.interp(y,y_src,p_src.real)+1j*np.interp(y,y_src,p_src.imag)
    den=np.vdot(need,need);norm=np.linalg.norm(p)
    require(len(y)>=50 and abs(den)>1e-30 and norm>1e-14,'invalid modal arrays')
    aligned=(np.vdot(need,p)/den)*need
    return (float(100*np.linalg.norm(aligned-p)/norm),
            float(abs(np.vdot(aligned,p))/(np.linalg.norm(aligned)*norm)))

def seed_for(method,seed_idx,tid):
    family='pinn_seeded' if method.startswith('pinn_seeded_') else method
    payload=f'S4AB_4METHODS_V1|{family}|{SEEDS[seed_idx]}|{tid}'.encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8],'little')

def initial_guess(method,seed_idx,tid,pre=None):
    rng=np.random.default_rng(seed_for(method,seed_idx,tid))
    if method=='random_seeded':
        return dict(seed_cr=float(rng.uniform(0.02,0.60)),
                    seed_ci=float(np.exp(rng.uniform(math.log(1e-4),math.log(.15)))),
                    projected=False,jitter_cr=None,jitter_ci_factor=None)
    require(pre is not None,'PINN seeded missing input prediction')
    raw_cr=float(pre['cr_pred']);raw_ci=float(pre['ci_pred'])
    require(np.isfinite(raw_cr) and np.isfinite(raw_ci),'nonfinite PINN seeding prediction')
    cr_base=max(raw_cr,0.0)
    ci_base=max(raw_ci,1e-6)
    jcr=float(rng.uniform(-0.025,0.025))
    jfac=float(np.exp(rng.uniform(-0.25,0.25)))
    return dict(seed_cr=float(np.clip(cr_base+jcr,0.0,0.80)),
                seed_ci=float(np.clip(ci_base*jfac,1e-6,.19)),
                projected=bool(raw_cr<0 or raw_ci<=0),
                jitter_cr=jcr,jitter_ci_factor=jfac)

def spectral_error(cr,ci,row):
    return float(100*abs(cr-float(row['cr']))/CR_RANGE),float(100*abs(ci-float(row['ci']))/CI_RANGE)

def attempt_solver(solver,M,alpha,scr,sci):
    t0=time.perf_counter()
    try:
        root,attempts=solver.solve_with_fallbacks(Mach=M,alpha=alpha,seed_cr=scr,seed_ci=sci,config=ROOTCFG)
        error=''
    except Exception as e:
        root=None;attempts=[];error=f'{type(e).__name__}: {str(e)}'[:350]
    seconds=time.perf_counter()-t0
    return root,attempts,seconds,error

def score_riccati_candidate(root,row,y_ref,p_ref,v2,science):
    # Never use reference truth to *select* the shooting solution.
    if root is None:return None,None,0.0,'NO_CONVERGED_ROOT'
    new_row=pd.Series({'Mach':float(row['Mach']),'alpha':float(row['alpha']),
                       'cr':float(root['cr']),'ci':float(root['ci'])})
    t0=time.perf_counter()
    try:
        y,p,_=v2.classical_mode(new_row,science)
        em,overlap=modal_difference(y,p,y_ref,p_ref)
        msg=''
    except Exception as e:
        em=overlap=None;msg=f'{type(e).__name__}: {str(e)}'[:350]
    return em,overlap,time.perf_counter()-t0,msg

def one_root_case(method,seed_idx,row,pre,solver,v2,science,y_ref,p_ref,seed_inference_seconds=0.0):
    M=float(row['Mach']);alpha=float(row['alpha']);tid=int(row['target_id'])
    if method=='classical':
        initializations=[dict(seed_cr=cr,seed_ci=ci,projected=False,
                              jitter_cr=None,jitter_ci_factor=None) for cr,ci in GENERIC_SEEDS]
    else:
        initializations=[initial_guess(method,seed_idx,tid,pre)]
    total_time=0.0;roots=[];nfail=0;n_call=0;integration_fail=0;errors=[]
    for j,initial in enumerate(initializations):
        sol,attempts,secs,error=attempt_solver(solver,M,alpha,
                        initial['seed_cr'],initial['seed_ci'])
        total_time+=secs;n_call+=sum(int(z.get('objective_calls',0)) for z in attempts)
        integration_fail+=sum(int(z.get('integration_failures',0)) for z in attempts)
        if sol is not None:
            require(float(sol['cr'])>=0 and float(sol['ci'])>0,
                    'physical-domain solver produced nonphysical accepted root')
            roots.append((float(sol['residual_norm']),j,sol))
        else:
            nfail+=1
        if error:errors.append(f'start={j}: {error}')
    roots.sort(key=lambda z:(z[0],z[1]))
    chosen=roots[0][2] if roots else None
    chosen_index=roots[0][1] if roots else -1
    seed=initializations[chosen_index] if chosen_index>=0 else initializations[0]
    cr=float(chosen['cr']) if chosen else None
    ci=float(chosen['ci']) if chosen else None
    err_cr,err_ci=spectral_error(cr,ci,row) if chosen else (None,None)
    em,ov,modal_sec,modal_error=score_riccati_candidate(chosen,row,y_ref,p_ref,v2,science)
    spectral_pass=bool(chosen and err_cr<5 and err_ci<5)
    modal_pass=bool(em is not None and em<7)
    total=seed_inference_seconds+total_time+modal_sec
    return dict(cr_pred=cr,ci_pred=ci,cr_abs_pct=err_cr,ci_abs_pct=err_ci,
        modal_rel_l2_pct=em,modal_overlap=ov,spectral_pass=spectral_pass,
        modal_pass=modal_pass,joint_pass=bool(spectral_pass and modal_pass),
        valid_physical=bool(chosen),root_converged=bool(chosen),
        n_starts=len(initializations),n_converged_starts=len(roots),
        n_failed_starts=nfail,chosen_start=chosen_index,
        seed_cr=seed['seed_cr'],seed_ci=seed['seed_ci'],
        seed_projected=seed['projected'],seed_jitter_cr=seed['jitter_cr'],
        seed_jitter_ci_factor=seed['jitter_ci_factor'],
        source_pinn_cr=float(pre['cr_pred']) if pre is not None else None,
        source_pinn_ci=float(pre['ci_pred']) if pre is not None else None,
        root_residual=float(chosen['residual_norm']) if chosen else None,
        n_objective_calls=n_call,n_integration_failures=integration_fail,
        inference_init_seconds=seed_inference_seconds,solve_seconds=total_time,modal_seconds=modal_sec,total_seconds=total,
        error_status=' | '.join(errors)[:400] if chosen is None else modal_error,
        error_kind='numerical_outcome' if chosen is None or modal_error else '')

def load_model_for_n(pid,n,man,sr,trainers,cache):
    key=(n,pid)
    if key not in cache:
        selected=man['checkpoints'][f'N{n}_S1/{pid}']
        require(selected['policy']==('BEST_JOINT' if pid in ('PINN_02','PINN_04','PINN_05') else 'FINAL'),
                'checkpoint selection policy drift '+str(key))
        ckpt=Path(selected['path']);require(ckpt.is_file() and sha(ckpt)==selected['sha256'],
                                          'checkpoint SHA drift '+str(key))
        cache[key]=sr.load_selected(ckpt,trainers,pid)
    return cache[key]

def one_pinn_case(n,row,pre,man,sr,v2,trainers,y_ref,p_ref,cache):
    pid=str(pre['pinn_id'])
    model,cfg=load_model_for_n(pid,n,man,sr,trainers,cache)
    M=float(row['Mach']);alpha=float(row['alpha'])
    t0=time.perf_counter();cr,ci=v2.predict_spectrum(model,M,alpha)
    spec_s=time.perf_counter()-t0
    require(max(abs(cr-float(pre['cr_pred'])),abs(ci-float(pre['ci_pred'])))<2e-6,
            'DIRECT_PINN_ARCHIVED_PREDICTION_MISMATCH N'+str(n)+' id='+str(row['target_id']))
    t1=time.perf_counter();em,ov=v2.modal_error(model,cfg,M,alpha,y_ref,p_ref)
    mode_s=time.perf_counter()-t1
    ec,ei=spectral_error(cr,ci,row)
    valid=bool(cr>=0 and ci>0)
    spectral=bool(ec<5 and ei<5)
    modal=bool(em<7)
    return dict(cr_pred=cr,ci_pred=ci,cr_abs_pct=ec,ci_abs_pct=ei,
        modal_rel_l2_pct=em,modal_overlap=ov,
        spectral_pass=spectral,modal_pass=modal,joint_pass=bool(spectral and modal),
        valid_physical=valid,root_converged=None,n_starts=0,
        n_converged_starts=None,n_failed_starts=None,chosen_start=None,
        seed_cr=None,seed_ci=None,seed_projected=False,
        seed_jitter_cr=None,seed_jitter_ci_factor=None,
        source_pinn_cr=None,source_pinn_ci=None,root_residual=None,
        n_objective_calls=None,n_integration_failures=None,
        inference_init_seconds=spec_s,solve_seconds=0.0,modal_seconds=mode_s,total_seconds=spec_s+mode_s,
        error_status='' if valid else 'NONPHYSICAL_PINN_CR_CI',error_kind='')

def scenario_rows(scenarios,ids,write=False):
    p,ref,direct,sr,original,man,v2,science,trainers,solver=load_runtime()
    ref=ref.set_index('target_id',drop=False)
    pred={(int(z.budget),int(z.target_id)):z._asdict() for z in direct.itertuples(index=False)}
    cache={};out=[]
    for tid in ids:
        row=ref.loc[tid];M=float(row['Mach']);alpha=float(row['alpha'])
        # REF2000 appears only after the solution has been selected, for evaluation.
        t0=time.perf_counter();y_ref,p_ref,refdelta=reference_mode(v2,science,row)
        reference_seconds=time.perf_counter()-t0
        for method,seed_idx in scenarios:
            n=(120 if '120' in method else 127 if '127' in method else None)
            pre=pred[(n,tid)] if n is not None else None
            if method.startswith('pinn_direct_'):
                rec=one_pinn_case(n,row,pre,man,sr,v2,trainers,y_ref,p_ref,cache)
            else:
                inferred_seconds=0.0
                if method.startswith('pinn_seeded_'):
                    # Include the cost of obtaining the PINN seed. The archived
                    # prediction is checked against a fresh timed forward pass.
                    model,_cfg=load_model_for_n(str(pre['pinn_id']),n,man,sr,trainers,cache)
                    start=time.perf_counter()
                    fresh_cr,fresh_ci=v2.predict_spectrum(model,M,alpha)
                    inferred_seconds=time.perf_counter()-start
                    require(max(abs(fresh_cr-float(pre['cr_pred'])),
                                abs(fresh_ci-float(pre['ci_pred'])))<2e-6,
                            'pinn-seeded input drift N'+str(n)+' id='+str(tid))
                rec=one_root_case(method,seed_idx,row,pre,solver,v2,science,y_ref,p_ref,
                                  seed_inference_seconds=inferred_seconds)
            rec=dict(method=method,budget=n,seed_idx=seed_idx,target_id=int(tid),
                Mach=M,alpha=alpha,cr_ref=float(row['cr']),ci_ref=float(row['ci']),
                reference_mode_seconds=reference_seconds,reference_nominal_strict_discrepancy=refdelta,
                execution_device='CPU',reference_used_for_seed=False,**rec)
            out.append(rec)
    return pd.DataFrame(out)

def pilot():
    p=paths();require((p['out']/'MANIFEST.json').is_file(),'prepare first')
    require(not (p['out']/'results/PILOT_PASS.json').exists(),'pilot marker already exists')
    ref=pd.read_csv(p['ref']);ids=sorted(ref.target_id.astype(int).tolist())
    # Deliberately fixed two points covering different Mach/alpha regimes.
    chosen=[ids[0],ids[len(ids)//2]]
    df=scenario_rows(METHODS,chosen)
    require(len(df)==24 and not df.duplicated(['method','seed_idx','target_id']).any(),
            'pilot wrong number of rows')
    require(df[['Mach','alpha','cr_ref','ci_ref']].notna().all().all(),
            'pilot invalid references')
    fname=p['out']/'results/PILOT_24_ROWS.csv';require(not fname.exists(),'pilot csv exists')
    df.to_csv(fname,index=False)
    write_json_new(p['out']/'results/PILOT_PASS.json',dict(status='PILOT_PASS',
        scenarios=12,n_points=2,n_rows=24,source_reference_sha=REF_SHA,
        methods=[list(m) for m in METHODS],
        converged_shooting=int(df.root_converged.fillna(False).sum()),
        note='Numerical nonconvergence recorded as outcome, not filtered out.'))
    print('FINAL_4METHODS_PILOT_PASS 2 REF2000 points x 12 scenarios = 24 rows',flush=True)
    print(df[['method','seed_idx','target_id','root_converged','joint_pass','total_seconds']].to_string(index=False),flush=True)

def worker(idx):
    p=paths();require((p['out']/'results/PILOT_PASS.json').is_file(),'pilot must pass')
    require(0<=idx<480,'worker ID out of range')
    kind=idx//N_CHUNK;part=idx%N_CHUNK;method,seed_idx=METHODS[kind]
    q=p['out']/f'results/chunk_{idx:03d}.csv'
    require(not q.exists(),'refuse overwrite existing worker '+str(q))
    ref=pd.read_csv(p['ref']).sort_values('target_id')
    ids=ref.target_id.astype(int).tolist()[part*CHUNK:(part+1)*CHUNK]
    require(len(ids)==CHUNK,'chunk not 50 points')
    data=scenario_rows([(method,seed_idx)],ids)
    require(len(data)==CHUNK,'worker not 50 records')
    temp=q.with_name('.'+q.name+'.tmp.'+str(os.getpid()))
    data.to_csv(temp,index=False);os.replace(temp,q)
    print('FINAL_4METHODS_WORKER_PASS',idx,method,seed_idx,'rows',len(data),flush=True)

def report():
    p=paths();dest=p['out']/'results'
    files=[dest/f'chunk_{i:03d}.csv' for i in range(480)]
    require(all(x.is_file() for x in files),
            'missing worker CSV '+str([x.name for x in files if not x.is_file()][:10]))
    allrows=pd.concat([pd.read_csv(f) for f in files],ignore_index=True)
    require(len(allrows)==24000 and not allrows.duplicated(['method','seed_idx','target_id']).any(),
            '24k results uniqueness failure')
    for method,seed in METHODS:
        z=allrows[(allrows.method==method)&(allrows.seed_idx==seed)]
        require(len(z)==2000 and z.target_id.nunique()==2000,
                'missing REF2000 point '+method+' '+str(seed))
    for name in ('ALL_24000_POINTWISE.csv','SUMMARY_12_CONFIGS.csv','MANIFEST_FINAL.json'):
        require(not (dest/name).exists(),'refuse overwrite '+name)
    allrows.to_csv(dest/'ALL_24000_POINTWISE.csv',index=False)
    flags=['spectral_pass','modal_pass','joint_pass','valid_physical']
    for c in flags:allrows[c]=allrows[c].astype(str).str.lower().eq('true')
    allrows['joint_physical_pass']=allrows.joint_pass & allrows.valid_physical
    summaries=[]
    for method,seed in METHODS:
        z=allrows[(allrows.method==method)&(allrows.seed_idx==seed)]
        clean=z[z.joint_physical_pass]
        s={'method':method,'seed_idx':seed,'n_test':len(z),
           'spectral_n':int(z.spectral_pass.sum()),'modal_n':int(z.modal_pass.sum()),
           'joint_legacy_n':int(z.joint_pass.sum()),
           'joint_physical_n':int(z.joint_physical_pass.sum()),
           'joint_physical_pct':float(100*z.joint_physical_pass.mean()),
           'n_nonphysical':int((~z.valid_physical).sum()),
           'n_root_converged':int(z.root_converged.astype(str).str.lower().eq('true').sum()) if not method.startswith('pinn_direct') else None,
           'mean_cr_pct':float(z.cr_abs_pct.mean()),
           'median_cr_pct':float(z.cr_abs_pct.median()),
           'p95_cr_pct':float(z.cr_abs_pct.quantile(.95)),
           'max_cr_pct':float(z.cr_abs_pct.max()),
           'mean_ci_pct':float(z.ci_abs_pct.mean()),
           'median_ci_pct':float(z.ci_abs_pct.median()),
           'p95_ci_pct':float(z.ci_abs_pct.quantile(.95)),
           'max_ci_pct':float(z.ci_abs_pct.max()),
           'mean_modal_pct':float(z.modal_rel_l2_pct.mean()),
           'median_modal_pct':float(z.modal_rel_l2_pct.median()),
           'p95_modal_pct':float(z.modal_rel_l2_pct.quantile(.95)),
           'max_modal_pct':float(z.modal_rel_l2_pct.max()),
           'max_cr_pct_accepted':float(clean.cr_abs_pct.max()) if len(clean) else None,
           'max_ci_pct_accepted':float(clean.ci_abs_pct.max()) if len(clean) else None,
           'max_modal_pct_accepted':float(clean.modal_rel_l2_pct.max()) if len(clean) else None,
           'pinn_forward_p50_s':float(z.inference_init_seconds.median()),
           'pinn_forward_p95_s':float(z.inference_init_seconds.quantile(.95)),
           'solve_p50_s':float(z.solve_seconds.median()),
           'solve_p95_s':float(z.solve_seconds.quantile(.95)),
           'modal_p50_s':float(z.modal_seconds.median()),
           'modal_p95_s':float(z.modal_seconds.quantile(.95)),
           'total_p50_s':float(z.total_seconds.median()),
           'total_p95_s':float(z.total_seconds.quantile(.95)),
           'total_execution_s':float(z.total_seconds.sum()),
           'mean_meets_thresholds':bool(z.cr_abs_pct.mean()<2 and z.ci_abs_pct.mean()<2
                                        and z.modal_rel_l2_pct.mean()<5),
           'joint_99_meets_threshold':bool(z.joint_physical_pass.sum()>=1980)}
        s['joint_acceptance_ok']=s['mean_meets_thresholds'] and s['joint_99_meets_threshold']
        summaries.append(s)
    summary=pd.DataFrame(summaries)
    summary.to_csv(dest/'SUMMARY_12_CONFIGS.csv',index=False)
    write_json_new(dest/'MANIFEST_FINAL.json',{'status':'COMPLETE','n_rows':24000,
        'n_methods':4,'n_configurations':12,'n_ref2000':2000,
        'timing_device':'CPU','latency_notes':'Excludes checkpoint loading, reference reconstruction. Includes numerical mode reconstruction in modal_seconds.',
        'frozen_reference_sha256':REF_SHA,'physical_constraint':'cr>=0 for all accepted numerical roots',
        'reference_not_used_for_root_selection':True})
    print('FINAL_4METHODS_REF2000_REPORT_COMPLETE',dest,flush=True)
    print(summary[['method','seed_idx','joint_physical_n','joint_physical_pct','total_p50_s','total_p95_s']].to_string(index=False),flush=True)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('stage',choices=('check','prepare','pilot','worker','report'))
    ap.add_argument('--index',type=int,default=-1)
    args=ap.parse_args()
    if args.stage=='check':preflight()
    elif args.stage=='prepare':prepare()
    elif args.stage=='pilot':pilot()
    elif args.stage=='worker':worker(args.index)
    elif args.stage=='report':report()

if __name__=='__main__':main()

#!/usr/bin/env python3
"""S4_AB REF2000 joint spectral+modal audit (read-only inputs).

Reconstructs classical nominal and strict modes at the *frozen* REF2000
(c_r,c_i); does not solve for new eigenvalues or modify references.
Reuses the stage-4 original classical modal reconstruction and global PINN.

Strict per-chart thresholds: |err_cr| <5%, |err_ci| <5%, aligned mode L2 <7%.
Also reports mean cr <2%, ci <2%, modal <5%, for accepted and full sets.
Any-chart success is explicitly ORACLE coverage, not a deployable chart gate.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
import os
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

CR_RANGE = 0.5303116409469731
CI_RANGE = 0.1832481158506915
CHARTS = ('C00','C01','C02','C10','C11','C12','C20','C21','C22','C30','C31','C32','C40','C41')
TUNED = {'C00':'S4_A1_C00','C01':'S4_A1_C01','C40':'S4_B1_C40','C41':'S4_B1_C41'}


def need(condition, msg):
    if not condition: raise RuntimeError('STOP: '+msg)


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()


def load_py(path, name):
    spec=importlib.util.spec_from_file_location(name,str(path))
    need(spec is not None and spec.loader is not None,'Cannot import '+str(path))
    mod=importlib.util.module_from_spec(spec)
    sys.modules[name]=mod
    spec.loader.exec_module(mod)
    return mod


def validate_files(a):
    base=a.base.resolve(); root=a.root.resolve(); diag=a.diag.resolve()
    cp=diag/'04_S4AB_ALL_CHART_PREDICTIONS_CORRECTED.csv'
    rp=diag/'03_REF2000_CORRECTED_ID196_198.csv'
    scales=diag/'09_METRICS_FIXED_NORMALIZATION.json'
    for p in (cp,rp,scales): need(p.is_file(),'Missing immutable REF2000 input '+str(p))
    n=json.loads(scales.read_text())['normalization_ranges']
    need(abs(float(n['cr'])-CR_RANGE)<1e-11 and abs(float(n['ci'])-CI_RANGE)<1e-11,
         'Normalization differs from verified REF2000 normalization')
    pred=pd.read_csv(cp)
    ref=pd.read_csv(rp)
    need(len(ref)==2000 and ref.target_id.nunique()==2000,'Need exactly 2000 distinct reference IDs')
    need(len(pred)==3387 and pred.target_id.nunique()==2000,'Need 3387 frozen predictions for 2000 targets')
    need(set(pred.chart.astype(str))==set(CHARTS),'Unexpected chart coverage')
    need(not pred.duplicated(['target_id','chart']).any(),'Duplicated chart predictions')
    need(set(pred.target_id)==set(ref.target_id),'Atlas/reference mismatch')
    need(set(('Mach','alpha','cr','ci'))<=set(ref.columns),'Missing reference values')
    for col in ('Mach','alpha','cr','ci'):
        join=pred.merge(ref[['target_id',col]],on='target_id',suffixes=('_predtable','_reftable'),validate='many_to_one')
        need(np.allclose(join[f'{col}_predtable'],join[f'{col}_reftable'],atol=5e-9,rtol=0),
             'Reference/chart values mismatch in '+col)
    trainer=base/'code/scripts/pinn_supersonic/train_global_supersonic_kappa_q_logamp_continuousM.py'
    classical=root/'experiments/baseline/campaign/p3_branch_modal_qual_v1/scripts/kh_sup_p3_branch_modal_qual_v1.py'
    need(trainer.is_file(),'Missing pinned Stage4 trainer '+str(trainer))
    need(classical.is_file(),'Missing P3 classical modal solver '+str(classical))
    need((a.c00/'runs/TARGETED23/best_joint_checkpoint.pt').is_file(),'C00 TARGETED23 missing')
    need((a.c01/'runs/REDIST20/best_joint_checkpoint.pt').is_file(),'C01 REDIST20 missing')
    return pred,ref,cp,rp,trainer,classical


def resolve_science_paths(root, base):
    """Locate the actual classical campaign import root, not a guessed PYTHONPATH.

    Validation must occur before submission. Supports historical p1/code tree and
    alternate layouts, but refuses multiple ambiguous copies.
    """
    campaign=root/'experiments/baseline/campaign'
    p1=campaign/'p1_calibration_v1'
    v5=campaign/'p1_robust_reaudit_v5'
    p3=campaign/'p3_branch_modal_qual_v1'
    for label,p in [('P1',p1),('V5',v5),('P3',p3)]:
        need(p.is_dir(),f'Missing {label} classical campaign: {p}')
    filename='run_dense_supersonic_campaign.py'
    matches=[]
    for tree in (p1,v5,p3):
        for p in tree.rglob(filename):
            if p.parent.name=='evaluation' and p.parent.parent.name=='scripts':
                matches.append(p.resolve())
    need(matches, 'Cannot locate scripts/evaluation/'+filename+
         ' under p1_calibration_v1 / p1_robust_reaudit_v5 / p3_branch_modal_qual_v1')
    favored=[p for p in matches if p.is_relative_to(p1)]
    if len(favored)==1: chosen=favored[0]
    else:
        need(len(matches)==1, 'Ambiguous classical campaign modules: '+str(matches))
        chosen=matches[0]
    pyroot=chosen.parent.parent.parent
    need((pyroot/'scripts/evaluation'/filename).is_file(),
         'Internal error deriving scripts import root')
    # Dynamic imports can use modules from P1, V5, P3 and from frozen PINN code.
    python_roots=[]
    for x in (pyroot, p1/'code',p1, v5/'code',v5, p3/'code',p3, base/'code'):
        if x.is_dir() and x.resolve() not in python_roots:
            python_roots.append(x.resolve())
    return dict(p1=p1,v5=v5,p3=p3,chosen=chosen,pyroot=pyroot,python_roots=python_roots)


def configure_python_imports(paths):
    # 'scripts' is sometimes an implicit namespace from the frozen PINN package.
    # If already imported, explicitly extend its package search path.
    for d in reversed(paths['python_roots']):
        s=str(d)
        if s not in sys.path: sys.path.insert(0,s)
    if 'scripts' in sys.modules:
        pkg=sys.modules['scripts']
        if hasattr(pkg,'__path__'):
            for d in paths['python_roots']:
                sub=d/'scripts'
                if sub.is_dir() and str(sub) not in pkg.__path__:
                    pkg.__path__.append(str(sub))
    import importlib
    importlib.invalidate_caches()


def load_science(root, classical, base):
    paths=resolve_science_paths(root,base)
    configure_python_imports(paths)
    # Verify the exact import that failed in pilot 1963085.
    import importlib.util
    try:
        found=importlib.util.find_spec('scripts.evaluation.run_dense_supersonic_campaign')
    except (ImportError, ModuleNotFoundError, AttributeError, ValueError) as e:
        raise RuntimeError('Python cannot resolve classical module despite files being present; '
                           f'pyroot={paths["pyroot"]}: {e}') from e
    need(found is not None and found.origin is not None,
         'Classical campaign import unresolved: scripts.evaluation.run_dense_supersonic_campaign; '
         'verified Python root: '+str(paths['pyroot']))
    print('P1_CAMPAIGN_MODULE:', paths['chosen'],flush=True)
    print('P1_CAMPAIGN_IMPORT_ORIGIN:',found.origin,flush=True)
    need(Path(found.origin).resolve()==paths['chosen'],
         'Wrong classical module imported (package collision): '+str(found.origin))
    helper=load_py(classical,'s4ab_ref2000_modal_p3_readonly_v2')
    config,classic,audit,modal,settings=helper.load_science(paths['p1'],paths['v5'])
    prodpath=paths['p1']/'code/configs/production/classical/dense_supersonic_campaign_config.json'
    need(prodpath.is_file(),'Missing P1 production config '+str(prodpath))
    prod=json.loads(prodpath.read_text())
    ids={s['id'] for s in config['modal_settings']}
    need({'modal_nominal','modal_strict'}<=ids,'Missing nominal/strict modal settings')
    return config, audit, modal, prod


def classical_mode(row, science):
    """Compute modal field at frozen cr,ci, with original strict comparisons."""
    config,audit,modal,prod=science
    M=float(row['Mach']); alpha=float(row['alpha'])
    fields={}; metrics={}
    for setting in config['modal_settings']:
        if setting['id'] not in ('modal_nominal','modal_strict'): continue
        cfg=dict(prod);cfg.update(setting)
        arr,met=modal.reconstruct_mode(
            row=pd.Series({'alpha':alpha,'cr':float(row['cr']),'ci':float(row['ci']),'matching_y':1.0}),
            Mach=M,config=cfg)
        status={key:float(met[key]) for key in
                ('gamma_mismatch_at_match','mu_left','mu_right','left_far_amplitude','right_far_amplitude')}
        need(all(np.isfinite(v) for v in status.values()),'Classical modal metrics nonfinite')
        need(status['gamma_mismatch_at_match']<1e-6,'Classical modal mismatch >=1e-6')
        need(min(status['mu_left'],status['mu_right'])>0,'Classical modal tail exponent invalid')
        need(max(status['left_far_amplitude'],status['right_far_amplitude'])<1e-5,
             'Classical modal far-field amplitude invalid')
        fields[setting['id']]=arr;metrics[setting['id']]=status
    need(set(fields)=={'modal_nominal','modal_strict'},'Classical nominal/strict reconstruction missing')
    comparison=audit.modal_errors(fields,config)
    candidate=[x for x in comparison if x.get('modal_setting')=='modal_nominal']
    need(len(candidate)==1,'Unable to verify nominal versus strict classical modes')
    discrepancy=float(candidate[0]['p_rel_l2_core'])
    need(np.isfinite(discrepancy) and discrepancy<1e-3,
         f'Classical nominal/strict pressure mismatch = {discrepancy}')
    arr=fields['modal_strict']
    def col(name):
        return np.asarray(arr[name]).reshape(-1) if name in arr else None
    y=col('y');p=col('p')
    if p is None:
        re,im=col('p_real'),col('p_imag')
        need(re is not None and im is not None,'Classical strict mode missing complex pressure')
        p=np.asarray(re,float)+1j*np.asarray(im,float)
    p=np.asarray(p,complex)
    need(y is not None and len(y)==len(p),'Invalid strict mode grid')
    need(np.isfinite(y).all() and np.isfinite(p.real).all() and np.isfinite(p.imag).all(),
         'Nonfinite strict classical pressure')
    return np.asarray(y,float),p,discrepancy


def modal_error(model,cfg,M,alpha,y_ref,p_ref):
    """Replicate frozen N76 PINN pressure reconstruction / complex alignment."""
    import torch
    from scipy.integrate import cumulative_trapezoid
    finite=np.isfinite(y_ref)&np.isfinite(p_ref.real)&np.isfinite(p_ref.imag)
    y=y_ref[finite];p=p_ref[finite]
    order=np.argsort(y); y=y[order];p=p[order]
    keep=np.abs(y)<=20.0;y=y[keep];p=p[keep]
    need(len(y)>=50,'Reference mode has <50 core grid points')
    if len(y)>1201:
        idx=np.unique(np.linspace(0,len(y)-1,1201).round().astype(int))
        y=y[idx];p=p[idx]
    mapping=float(cfg['model']['mapping_scale']);ximax=float(cfg['model']['xi_max'])
    xi=np.zeros_like(y)
    nz=~np.isclose(y,0.0)
    xi[nz]=2*y[nz]/(mapping+np.sqrt(mapping*mapping+4*y[nz]**2))
    valid=np.abs(xi)<=ximax
    y=y[valid];p=p[valid];xi=xi[valid]
    need(len(y)>=50,'Reference mode falls outside PINN xi range')
    dtype=next(model.parameters()).dtype
    to_t=lambda a:torch.as_tensor(a,dtype=dtype).reshape(-1,1)
    with torch.inference_mode():
        out=model(to_t(xi),to_t(np.full(len(y),alpha)),to_t(np.full(len(y),M)))
    need(out.ndim==2 and out.shape[1]>=3,'PINN modal output not [kappa,q,log_amp]')
    vals=out.detach().cpu().numpy().astype(float)
    need(np.isfinite(vals).all(),'Nonfinite modal PINN output')
    q=vals[:,1]
    phase=cumulative_trapezoid(q,y,initial=0.)
    phase-=np.interp(0.,y,phase)
    pred=np.exp(np.clip(vals[:,2],-80.,80.))*np.exp(1j*phase)
    den=np.vdot(pred,pred)
    need(abs(den)>1e-30,'Degenerate predicted mode')
    beta=np.vdot(pred,p)/den
    aligned=beta*pred
    normal=np.linalg.norm(p)
    need(normal>1e-14,'Degenerate classical mode')
    relative=float(np.linalg.norm(aligned-p)/normal)
    overlap=float(abs(np.vdot(aligned,p))/(np.linalg.norm(aligned)*normal))
    need(np.isfinite(relative) and np.isfinite(overlap),'Nonfinite modal error')
    return 100.*relative, overlap


def model_info(a,chart,kind):
    base=a.base
    if chart=='C00' and kind=='target': return a.c00/'runs/TARGETED23/best_joint_checkpoint.pt'
    if chart=='C01' and kind=='redist': return a.c01/'runs/REDIST20/best_joint_checkpoint.pt'
    if chart in TUNED:
        return base/f'runs/{TUNED[chart]}/final_checkpoint.pt'
    return base/f'reference_runs/{chart}/final_checkpoint.pt'


def route_kind(chart,M,alpha):
    if chart=='C00':
        targeted=((1.0<=M<1.0125) or
                  (1.0625<=M<1.0875 and alpha>=.094) or
                  (1.0875<=M<1.1375))
        if targeted: return 'target'
    if chart=='C01' and 1.0125<=M<1.0375: return 'redist'
    return 'base'


def load_model(a,trainer,chart,kind,cache):
    import torch
    key=(chart,kind)
    if key in cache: return cache[key]
    p=model_info(a,chart,kind)
    need(p.is_file(),'Missing chart checkpoint '+str(p))
    ckpt=torch.load(p,map_location='cpu',weights_only=False)
    need(isinstance(ckpt,dict) and isinstance(ckpt.get('config'),dict)
         and 'model_state_dict' in ckpt,'Unexpected checkpoint structure '+str(p))
    cfg=ckpt['config']
    model=trainer.build_model(cfg).cpu().eval()
    model.load_state_dict(ckpt['model_state_dict'],strict=True)
    cache[key]=(model,cfg)
    return cache[key]


def predict_spectrum(model,M,alpha):
    import torch
    dt=next(model.parameters()).dtype
    a=torch.tensor([[alpha]],dtype=dt)
    m=torch.tensor([[M]],dtype=dt)
    with torch.inference_mode(): c_r,c_i=model.get_spectrum(a,m)
    return float(c_r.item()),float(c_i.item())


def evaluate_chunk(a,mode='worker'):
    import torch
    torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK','2')))
    pred,ref,_,_,_,classical=validate_files(a)
    sys.path.insert(0,str(a.base/'code'))
    trainer=load_py(a.base/'code/scripts/pinn_supersonic/train_global_supersonic_kappa_q_logamp_continuousM.py',
                    's4ab_ref2000_atlas_trainer')
    science=load_science(a.root,classical,a.base)
    refs=ref.sort_values('target_id').reset_index(drop=True)
    if mode=='pilot':
        # Run several distinct regions using the true classical+PINN modal reconstruction.
        indices=sorted({0,15,100,195,500,1000,1500,1999})
    else:
        start=a.index*a.chunk_size
        indices=range(start,min(len(refs),start+a.chunk_size))
        need(start<len(refs),'Chunk index exceeds 2000')
    byid={int(k):g for k,g in pred.groupby('target_id',sort=False)}
    model_cache={}
    all_rows=[]
    for j in indices:
        row=refs.iloc[j]
        tid=int(row['target_id']);M=float(row['Mach']);alpha=float(row['alpha'])
        try:
            y,p,strict_delta=classical_mode(row,science)
            refstatus='CERTIFIED_NOMINAL_STRICT'
            failreason=''
        except Exception as exc:
            y=p=None;strict_delta=float('nan')
            refstatus='MODAL_REFERENCE_NOT_CERTIFIED'
            failreason=f'{type(exc).__name__}: {exc}'[:450]
        for chartrow in byid[tid].itertuples(index=False):
            chart=str(chartrow.chart)
            kind=route_kind(chart,M,alpha)
            try:
                model,cfg=load_model(a,trainer,chart,kind,model_cache)
                cr,ci=predict_spectrum(model,M,alpha)
                # Guard: frozen chart spectrum must reproduce the archived REF2000 baseline.
                if kind=='base':
                    tol=max(abs(cr-float(chartrow.cr_pred)),abs(ci-float(chartrow.ci_pred)))
                    need(tol<1e-4,f'Frozen checkpoint/REF2000 mismatch {chart}: {tol}')
                er=100*abs(cr-float(row['cr']))/CR_RANGE
                ei=100*abs(ci-float(row['ci']))/CI_RANGE
                if y is None:
                    em=float('nan');overlap=float('nan')
                else:
                    em,overlap=modal_error(model,cfg,M,alpha,y,p)
                status=('EVALUATED' if y is not None else refstatus)
                error=failreason
            except Exception as exc:
                cr=ci=er=ei=em=overlap=float('nan')
                status='EVALUATION_ERROR';error=f'{type(exc).__name__}: {exc}'[:450]
            all_rows.append(dict(target_id=tid,Mach=M,alpha=alpha,chart=chart,
                checkpoint_kind=kind,cr_pred=cr,ci_pred=ci,
                cr_abs_pct=er,ci_abs_pct=ei,modal_rel_l2_pct=em,
                modal_overlap=overlap,nominal_strict_rel_l2=strict_delta,
                reference_status=refstatus,status=status,error=error,
                joint_pass=bool(status=='EVALUATED' and er<5 and ei<5 and em<7)))
        if (j+1)%10==0:print('PROGRESS', j+1,'/',len(refs),'target',tid,flush=True)
    out=pd.DataFrame(all_rows)
    if mode=='pilot':
        print('PILOT_CHART_ROWS:',len(out),'MODE_EVALUATED:',int(out.status.eq('EVALUATED').sum()))
        print(out.groupby('status').size().to_string())
        for r in out.loc[~out.status.eq('EVALUATED'),['target_id','status','error']].drop_duplicates().itertuples(index=False):
            print('PILOT_ERROR',r)
        need(out.status.eq('EVALUATED').all(),'Pilot modal evaluation failed: full run blocked')
        a.out.mkdir(parents=True,exist_ok=True)
        marker=a.out/'00_PILOT_SUCCESS.json'
        need(not marker.exists(),'Pilot success marker already exists; use a new V2 run')
        marker.write_text(json.dumps({'status':'JOINT_PILOT_PASS','n_evaluated_chart_rows':len(out),
                                      'n_pilot_points':len(indices)},indent=2)+'\n')
        print('JOINT_PILOT_PASS: all pilot references/modes and model checks usable')
        return
    a.out.mkdir(parents=True,exist_ok=True)
    target=a.out/f'chunk_{a.index:03d}.csv'
    need(not target.exists(),'Existing chunk output - do not overwrite: '+str(target))
    tmp=a.out/f'.chunk_{a.index:03d}.{os.getpid()}.tmp'
    out.to_csv(tmp,index=False)
    os.replace(tmp,target)
    print('CHUNK_WRITTEN:',target,'rows',len(out))
    print('STATUS_COUNTS:',out.groupby('status').size().to_dict())


def report(a):
    pred,ref,_,_,_,_=validate_files(a)
    n=(len(ref)+a.chunk_size-1)//a.chunk_size
    paths=[a.out/f'chunk_{k:03d}.csv' for k in range(n)]
    missing=[p.name for p in paths if not p.is_file()]
    need(not missing,f'Missing {len(missing)} chunk outputs: {missing[:12]}')
    all_rows=pd.concat([pd.read_csv(p) for p in paths],ignore_index=True)
    need(len(all_rows)==len(pred)==3387,'Expected 3387 evaluations')
    need(not all_rows.duplicated(['target_id','chart']).any(),'Duplicated chart evaluations')
    need(set(zip(all_rows.target_id.astype(int),all_rows.chart))==
         set(zip(pred.target_id.astype(int),pred.chart)),'Wrong REF2000 chart coverage')
    all_rows['joint_pass']=all_rows['joint_pass'].astype(str).str.lower().eq('true')
    all_rows['spectral_pass']=(all_rows.cr_abs_pct<5)&(all_rows.ci_abs_pct<5)
    all_rows['modal_pass']=all_rows.modal_rel_l2_pct<7
    clean=all_rows.status.eq('EVALUATED')
    n_bad_targets=int(all_rows.loc[~clean,'target_id'].nunique())
    bypoint=all_rows.groupby('target_id')
    any_joint=bypoint.joint_pass.any()
    any_spec=bypoint.spectral_pass.any()
    any_mod=bypoint.modal_pass.any()
    joint=int(any_joint.sum());spectral=int(any_spec.sum());modal=int(any_mod.sum())
    need(spectral==1961,'Spectral-only result changed; expected 1961/2000')
    # Transparent oracle representative: MINIMUM maximum normalized threshold ratio,
    # which requires knowledge of the true reference and is NOT deployable.
    all_rows['score']=np.maximum.reduce([
        all_rows.cr_abs_pct.to_numpy(float)/5,
        all_rows.ci_abs_pct.to_numpy(float)/5,
        all_rows.modal_rel_l2_pct.to_numpy(float)/7])
    all_rows.loc[~clean,'score']=float('inf')
    selected=(all_rows.sort_values(['target_id','score','chart'],kind='stable')
              .drop_duplicates('target_id').sort_values('target_id'))
    need(len(selected)==2000,'Missing target in oracle selection')
    passed=selected.loc[selected.joint_pass]
    metrics={}
    for name,frame in [('all_2000_oracle_selected',selected),('joint_passing_only',passed)]:
        metrics[name]={}
        for label,column,mean_thr,max_thr in [
            ('cr','cr_abs_pct',2,5),('ci','ci_abs_pct',2,5),('modal','modal_rel_l2_pct',5,7)]:
            x=frame[column].to_numpy(float)
            good=np.isfinite(x)
            metrics[name][label]={'mean_pct':float(np.mean(x)) if good.all() and len(x) else None,
                                  'max_pct':float(np.max(x)) if good.all() and len(x) else None,
                                  'n_finite':int(good.sum()),'n':len(x),
                                  'mean_threshold_pct':mean_thr,'max_threshold_pct':max_thr}
    avg=metrics['all_2000_oracle_selected']
    means_pass=(avg['cr']['mean_pct'] is not None and avg['cr']['mean_pct']<2 and
                avg['ci']['mean_pct'] is not None and avg['ci']['mean_pct']<2 and
                avg['modal']['mean_pct'] is not None and avg['modal']['mean_pct']<5)
    result={'status':'COMPLETE' if n_bad_targets==0 else 'INCOMPLETE_MODAL_EVALUATION',
        'n_ref':2000,'n_chart_predictions':3387,
        'n_joint_oracle_pass':joint,'joint_oracle_coverage_pct':100*joint/2000,
        'n_spectral_oracle_pass':spectral,'n_modal_oracle_pass':modal,
        'n_reference_or_inference_unverified_targets':n_bad_targets,
        'n_spectral_only':int((any_spec&~any_mod).sum()),
        'n_modal_only':int((any_mod&~any_spec).sum()),
        'n_both_exist_but_not_same_chart':int((any_spec&any_mod&~any_joint).sum()),
        'n_neither':int((~any_spec&~any_mod).sum()),
        'strict_99_joint_pointwise':bool(joint>=1980 and n_bad_targets==0),
        'mean_constraints_all_2000':bool(means_pass),
        'joint_goal_pass':bool(joint>=1980 and means_pass and n_bad_targets==0),
        'metrics':metrics,
        'thresholds_strict':{'cr_mean_pct':2,'ci_mean_pct':2,'modal_mean_pct':5,
                             'cr_max_pct':5,'ci_max_pct':5,'modal_max_pct':7,
                             'joint_target_count':1980},
        'note':'Oracle across charts; gates C00/C01 chosen from REF2000 diagnostics. No independent validation.',
        'interpretation':'Maxima on 99% accepted subset differ from maxima across all 2000 (including failures).'}
    a.out.mkdir(parents=True,exist_ok=True)
    for filename in ('03_JOINT_REPORT.json','01_ALL_CHART_JOINT_METRICS.csv','02_JOINT_ORACLE_SELECTED.csv','04_JOINT_FAILURES.csv','05_BY_MACH.csv'):
        need(not (a.out/filename).exists(),'Report exists; no overwrite: '+filename)
    (a.out/'03_JOINT_REPORT.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    all_rows.to_csv(a.out/'01_ALL_CHART_JOINT_METRICS.csv',index=False)
    selected.to_csv(a.out/'02_JOINT_ORACLE_SELECTED.csv',index=False)
    selected.loc[~selected.joint_pass].to_csv(a.out/'04_JOINT_FAILURES.csv',index=False)
    bymach=(selected.groupby('Mach',dropna=False)
            .agg(n=('target_id','size'),n_joint_pass=('joint_pass','sum'),
                 mean_cr_pct=('cr_abs_pct','mean'),mean_ci_pct=('ci_abs_pct','mean'),
                 mean_modal_pct=('modal_rel_l2_pct','mean')))
    bymach.to_csv(a.out/'05_BY_MACH.csv')
    print('S4AB_REF2000_JOINT_REPORT')
    print(json.dumps(result,indent=2))
    print('OUTPUT:',a.out)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('preflight','pilot','worker','report'))
    for key in ('root','base','c00','c01','diag','out'):
        parser.add_argument('--'+key,required=True,type=Path)
    parser.add_argument('--index',type=int,default=0)
    parser.add_argument('--chunk-size',type=int,default=50)
    a=parser.parse_args()
    for key in ('root','base','c00','c01','diag','out'):
        setattr(a,key,getattr(a,key).expanduser().resolve())
    need(a.chunk_size>0,'Chunk size must be positive')
    if a.stage=='preflight':
        pred,ref,cp,rp,trainer,classic=validate_files(a)
        print('PREFLIGHT_INPUTS_OK: REF2000=2000; chart predictions=3387; 14 charts')
        print('REF2000_SHA256:',sha(rp))
        print('FROZEN_CHARTS_SHA256:',sha(cp))
        print('TRAINER_SHA256:',sha(trainer))
        print('CLASSICAL_MODAL_SOURCE_SHA256:',sha(classic))
        print('CHUNK_COUNT:',(len(ref)+a.chunk_size-1)//a.chunk_size)
        print('NO_FILES_MODIFIED')
    elif a.stage in ('worker','pilot'):
        evaluate_chunk(a,mode=a.stage)
    else:report(a)


if __name__=='__main__':main()

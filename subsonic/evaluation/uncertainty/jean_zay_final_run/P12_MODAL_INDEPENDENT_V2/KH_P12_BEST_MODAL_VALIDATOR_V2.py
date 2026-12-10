#!/usr/bin/env python3
"""Independent modal validator for frozen P1/P2 fixed-Mach Riccati PINNs.

RUN MODES:
  preflight: checks only (no SciPy integration / output mutation).
  pilot: checks terminal-checkpoint gamma metrics against frozen P2 audit.
  full: independent modal evaluation of 5 P1 and 10 P2 selected best checkpoints.

NOT an exact historical trainer restoration. Pressure errors from gamma integration
are independent metrics and are NOT labelled historical P2_FINAL_modal_points.p_rel.
All outputs must be in SCRATCH and files are created exclusively, never overwritten.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
import sys
from pathlib import Path
import numpy as np

SEEDS=(1234,2345,3456,4567,5678)
AUDIT_ALPHAS=np.linspace(0.1,0.8,11)
GRID_N=801
XI_MAX=0.95
CI_P1_REF=0.2673259130218137 # cross-checked against five historical P1 classical-audit rows


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def csvrows(path):
    if not path.is_file(): raise FileNotFoundError(path)
    with path.open(newline='',encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def write_csv_new(path,rows):
    assert rows, f'No rows for {path}'
    keys=list(rows[0])
    with path.open('x',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def json_new(path,obj):
    with path.open('x',encoding='utf-8') as f:
        json.dump(obj,f,indent=2,ensure_ascii=False,allow_nan=False)
        f.write('\n')


def ref_ci_p2(rows,alpha):
    choices=[]
    for r in rows:
        if abs(float(r['alpha'])-alpha)<2.e-6:
            ci=float(r['ci_ref'])
            if math.isfinite(ci): choices.append(ci)
    if not choices:
        raise RuntimeError(f'Missing frozen classical ci_ref for P2 alpha={alpha:.12g}')
    if max(choices)-min(choices)>1.e-9:
        raise RuntimeError(f'Inconsistent frozen P2 ci_ref at alpha={alpha:.12g}: {min(choices)}, {max(choices)}')
    return choices[0]


def historical_row(rows,variant,seed,alpha):
    candidates=[r for r in rows if r['variant']==variant and int(r['seed'])==seed
                and abs(float(r['alpha'])-alpha)<2e-6]
    if len(candidates)!=1: raise RuntimeError(f'Historical row cardinality {variant} s{seed} a{alpha}: {len(candidates)}')
    return candidates[0]


def import_named_source(name,path):
    spec=importlib.util.spec_from_file_location(name,str(path))
    if not spec or not spec.loader: raise RuntimeError(f'Cannot import {path}')
    module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module
    spec.loader.exec_module(module)
    return module


def setup(w,scratch):
    import torch
    import pandas as pd
    # Both sources were used successfully in KH_SUBSONIC_FINAL_VALIDATION_V1.py's best mode.
    candidates=sorted(scratch.glob('P12_ALPHA_NORMALIZATION_V2_*/reconstruction_v2/kh_subsonic_pinn.py'))
    if len(candidates)!=1:
        raise RuntimeError(f'Need exactly one normalized-alpha V2 reconstruction; found {len(candidates)}: {candidates}')
    model_file=candidates[0]
    models=import_named_source('kh_subsonic_pinn',model_file)
    residual_path=w/'KH_SUBSONIC_P12_VALIDATION/V1/package/KH_SUBSONIC_PUBLICATION_V1/reconstruction/P12_PINN_TRAINER_V1/adapters/certified_residual.py'
    if not residual_path.is_file(): raise FileNotFoundError(residual_path)
    # Load from original certified adapter module, not an assumed hard-coded y(xi) map.
    adaproot=residual_path.parent.parent
    if str(adaproot) not in sys.path: sys.path.insert(0,str(adaproot))
    from adapters.certified_residual import xi_to_y
    solver_path=w/'These_PINN_KH_RT/classical_solver/subsonic/mstab17_subsonic_solver.py'
    if not solver_path.is_file(): raise FileNotFoundError(solver_path)
    solver=import_named_source('kh_subsonic_classical_solver_v1',solver_path)
    assert hasattr(solver,'Mstab17SubsonicSolver')
    p2root=w/'These_PINN_KH_RT/Part_I/experiments/article_redesign/P2_fixed_mach_alpha_sweep'
    p1root=w/'These_PINN_KH_RT/Part_I/experiments/article_redesign/P1_single_point_physics_only'
    frozen=w/'KH_SUBSONIC_P12_VALIDATION/V1/package/KH_SUBSONIC_PUBLICATION_V1/experiments/P2_fixed_M_alpha_sweep/frozen_campaign/analysis'
    spect=csvrows(frozen/'P2_FINAL_spectral_points.csv')
    legacy_gamma=csvrows(frozen/'P2_FINAL_gamma_points.csv')
    legacy_modal=csvrows(frozen/'P2_FINAL_modal_points.csv')
    audit_p1=csvrows(p1root/'analysis/p1_eigenpair_audit_10k_all_seeds.csv')
    refs_p1=[float(r['ci_ref']) for r in audit_p1]
    if len(refs_p1)!=5 or max(abs(v-CI_P1_REF) for v in refs_p1)>1e-10:
        raise RuntimeError('Frozen P1 classical reference is not fivefold consistent')
    # Validate P2 data source cardinalities; no fallback to fabricated references.
    for a in AUDIT_ALPHAS:
        ref_ci_p2(spect,float(a))
    manifest=scratch/'KH_SUB_FINAL_V1_wBqD1X9g/p12_best/P12_BEST_CHECKPOINT_MANIFEST.csv'
    best_manifest=csvrows(manifest)
    if len(best_manifest)!=15: raise RuntimeError(f'Best checkpoint manifest has {len(best_manifest)} not 15 models')
    return {'torch':torch,'pd':pd,'models':models,'xi_to_y':xi_to_y,'solver':solver.Mstab17SubsonicSolver,
            'p1root':p1root,'p2root':p2root,'legacy_gamma':legacy_gamma,'legacy_modal':legacy_modal,
            'spect':spect,'manifest':best_manifest,'model_file':model_file,'residual_path':residual_path,'solver_path':solver_path,
            'frozen_dir':frozen}


def run_folder(ctx,project,variant,seed):
    if project=='P1': return ctx['p1root']/f'runs_20k/seed_{seed}'
    return ctx['p2root']/f'runs/{variant}/seed_{seed}'


def load_network(ctx,project,variant,seed,checkpoint_type):
    key=(project,variant,seed,checkpoint_type)
    if key in ctx.setdefault('net_cache',{}): return ctx['net_cache'][key]
    folder=run_folder(ctx,project,variant,seed)
    cfg=ctx['pd'].read_csv(folder/'config.csv').iloc[0]
    if abs(float(cfg['mach'])-0.5)>1e-12: raise ValueError('Unexpected Mach')
    model=ctx['models'].build_fixed_mach_model_from_config(cfg)
    ck=folder/('model_best.pt' if checkpoint_type=='best' else 'checkpoint_epoch_20000.pt')
    if not ck.is_file():raise FileNotFoundError(ck)
    state=ctx['torch'].load(ck,map_location='cpu',weights_only=True)
    if isinstance(state,dict) and 'model_state_dict' in state: state=state['model_state_dict']
    model.load_state_dict(state,strict=True)
    model.eval()
    if str(getattr(model,'mode_representation',None))!='riccati': raise ValueError('Not a Riccati checkpoint')
    if checkpoint_type=='best':
        matches=[r for r in ctx['manifest'] if r['project']==project and r['variant']==variant and int(r['seed'])==seed]
        if len(matches)!=1 or sha(ck)!=matches[0]['checkpoint_sha256']:
            raise RuntimeError(f'Best checkpoint digest mismatch: {ck}')
    ctx['net_cache'][key]=(model,ck)
    return model, ck


def interpolate(x,xs,zs):
    return np.interp(x,xs,np.real(zs))+1j*np.interp(x,xs,np.imag(zs))


def classical_trajectories(ctx,alpha,ci_ref):
    obj=ctx['solver'](alpha=float(alpha),Mach=0.5)
    left,right,lim=obj.get_trajectories(float(ci_ref),ln_p_start_right=-5.)
    if not left.success or not right.success:
        raise RuntimeError(f'Classical trajectories unsuccessful alpha={alpha}')
    yl=np.asarray(left.t,dtype=float)
    yr=np.asarray(right.t,dtype=float)[::-1]
    gl=np.asarray(left.y[0]+1j*left.y[1],dtype=np.complex128)
    gr=np.asarray(right.y[0]+1j*right.y[1],dtype=np.complex128)[::-1]
    ll=np.asarray(left.y[2]+1j*left.y[3],dtype=np.complex128)
    lr=np.asarray(right.y[2]+1j*right.y[3],dtype=np.complex128)[::-1]
    if not (np.all(np.diff(yl)>0) and np.all(np.diff(yr)>0)):
        raise RuntimeError('Classical solver trajectories not monotonic after branch reversal')
    return yl,yr,gl,gr,ll,lr,float(lim)


def classical_profile(trajectories,y):
    yl,yr,gl,gr,ll,lr,lim=trajectories
    if y.min()<yl.min() or y.max()>yr.max():
        raise RuntimeError(f'Insufficient reference domain {y.min()} {y.max()} vs [{yl.min()},{yr.max()}]')
    neg=y<=0
    pos=~neg
    gamma=np.empty_like(y,dtype=np.complex128)
    gamma[neg]=interpolate(y[neg],yl,gl)
    gamma[pos]=interpolate(y[pos],yr,gr)
    logp=np.empty_like(y,dtype=np.complex128)
    c0l=interpolate(np.asarray([0.]),yl,ll)[0]
    c0r=interpolate(np.asarray([0.]),yr,lr)[0]
    logp[neg]=interpolate(y[neg],yl,ll)-c0l
    logp[pos]=interpolate(y[pos],yr,lr)-c0r
    p=np.exp(logp)
    jump=abs(interpolate(np.asarray([0.]),yl,gl)[0]-interpolate(np.asarray([0.]),yr,gr)[0])
    if not (np.isfinite(gamma).all() and np.isfinite(p).all()):
        raise FloatingPointError('Non-finite classical profile')
    return gamma,p,{'y_limit':float(lim),'gamma_join_abs':float(jump)}


def pred_profile(ctx,model,alpha):
    torch=ctx['torch']
    xi=np.linspace(-XI_MAX,XI_MAX,GRID_N,dtype=np.float32)
    xt=torch.from_numpy(xi.reshape(-1,1))
    aa=torch.full_like(xt,float(alpha))
    with torch.no_grad():
        zz=model(xt,aa).detach().cpu().numpy()
        y=ctx['xi_to_y'](xt,model.get_mapping_scale()).detach().cpu().numpy().reshape(-1)
        ci=float(model.get_ci(torch.tensor([[float(alpha)]],dtype=torch.float32)).item())
    if zz.shape!=(GRID_N,2): raise ValueError(f'Unexpected Riccati output {zz.shape}')
    gamma=zz[:,0].astype(np.float64)+1j*zz[:,1].astype(np.float64)
    if not np.isfinite(gamma).all() or not np.isfinite(y).all() or not np.all(np.diff(y)>0):
        raise FloatingPointError('Invalid predicted mode/physical grid')
    return xi,y,gamma,ci


def mode_from_gamma(y,gamma):
    # Complex pressure with gauge p(0)=1 from Riccati gamma = p_y/p.
    from scipy.integrate import cumulative_trapezoid
    logp=cumulative_trapezoid(gamma,y,initial=0.0)
    at0=interpolate(np.asarray([0.]),y,logp)[0]
    p=np.exp(logp-at0)
    if not np.isfinite(p).all():
        raise FloatingPointError('Predicted pressure overflow/NaN; cannot certify')
    return p


def rel_l2(x,y):
    d=np.linalg.norm(x-y)
    n=np.linalg.norm(y)
    if not np.isfinite(d) or not np.isfinite(n) or n<=0:
        raise FloatingPointError('Invalid L2 denominator')
    return float(d/n)


def metrics(y,gp,gr,pp,pr):
    core=np.abs(pr)>=0.15*np.max(np.abs(pr))
    if core.sum()<5:raise RuntimeError('Core mask insufficient')
    factor=np.vdot(pp,pr)/np.vdot(pp,pp)
    scaled=factor*pp
    return {'gamma_rel_l2_full':rel_l2(gp,gr),
            'gamma_rel_l2_core':rel_l2(gp[core],gr[core]),
            'kappa_rel_l2_core':rel_l2(np.real(gp[core]),np.real(gr[core])),
            'q_rel_l2_core':rel_l2(np.imag(gp[core]),np.imag(gr[core])),
            'p_rel_l2_complex_optimal_gauge':rel_l2(scaled,pr),
            'p_rel_l2_center_gauge':rel_l2(pp,pr),
            'p_envelope_rel_l2_optimal_gauge':rel_l2(np.abs(scaled),np.abs(pr)),
            'n_full':len(y),'n_core':int(core.sum()),
            'reference_max_abs_p':float(np.max(np.abs(pr)))}


def evaluate(ctx,project,variant,seed,alpha,typ,cache):
    model, ck=load_network(ctx,project,variant,seed,typ)
    xi,y,gamma_pred,ci_pred=pred_profile(ctx,model,alpha)
    ci_ref=CI_P1_REF if project=='P1' else ref_ci_p2(ctx['spect'],alpha)
    key=round(float(alpha),10)
    if key not in cache: cache[key]=classical_trajectories(ctx,alpha,ci_ref)
    # Historical gamma audit compares on the overlap only: never extrapolate
    # the classical solution outside its finite asymptotic integration box.
    yl,yr,*_=cache[key]
    original_y_min,original_y_max=float(y.min()),float(y.max())
    overlap=(y>=float(yl[0])) & (y<=float(yr[-1]))
    n_overlap=int(np.count_nonzero(overlap))
    if n_overlap<100 or not (np.any(y[overlap]<0) and np.any(y[overlap]>0)):
        raise RuntimeError(f'Insufficient physically shared grid alpha={alpha}: '
                           f'{n_overlap}/{len(y)} nodes, classical box '
                           f'[{yl[0]},{yr[-1]}], PINN [{original_y_min},{original_y_max}]')
    y=y[overlap]
    gamma_pred=gamma_pred[overlap]
    gamma_ref,p_ref,meta=classical_profile(cache[key],y)
    p_pred=mode_from_gamma(y,gamma_pred)
    meta.update({'n_pinn_grid_total':GRID_N,'n_common_domain':n_overlap,
                 'pinn_y_min':original_y_min,'pinn_y_max':original_y_max,
                 'common_y_min':float(y.min()),'common_y_max':float(y.max()),
                 'common_domain_fraction':n_overlap/GRID_N})
    metr=metrics(y,gamma_pred,gamma_ref,p_pred,p_ref)
    digest_cache=ctx.setdefault('checkpoint_sha_cache',{})
    if ck not in digest_cache: digest_cache[ck]=sha(ck)
    result={'project':project,'variant':variant,'seed':seed,'checkpoint':typ,'alpha':float(alpha),
            'ci_pred':ci_pred,'ci_ref':ci_ref,'ci_abs_error':abs(ci_pred-ci_ref),
            'source_checkpoint':str(ck),'checkpoint_sha256':digest_cache[ck],'method':'INDEPENDENT_GAMMA_INTEGRATION_V2_OVERLAP',
            'mapping':'CERTIFIED_XI_TO_Y','gamma_classical_source':'MSTAB17_AVAILABLE_SOLVER',
            'pressure_gauge':'P_AT_Y0_EQ_1_THEN_OPTIMAL_COMPLEX_SCALAR','legacy_p_rel_equivalent':'NOT_ASSERTED'}
    result.update(meta)
    result.update(metr)
    return result


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=('preflight','pilot','full'))
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    work=Path(os.environ['WORK']).resolve()
    scratch=Path(os.environ['SCRATCH']).resolve()
    out=args.out.resolve()
    if not out.is_relative_to(scratch): raise RuntimeError('--out must lie in SCRATCH')
    if args.mode!='preflight' and out.exists():
        raise FileExistsError(f'Output exists; refusing to overwrite: {out}')
    ctx=setup(work,scratch)
    print('RECONSTRUCTION_V2_SHA256',sha(ctx['model_file']),flush=True)
    print('CERTIFIED_RESIDUAL_SHA256',sha(ctx['residual_path']),flush=True)
    print('CLASSICAL_SOLVER_SHA256',sha(ctx['solver_path']),flush=True)
    print('BEST_MODELS_MANIFEST',len(ctx['manifest']),flush=True)
    print('AUDIT_GRID',GRID_N,'XI_MAX',XI_MAX,flush=True)
    if args.mode=='preflight':
        for proj,var,seed in [('P1','physics_only',s) for s in SEEDS]+[( 'P2',v,s) for v in ('physics_only','hybrid') for s in SEEDS]:
            fold=run_folder(ctx,proj,var,seed)
            assert (fold/'config.csv').is_file() and (fold/'model_best.pt').is_file()
        print('MODAL_PREFLIGHT_PASS',flush=True)
        return
    if args.mode=='full':
        pilot_path=out.parent/'PILOT/PILOT_STATUS.json'
        if not pilot_path.is_file() or json.loads(pilot_path.read_text())['decision']!='PILOT_GAMMA_AGREEMENT':
            raise RuntimeError('STOP: terminal gamma comparison pilot must pass first in sibling PILOT/')
    out.mkdir(parents=True,exist_ok=False)
    cache={}
    rows=[]
    if args.mode=='pilot':
        a=float(AUDIT_ALPHAS[5]) # 0.45 is one of the frozen audit alphas
        for v in ('physics_only','hybrid'):
            r=evaluate(ctx,'P2',v,1234,a,'terminal',cache)
            hg=historical_row(ctx['legacy_gamma'],v,1234,a)
            hm=historical_row(ctx['legacy_modal'],v,1234,a)
            for k in ('gamma_rel_l2_full','gamma_rel_l2_core','kappa_rel_l2_core','q_rel_l2_core'):
                if k in hg and hg[k] not in ('',None):
                    r[f'historical_{k}']=float(hg[k])
                    r[f'delta_{k}']=r[k]-float(hg[k])
            r['historical_p_rel']=float(hm['p_rel'])
            r['legacy_p_rel_difference_is_not_identity_test']=r['p_rel_l2_complex_optimal_gauge']-float(hm['p_rel'])
            rows.append(r)
            print('PILOT',v,'alpha',a,'gamma_new',r['gamma_rel_l2_full'],
                  'gamma_legacy',r.get('historical_gamma_rel_l2_full'),
                  'gamma_delta',r.get('delta_gamma_rel_l2_full'),
                  'p_independent',r['p_rel_l2_complex_optimal_gauge'],
                  'p_legacy',r['historical_p_rel'],flush=True)
        # Gamma should match frozen audit's directly comparable metric to permit full validation.
        required=('gamma_rel_l2_full','gamma_rel_l2_core')
        if not all(f'delta_{k}' in r for r in rows for k in required):
            decision='REVIEW_MISSING_HISTORICAL_GAMMA_FIELDS'
        else:
            max_delta=max(abs(r[f'delta_{k}']) for r in rows for k in required)
            # A conservative pilot threshold allowing small interpolation differences, not a proof of exact equivalence.
            decision='PILOT_GAMMA_AGREEMENT' if max_delta<=0.005 else 'REVIEW_GAMMA_DISAGREEMENT'
        write_csv_new(out/'PILOT_TERMINAL_VS_FROZEN.csv',rows)
        json_new(out/'PILOT_STATUS.json',{'decision':decision,'n_comparisons':len(rows),
            'gamma_agreement_tolerance_absolute':0.005,
            'note':'Pressure p_rel is an independent gauge-invariant metric and is not asserted identical to legacy p_rel',
            'reconstruction_v2_sha256':sha(ctx['model_file']),'solver_sha256':sha(ctx['solver_path'])})
        print('PILOT_DECISION',decision,flush=True)
        if decision!='PILOT_GAMMA_AGREEMENT':
            raise SystemExit(3)
    else:
        for s in SEEDS:
            rows.append(evaluate(ctx,'P1','physics_only',s,0.5,'best',cache))
            print('BEST_P1_DONE',s,flush=True)
        for v in ('physics_only','hybrid'):
            for s in SEEDS:
                for a in AUDIT_ALPHAS:
                    rows.append(evaluate(ctx,'P2',v,s,float(a),'best',cache))
                print('BEST_P2_DONE',v,s,flush=True)
        assert len(rows)==115
        write_csv_new(out/'P12_BEST_MODAL_INDEPENDENT_115.csv',rows)
        summaries=[]
        for proj,var in (('P1','physics_only'),('P2','physics_only'),('P2','hybrid')):
            group=[r for r in rows if r['project']==proj and r['variant']==var]
            summaries.append({'project':proj,'variant':var,'n':len(group),
                             'p_mean':float(np.mean([r['p_rel_l2_complex_optimal_gauge'] for r in group])),
                             'p_max':float(np.max([r['p_rel_l2_complex_optimal_gauge'] for r in group])),
                             'gamma_mean':float(np.mean([r['gamma_rel_l2_full'] for r in group])),
                             'gamma_max':float(np.max([r['gamma_rel_l2_full'] for r in group]))})
        write_csv_new(out/'P12_BEST_MODAL_SUMMARY.csv',summaries)
        json_new(out/'FULL_STATUS.json',{'decision':'INDEPENDENT_P12_BEST_MODAL_RESULTS_PRODUCED',
            'model_count':15,'model_alpha_evaluations':len(rows),'distinct_classical_reference_grids':len(cache),
            'pilot_status':str(pilot_path),'method':'INDEPENDENT_GAMMA_INTEGRATION_V2_OVERLAP',
            'historical_p_rel_reproduction':'NOT_ESTABLISHED',
            'reconstruction_v2_sha256':sha(ctx['model_file']),'solver_sha256':sha(ctx['solver_path'])})
        print('FULL_BEST_MODAL_COMPLETE',len(rows),'CACHE_REFERENCE_GRIDS',len(cache),flush=True)
        for r in summaries: print('SUMMARY',r,flush=True)

if __name__=='__main__':
    main()

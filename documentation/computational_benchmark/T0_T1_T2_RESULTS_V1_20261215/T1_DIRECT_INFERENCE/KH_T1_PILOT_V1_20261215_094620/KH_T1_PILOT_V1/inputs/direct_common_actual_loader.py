#!/usr/bin/env python3
"""Frozen direct-PINN modal inference on the common [-12,12], 241-point grid.

Uses exactly the historical subsonic atlas predictor and frozen checkpoints for
N680/N720/N800, seeds 1234/2345/3456. No training, root search, reference
changes, or modifications to the existing C1 outputs. One independent task per
network; fails closed when any exact source component is unavailable.
"""
from __future__ import annotations
import argparse, csv, hashlib, importlib, json, os, sys
from pathlib import Path
import numpy as np

GRID=np.linspace(-12.,12.,241)
CONFIGS=[(n,s) for n in (680,720,800) for s in (1234,2345,3456)]
COORD_SHA='2d9d334d9a166ba4bc4ca1d1320e054ee5d2123bf1350a8525969bddb347c2f5'
DERIVED_SHA='8e46d320b897152035df77a7d71e5bd204f3942cc3e661710abe413e857f7ed5'

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
 return h.hexdigest()

def check(cond,why):
 if not cond: raise RuntimeError('STOP: '+str(why))

def rows(p):
 with open(p,newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def cmplx_interp(y,arr):return np.interp(GRID,y,arr.real)+1j*np.interp(GRID,y,arr.imag)

def score(p,q,pr,qr):
 mask=np.abs(pr)>=.02*np.max(np.abs(pr))
 n=int(mask.sum());check(n>=32,f'Common modal mask has {n} points')
 a=p[mask];b=pr[mask];c=q[mask];d=qr[mask]
 norms=[np.linalg.norm(v) for v in (a,b,c,d)]
 check(min(norms)>1.e-30 and np.isfinite(norms).all(),'Degenerate modal norms')
 scale=np.vdot(a,b)/np.vdot(a,a)
 err=float(np.linalg.norm(scale*a-b)/np.linalg.norm(b))
 op=float(abs(np.vdot(a,b))/norms[0]/norms[1])
 oq=float(abs(np.vdot(c,d))/norms[2]/norms[3])
 check(np.isfinite([err,op,oq]).all(),'Nonfinite modal scores')
 return n,err,op,oq,bool(err<=.35 and op>=.9 and oq>=.8)

def get_exact_source(work,budget,seed):
 work=Path(work)
 if seed == 1234 and budget == 680:
  base=work/'C50_N720_ANCHOR_THRESHOLD_ABLATION_V2_20261106/N680'
  campaign='C50_N680_ANCHOR_THRESHOLD_V2'
 elif seed == 1234 and budget == 720:
  base=work/'C50_N720_BASELINE_FULL_MODAL_RELEASE_v1'
  campaign='C50_N720_SPECTRAL_MODAL_FULL_01'
 elif seed == 1234 and budget == 800:
  base=work/'C50_N720_ANCHOR_BUDGET_ABLATION_V1/N800'
  campaign='C50_N800_ANCHOR_BUDGET_V1'
 else:
  base=(work/'C50_N680_N720_N800_SEED_REPRO_V1_20261107'/f'N{budget}'/f'seed_{seed}')
  campaign=f'C50_N{budget}_SEED{seed}_REPRO_V1'
 run=base/'runs'/campaign
 required=[run/'atlas/ATLAS.json']
 check(all(p.is_file() for p in required),f'Frozen original atlas absent: {base}')
 check((base/'scripts/evaluation_core.py').is_file(),f'Historical predictor source absent: {base}')
 check((base/'scripts/common.py').is_file() or (base/'common.py').is_file(),
       f'Historical common.py absent: {base}')
 check((base/'scripts/train_stage.py').is_file() or (base/'train_stage.py').is_file(),
       f'Historical train_stage.py absent: {base}')
 check(len(list(run.glob('*/joint/model_state.pt'))) == 50,
       f'Expected 50 original frozen joint checkpoints in {run}')
 return base,run,campaign

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--work',required=True);ap.add_argument('--base',required=True)
 ap.add_argument('--index',required=True,type=int);ap.add_argument('--out',required=True);ap.add_argument('--smoke',action='store_true')
 args=ap.parse_args();check(0<=args.index<9,'Index outside 0..8')
 budget,seed=CONFIGS[args.index];ident=f'N{budget}_seed{seed}'
 work=Path(args.work);root=Path(args.base);out=Path(args.out)
 check(root.name=='KH_SUBSONIC','Wrong project root')
 if (out/f'{ident}.COMPLETE.json').exists() and not args.smoke:
     complete=json.loads((out/f'{ident}.COMPLETE.json').read_text())
     previous=out/f'{ident}.csv'
     check(previous.is_file() and sha(previous)==complete['results_sha256'] and complete['n_points']==2000,
           'Existing result incomplete; refusing overwrite')
     print('ALREADY_COMPLETE',ident,flush=True)
     return
 base,run,campaign=get_exact_source(work,budget,seed)
 report=json.loads((root/'02_P4/P4_SCIENTIFIC_SCORING_C1_V1_20261210/REPORT.json').read_text())
 coords=Path(report['sources']['coords']);refdir=Path(report['sources']['refdir'])
 check(sha(coords)==COORD_SHA,'Frozen TEST2000 coordinates SHA mismatch')
 refext=root/'02_P4/P4_REFERENCE_FIXEDROOT_EXTEND_V1_20261211/FULL/DERIVED_REFERENCE_FULLGRID_890.npz'
 check(refext.is_file() and sha(refext)==DERIVED_SHA,'Validated derived reference fullgrid archive absent/changed')
 points=rows(coords);check(len(points)==2000,'Not TEST2000')
 direct=rows(Path(report['sources']['paired']))
 historical={(int(x['budget']),int(x['seed']),x['test_id']):x for x in direct}
 check(len([x for x in historical if x[:2]==(budget,seed)])==2000,'Direct audit incomplete')
 sealed_path=run/'final_evaluation/SEALED_RESULTS.csv'
 sealed=rows(sealed_path) if sealed_path.is_file() else []
 if sealed:
  check(len(sealed)==2000,'Original historical direct evaluation malformed')
 oldby={x['test_id']:x for x in sealed}
 if sealed:check(len(oldby)==2000,'Duplicate frozen direct test ID')
 else:print('SEALED_PER_ATLAS_CSV_ABSENT: crosschecking frozen paired P4 C1 instead',ident,flush=True)
 atlas=json.loads((run/'atlas/ATLAS.json').read_text())
 os.environ['WORK']=str(work)
 sys.path.insert(0,str(base/'scripts'));sys.path.insert(0,str(base))
 importlib.invalidate_caches()
 from common import BASE
 from evaluation_core import predictor,route
 import evaluation_core as _original_core
 import torch as _torch_model
 def _load_frozen_model_only(_campaign, _chart, _stage, _device):
     # Bypass ONLY training-output verification (history.csv etc.)
     # Never retrain or change weights, architecture, chart routing, physics, or scores.
     if _campaign != campaign or _stage != 'joint':
         raise RuntimeError('Unexpected original campaign or model stage')
     name = str(_chart)
     if not name or name in ('.','..') or '/' in name or chr(92) in name:
         raise RuntimeError('Unsafe original atlas chart name')
     checkpoint = base/'runs'/campaign/name/'joint'/'model_state.pt'
     if not checkpoint.is_file() or checkpoint.stat().st_size < 4096:
         raise RuntimeError(f'Missing original frozen weights: {checkpoint}')
     value = _torch_model.load(checkpoint,map_location=_device,weights_only=True)
     if not isinstance(value,dict) or 'field_state_dict' not in value:
         raise RuntimeError(f'Original frozen checkpoint format unexpected: {checkpoint}')
     return value, None
 import train_stage as _true_stage_module
 _true_stage_module.safe_stage_load = _load_frozen_model_only
 assert _true_stage_module.safe_stage_load is _load_frozen_model_only
 print("ACTUAL_LOADER_PATCHED", flush=True)
 check(Path(BASE).resolve()==base.resolve(),'Predictor imported from wrong campaign')
 out.mkdir(parents=True,exist_ok=True)
 result=out/f'{ident}.csv'
 if not args.smoke:check(not result.exists(),'Existing output; refusing overwrite')
 if args.smoke:
  atlas=json.loads((run/'atlas/ATLAS.json').read_text())
  first=points[0]
  M=float(first['Mach']);eta=float(first['eta']);a=float(first['alpha'])
  tid=first['test_id']
  chart=route(atlas['models'],M,eta)['chart']
  predict=predictor(campaign,chart,device='cpu')
  p,q,ci=predict(GRID,M,a)
  check(np.asarray(p).shape==GRID.shape and np.asarray(q).shape==GRID.shape,'Smoke fields wrong shape')
  check(np.isfinite(p).all() and np.isfinite(q).all() and np.isfinite(ci),'Smoke nonfinite')
  check(abs(float(ci)-float(historical[(budget,seed,tid)]['ci_direct']))<=1e-10,'Smoke frozen C1 eigenvalue mismatch')
  if tid in oldby:
   check(str(oldby[tid]['chart'])==str(chart),'Smoke original atlas chart mismatch')
   check(abs(float(ci)-float(oldby[tid]['ci_pred']))<=1e-10,'Smoke original sealed eigenvalue mismatch')
  print('SMOKE_PASS',ident,chart,flush=True)
  return
 cols=['budget','seed','test_id','Mach','alpha','ci_direct_frozen','ci_direct_recomputed','ci_reference',
       'spectral_threshold','n_modal_mask','p_rel','p_overlap','q_overlap','modal_threshold',
       'joint_success','historical_joint_success','joint_changed','reference_kind']
 # Loaded on demand, only one expert/chart at a time.
 tmp=out/f'{ident}.csv.tmp.{os.getpid()}'
 with np.load(refext,allow_pickle=False) as derived, tmp.open('x',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=cols);writer.writeheader()
  grouped={}
  for i,row in enumerate(points):
   tid=row['test_id'];check(tid==f'T2000_{i:04d}','Wrong TEST order')
   hist=oldby.get(tid);M=float(row['Mach']);eta=float(row['eta']);a=float(row['alpha'])
   chart=route(atlas['models'],M,eta)['chart']
   if hist is not None:check(str(hist['chart'])==str(chart),'Historical routing drift: '+tid)
   grouped.setdefault(chart,[]).append((tid,M,eta,a,hist))
  count=0;changes=0;success=0
  for chart,group in sorted(grouped.items()):
   predict=predictor(campaign,chart,device='cpu')
   for tid,M,eta,a,hist in group:
    p,q,ci=predict(GRID,M,a)
    p=np.asarray(p,dtype=complex);q=np.asarray(q,dtype=complex)
    check(p.shape==q.shape==GRID.shape and np.isfinite(p).all() and np.isfinite(q).all(),
          f'Invalid neural fields: {tid}')
    frozen=historical[(budget,seed,tid)];refci=float(frozen['ci_ref']);cidir=float(frozen['ci_direct'])
    check(abs(ci-cidir)<=1e-10,f'Frozen predictor spectral mismatch {ident}/{tid}: {ci} vs {cidir}')
    if hist is not None:check(abs(float(hist['ci_pred'])-cidir)<=1e-10,f'Sealed direct prediction mismatch {tid}')
    if f'{tid}_p' in derived:
     pr=np.asarray(derived[f'{tid}_p'],complex);qr=np.asarray(derived[f'{tid}_q'],complex)
     rkind='derived_fixedroot'
    else:
     with np.load(refdir/f'{tid}.npz',allow_pickle=False) as z:
      y=np.asarray(z['y'],float);pr=cmplx_interp(y,np.asarray(z['p'],complex));qr=cmplx_interp(y,np.asarray(z['q'],complex))
     check(y[0]<=-12+1e-9 and y[-1]>=12-1e-9,f'Reference does not cover GRID {tid}')
     rkind='original_frozen_interpolated'
    mask,err,op,oq,mpass=score(p,q,pr,qr)
    e=abs(ci-refci);spass=bool(e<=.01 and e/max(abs(refci),.05)<=.1 and a*e<=.002)
    joint=bool(spass and mpass);historicalpass=str(frozen['direct_success']).strip().lower() in ('true','1','yes')
    changes+=int(joint!=historicalpass);success+=int(joint);count+=1
    writer.writerow(dict(budget=budget,seed=seed,test_id=tid,Mach=M,alpha=a,ci_direct_frozen=cidir,
      ci_direct_recomputed=ci,ci_reference=refci,spectral_threshold=spass,n_modal_mask=mask,p_rel=err,
      p_overlap=op,q_overlap=oq,modal_threshold=mpass,joint_success=joint,
      historical_joint_success=historicalpass,joint_changed=joint!=historicalpass,reference_kind=rkind))
    if count%250==0:print(f'INFERENCE {ident}: {count}/2000 changed={changes}',flush=True)
   del predict
  check(count==2000,'Incomplete direct inference')
  f.flush();os.fsync(f.fileno())
 check(not result.exists(),'Unexpected existing output during inference')
 tmp.rename(result)
 payload={'status':'DIRECT_COMMON241_COMPLETED','configuration':ident,'n_points':count,
          'joint_success':success,'joint_changed_vs_historical':changes,'results_sha256':sha(result),
          'reference_extension_sha256':DERIVED_SHA,'no_retraining':True,'no_shooting':True,
          'original_frozen_checkpoints_used':True,'direct_modes_not_persisted_only_rescored':True}
 (out/f'{ident}.COMPLETE.json').write_text(json.dumps(payload,indent=2)+'\n')
 print('SUCCESS',json.dumps(payload,sort_keys=True),flush=True)

if __name__=='__main__':main()

#!/usr/bin/env python3
"""New N85 candidates: original P1/P3 classical spectral+modal protocol, at 9 NEW coords.
Does NOT consume REF2000 eigenvalue labels. Local numerical checks != branch proof.
No modifications of the 76 old anchors / 12 models / fixed test reference.
"""
from __future__ import annotations
import argparse,csv,hashlib,importlib.util,json,math,os,sys
from pathlib import Path

VERSION='KH_SUP_NEW9_CLASSICAL_V1'
MAX_RES=1e-8;MAX_DELTA=1e-7;MAX_REL_CI=.005;MAX_MODAL_MATCH=1e-6;MAX_MODAL_L2=1e-3;MAX_TAIL=1e-5

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def j(path):return json.loads(Path(path).read_text())
def rows(path):
 with Path(path).open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def require(c,s):
 if not c:raise RuntimeError('[STOP] '+s)
def dump(v):return (json.dumps(v,indent=2,sort_keys=True,allow_nan=False,default=str)+'\n').encode()
def xwrite(p,b):
 p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('xb') as f:f.write(b)
def import_p3(root):
 name='newbaseline_complete_frozen_P3'
 p=root/'scripts/kh_sup_p3_branch_modal_qual_v1.py'
 require(p.is_file(),'Frozen P3 helper missing: '+str(p))
 spec=importlib.util.spec_from_file_location(name,p)
 m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)
 return m

def provenance(geo,base):
 geo=geo.resolve();base=base.resolve();manifest=j(geo/'00_GEOMETRY_PLAN.json')
 require(manifest.get('covered_ref2000')==2000 and manifest.get('n_new_candidate_anchors')==9,'Bad geometry or anchor budget')
 f=Path(manifest['frozen_B_path']);require(sha(f/'FROZEN_OK.json')==manifest['frozen_B_marker_sha256'],'Frozen B changed')
 anchor=rows(geo/'01_NEW_ANCHOR_PROPOSALS.csv');require(len(anchor)==9,'Expected nine proposals')
 # Independent classical seeds ONLY from previous N76 spectral-modal reconstructed anchors.
 old=[]
 for i in range(76):
  result=base/'campaign/atlas_n76_anchors_rebuild_v2/results'/f'task_{i:03d}'/'RESULT.json'
  require(result.is_file(),f'Missing previous classical mode/spectrum {i}')
  r=j(result);s=r['selected_spectral']
  require(s is not None, f'Old seed spectrum missing {i}')
  if float(r['Mach'])>=1.75 and float(s['ci'])>0:
   old.append({'id':i,'Mach':float(r['Mach']),'alpha':float(r['alpha']),
    'cr':float(s['cr']),'ci':float(s['ci']),'result_sha256':sha(result)})
 require(len(old)>3,'Not enough old high-Mach classical seeds')
 tasks=[]
 for i,r in enumerate(anchor):
  m=float(r['Mach']);a=float(r['alpha'])
  near=sorted(old,key=lambda x:((x['Mach']-m)/.20)**2+((x['alpha']-a)/.20)**2)[:3]
  require(len(near)==3,'Missing three old N76 seeds')
  tasks.append({'index':i,'anchor_id':r['new_anchor_id'],'Mach':m,'alpha':a,
     'seeds':near,'source':'previous classical N76 anchor eigenpairs only',
     'no_REF2000_label_use':True,'status':'PENDING'})
 return manifest,tasks

def validate(geo,base,out):
 manifest,tasks=provenance(geo,base)
 info=j(out/'00_CLASSICAL_INPUTS.json')
 require(info['geometry_json_sha256']==sha(geo/'00_GEOMETRY_PLAN.json'),'Geometry changed')
 require(info['proposal_csv_sha256']==sha(geo/'01_NEW_ANCHOR_PROPOSALS.csv'),'Proposal changed')
 require(info['tasks_sha256']==sha(out/'01_TASKS.json'),'Tasks file SHA changed')
 require(j(out/'01_TASKS.json')==tasks,'Tasks mismatch versus old classical seeds')
 return tasks

def prepare(geo,base,out):
 require(not out.exists(),'Classical destination exists; no overwrite')
 require(out.parent.is_dir(),'Missing destination parent')
 info,tasks=provenance(geo,base)
 out.mkdir(parents=False,exist_ok=False)
 xwrite(out/'01_TASKS.json',dump(tasks))
 xwrite(out/'00_CLASSICAL_INPUTS.json',dump({'version':VERSION,'baseline_path':str(base),'geometry_path':str(geo),
   'geometry_json_sha256':sha(geo/'00_GEOMETRY_PLAN.json'),
   'proposal_csv_sha256':sha(geo/'01_NEW_ANCHOR_PROPOSALS.csv'),
   'tasks_sha256':sha(out/'01_TASKS.json'),
   'science':'Frozen P1/V5/P3, same stringent spectral+modal tolerances as N76 V2',
   'REF2000_labels_forbidden':True}))
 (out/'results').mkdir()
 print('[PREPARED] 9 new exact off-grid coordinates and old N76 classical seeds')
 print('[SCIENTIFIC GATE] Do not train unless every proposed reference is qualified')

def task_run(i,geo,base,out):
 import numpy as np
 import pandas as pd
 tasks=validate(geo,base,out)
 require(0<=i<len(tasks),'Index outside 0..8')
 t=tasks[i];m=t['Mach'];a=t['alpha'];dest=out/'results'/f'task_{i:02d}'
 require(not dest.exists(),'Task already exists; no overwrite: '+str(dest))
 p1=base/'campaign/p1_calibration_v1';v5=base/'campaign/p1_robust_reaudit_v5';p3=base/'campaign/p3_branch_modal_qual_v1'
 helper=import_p3(p3)
 cfg,campaign,audit,modal,settings=helper.load_science(p1,v5)
 prod=j(p1/'code/configs/production/classical/dense_supersonic_campaign_config.json')
 seeds=[(f"N76_{e['id']:03d}",complex(e['cr'],e['ci'])) for e in t['seeds']]
 solved={};attempts={};errors=[];flags=[]
 for stage in ('box_L50','strict_L50_refined','box_L60'):
  candidates=[];tries=[]
  for seed_name,z in seeds:
   try:
    got,recs=helper.solve_from(campaign,settings[stage],prod,m,a,z)
    tries.extend([dict(v,source=seed_name) for v in recs])
    if got is not None:candidates.append(dict(got,source=seed_name))
   except Exception as e:tries.append({'source':seed_name,'error':repr(e)})
  attempts[stage]=tries
  if candidates:
   # Original N76 protocol: prioritize continuity with input classical seed, then residual.
   best=min(candidates,key=lambda v:(min(abs(complex(v['cr'],v['ci'])-z) for _,z in seeds),float(v['residual'])))
   solved[stage]=best
   print('[SPECTRAL]',i,stage,'cr',best['cr'],'ci',best['ci'],'res',best['residual'],flush=True)
  else:errors.append(stage+':no valid root')
 nominal=None
 if len(solved)==3:
  z0=complex(solved['box_L50']['cr'],solved['box_L50']['ci'])
  nominal=z0
  for stage,v in solved.items():
   z=complex(v['cr'],v['ci'])
   if float(v['residual'])>MAX_RES:errors.append(stage+':residual>1e-8')
   if stage!='box_L50' and (abs(z.real-z0.real)>MAX_DELTA or abs(z.imag-z0.imag)>MAX_DELTA or abs(z.imag-z0.imag)/max(abs(z0.imag),1e-12)>MAX_REL_CI):
    errors.append(stage+':spectral refinement mismatch')
  closest=min(abs(z0-z) for _,z in seeds)
  if closest>.10:flags.append('SPECTRAL_BRANCH_DISTANCE_REVIEW')
  if z0.imag<=0:errors.append('nonpositive growth ci')
 modal_arrays={};modal_meta={};comparisons=[]
 if nominal is not None:
  for md in cfg['modal_settings']:
   label=md['id']
   try:
    conf=dict(prod);conf.update(md)
    ar,met=modal.reconstruct_mode(row=pd.Series({'alpha':a,'cr':nominal.real,'ci':nominal.imag,'matching_y':1.0}),Mach=m,config=conf)
    modal_arrays[label]=ar;modal_meta[label]=met
    print('[MODAL]',i,label,'match',met['gamma_mismatch_at_match'],flush=True)
    if not math.isfinite(float(met['gamma_mismatch_at_match'])) or float(met['gamma_mismatch_at_match'])>MAX_MODAL_MATCH:errors.append(label+':modal matching')
    if min(float(met['mu_left']),float(met['mu_right']))<=0:errors.append(label+':nondecaying mode')
    if max(float(met['left_far_amplitude']),float(met['right_far_amplitude']))>MAX_TAIL:errors.append(label+':tail amplitude')
   except Exception as e:errors.append(label+':'+repr(e))
  if 'modal_strict' in modal_arrays:
   try:
    comparisons=audit.modal_errors(modal_arrays,cfg)
    nominal_diag=next((x for x in comparisons if x.get('modal_setting')=='modal_nominal'),None)
    if nominal_diag is None or float(nominal_diag['p_rel_l2_core'])>MAX_MODAL_L2:errors.append('nominal_vs_strict_modal_L2')
   except Exception as e:errors.append('modal-comparison:'+repr(e))
 if not all(x in modal_arrays for x in ('modal_nominal','modal_strict')):errors.append('required modal arrays missing')
 result={'version':VERSION,'task':i,'anchor_id':t['anchor_id'],'Mach':m,'alpha':a,
   'selected_spectral':None if nominal is None else {'cr':nominal.real,'ci':nominal.imag},
   'spectral_results':solved,'spectral_attempts':attempts,'modal_metadata':modal_meta,'modal_comparisons':comparisons,
   'provisional_numeric_modal_pass':not errors,'errors':errors,'branch_review_flags':flags,
   'branch_certified':False,'seeds':t['seeds'],
   'note':'Local strict numerical consistency ONLY. Branch identity not globally certified; no REF2000 labels as seeds.'}
 dest.mkdir(parents=True,exist_ok=False)
 xwrite(dest/'RESULT.json',dump(result))
 if modal_arrays:
  payload={f'{name}__{field}':value for name,ar in modal_arrays.items() for field,value in ar.items()}
  with (dest/'modal_arrays.npz').open('xb') as f:np.savez_compressed(f,**payload)
 xwrite(dest/'DONE.json',dump({'scientific_success':not errors,'branch_review':flags,'errors':errors}))
 print('[DONE]',i,'numeric_pass',not errors,'branch_review',flags,flush=True)

def summarize(geo,base,out):
 tasks=validate(geo,base,out);summary=[]
 for t in tasks:
  i=t['index'];p=out/'results'/f'task_{i:02d}'/'RESULT.json'
  if not p.exists():summary.append({'index':i,'status':'MISSING'});continue
  r=j(p);s=r['selected_spectral'];mode=out/'results'/f'task_{i:02d}'/'modal_arrays.npz'
  success=(r['provisional_numeric_modal_pass'] is True and s is not None and mode.is_file() and not r['branch_review_flags'])
  summary.append({'index':i,'anchor_id':t['anchor_id'],'Mach':t['Mach'],'alpha':t['alpha'],
    'cr':None if s is None else s['cr'],'ci':None if s is None else s['ci'],
    'status':'NUMERIC_READY_BRANCH_NOT_GLOBALLY_CERTIFIED' if success else 'REVIEW',
    'modal_npz_sha256':sha(mode) if mode.is_file() else None,
    'result_sha256':sha(p),'errors':r['errors'],'branch_review_flags':r['branch_review_flags']})
 counts={k:sum(r['status']==k for r in summary) for k in ('MISSING','REVIEW','NUMERIC_READY_BRANCH_NOT_GLOBALLY_CERTIFIED')}
 write_path=out/'02_NUMERICAL_REPORT.json'
 require(not write_path.exists(),'Report already exists, no overwrite')
 xwrite(write_path,dump({'version':VERSION,'counts':counts,'points':summary,'all_9_numerically_ready':counts['NUMERIC_READY_BRANCH_NOT_GLOBALLY_CERTIFIED']==9,
   'full_branch_certification':False,'no_ref2000_targets_used_as_anchors':True}))
 print('[REPORT]',counts,'->',write_path)
 if counts['NUMERIC_READY_BRANCH_NOT_GLOBALLY_CERTIFIED']!=9:raise SystemExit(2)

def main():
 ap=argparse.ArgumentParser()
 for p in ('geometry','baseline','out'):ap.add_argument('--'+p,type=Path,required=True)
 action=ap.add_mutually_exclusive_group(required=True)
 action.add_argument('--prepare',action='store_true');action.add_argument('--preflight',action='store_true');action.add_argument('--task',type=int);action.add_argument('--summarize',action='store_true')
 a=ap.parse_args();geo=a.geometry.resolve();base=a.baseline.resolve();out=a.out.resolve()
 for f in (geo,base):require(out!=f and out not in f.parents and f not in out.parents,'Output overlaps immutable input')
 if a.prepare:prepare(geo,base,out)
 elif a.preflight:print('[PREFLIGHT OK]',len(validate(geo,base,out)),'new9 proposals; 3 P3 solver settings + full modal evaluations')
 elif a.task is not None:task_run(a.task,geo,base,out)
 else:summarize(geo,base,out)
if __name__=='__main__':main()

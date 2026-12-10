#!/usr/bin/env python3
"""S4-A2: independent, off-REF2000 low-M branch probe with frozen KH P1/P3 solver.

Eight probes are off REF2000 and not training labels until reviewed. A ninth
probe revisits REF2000 ID195 for VALIDATION ONLY; that coordinate must NEVER
be used as a training anchor. REF2000 eigenvalues are never solver seeds or labels. Global branch identity is not proven
by local spectral/modal convergence alone.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path
from collections import Counter

VERSION = 'KH_SUP_STAGE4_A2_LOCAL_BRANCH_PROBE_V1'
STAGE3_SHA = '8c063b25f6f668b46dbffa0e93722e2f84c3f40d7dcf0e8ada6d978a2a8441e4'
THRESHOLDS = {
 'MAX_RES':1e-8, 'MAX_DELTA':1e-7, 'MAX_REL_CI':.005,
 'MAX_MODAL_MATCH':1e-6, 'MAX_MODAL_L2':1e-3, 'MAX_TAIL':1e-5
}
# Four new alpha coordinates at M=1.100, plus two each on neighboring
# Mach planes. All eight coordinates are off REF2000; the ninth is
# independent validation only on REF2000 ID195.
TARGETS = [(1.10000,a,'OFFGRID_PROBE') for a in (0.0875,0.09175,0.0955,0.1035)]
TARGETS += [(m,a,'OFFGRID_PROBE') for m in (1.09375,1.10625) for a in (0.09175,0.0955)]
TARGETS += [(1.10000,0.09000,'REF2000_ID195_VALIDATION_ONLY')]

def insist(condition,what):
 if not condition:raise RuntimeError('[STOP] '+what)
def loadj(p):return json.loads(Path(p).read_text())
def rows(p):
 with Path(p).open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
 return h.hexdigest()
def coords(x):return (round(float(x['Mach']),9), round(float(x['alpha']),9))
def jw(path,data):
 with Path(path).open('x',encoding='utf-8') as f:json.dump(data,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
def cw(path,rr,cols):
 with Path(path).open('x',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerows(rr)

def build_tasks(frozen,base,prior):
 insist(frozen.name=='new_baseline_complete_frozen','Frozen Stage3 path required')
 marker=loadj(frozen/'FROZEN_OK.json')
 insist(marker.get('complete') is True and marker.get('manifest_sha256')==STAGE3_SHA,'Stage3 immutable marker mismatch')
 insist(sha(frozen/'FILE_MANIFEST.json')==STAGE3_SHA,'Stage3 manifest corrupted')
 insist(marker['stage3_coverage']=={'anchors':85,'charts':14,'nontraining':1989,'ref2000':2000},'Stage3 coverage changed')
 report_path=prior/'02_NUMERICAL_REPORT.json'; rep=loadj(report_path)
 insist(rep.get('all_14_numerically_ready') is True and rep['counts']=={'MISSING':0,'REVIEW':0,'NUMERIC_READY_BRANCH_NOT_GLOBALLY_CERTIFIED':14},'S4-A1/B1 numerical references not ready')
 seed_paths=[]; seeds=[]
 for i in range(76):
  p=base/'campaign/atlas_n76_anchors_rebuild_v2/results'/f'task_{i:03d}'/'RESULT.json'
  insist(p.is_file(),'Old N76 result missing '+str(p))
  r=loadj(p);s=r.get('selected_spectral')
  if not s or r.get('errors') or r.get('branch_review_flags') or r.get('provisional_numeric_modal_pass') is False:continue
  m,a=float(r['Mach']),float(r['alpha']);cr,ci=float(s['cr']),float(s['ci'])
  if 0.95<=m<=1.18 and ci>0 and all(map(math.isfinite,(m,a,cr,ci))):
   seeds.append({'id':i,'Mach':m,'alpha':a,'cr':cr,'ci':ci,'source':'N76_CLASSICAL','result_sha256':sha(p)})
   seed_paths.append([str(p),sha(p)])
 for i in range(8):
  p=prior/'results'/f'task_{i:02d}'/'RESULT.json'
  insist(p.is_file(),'Qualified S4-A1 numeric result missing '+str(p))
  r=loadj(p);s=r.get('selected_spectral')
  insist(r.get('provisional_numeric_modal_pass') is True and s and not r.get('errors') and not r.get('branch_review_flags'),'S4-A1 seed not qualified')
  m,a=float(r['Mach']),float(r['alpha']);cr,ci=float(s['cr']),float(s['ci'])
  seeds.append({'id':85+i,'Mach':m,'alpha':a,'cr':cr,'ci':ci,'source':'S4_A1_CLASSICAL','result_sha256':sha(p)})
  seed_paths.append([str(p),sha(p)])
 insist(len(seeds)>=9,'Insufficient locally qualified classical seeds')
 ref=frozen/'upstream_frozen_B/reference/01_ALL_2000_NUMERIC_CANDIDATES.csv'
 old=frozen/'experiment/payload/assets/MODAL_REFERENCE_INDEX_85.csv'
 frozen_ref=rows(ref);index=rows(old);s4tasks=loadj(prior/'01_TASKS.json')
 insist(len(frozen_ref)==2000 and len(index)==85 and len(s4tasks)==14,'Historical coords invalid')
 occupied={coords(r) for r in frozen_ref+index+s4tasks}
 runner=frozen/'experiment/tools/compute_new9_v1.py'
 insist(runner.is_file(),'Frozen P1/P3 scientific runner unavailable')
 config=loadj(frozen/'experiment/payload/configs/C00.json')
 tasks=[];proposals=[]
 for i,(m,a,role) in enumerate(TARGETS):
  k=(round(m,9),round(a,9))
  if role=='OFFGRID_PROBE':
   insist(k not in occupied,'Off-grid probe matches REF2000 or existing training anchor')
  else:
   exact=[r for r in frozen_ref if int(r['target_id'])==195]
   insist(len(exact)==1 and coords(exact[0])==k,'Validation-only point is not REF2000 ID195')
   insist(k not in {coords(r) for r in index+s4tasks},'Validation-only point overlaps a training anchor')
  insist(float(config['mach_min'])-1e-12<=m<=float(config['mach_max'])+1e-12 and float(config['alpha_min'])-1e-12<=a<=float(config['alpha_max'])+1e-12,'Probe is outside C00')
  occupied.add(k)
  pool=sorted(seeds,key=lambda r:(((r['Mach']-m)/.06)**2+((r['alpha']-a)/.035)**2,r['id']))
  sel=pool[:3];insist(len(sel)==3,'Fewer than three seeds')
  anchor_id=(f'S4_A2_C00_P{i+1:02d}' if role=='OFFGRID_PROBE' else 'REF2000_195_VALIDATION_ONLY')
  tasks.append({'index':i,'anchor_id':anchor_id,'Mach':m,'alpha':a,'seeds':sel,'region':'S4_A2_C00_LOCAL_BRANCH_PROBE','eligible_charts':'C00','source':'N76/S4-A1 independent classical eigenpairs, no REF2000 labels','no_REF2000_label_use':True,'status':'PENDING','role':role,'training_allowed':False})
  proposals.append({'index':i,'anchor_id':anchor_id,'Mach':m,'alpha':a,'target_chart':'C00','role':role,'training_allowed':False,'status':'PROBE_ONLY_NOT_A_TRAINING_LABEL','nearest_seed_id':sel[0]['id'],'nearest_seed_Mach':sel[0]['Mach'],'nearest_seed_alpha':sel[0]['alpha']})
 provenance={'version':VERSION,'frozen_stage3_manifest_sha256':STAGE3_SHA,'frozen_stage3_marker_sha256':sha(frozen/'FROZEN_OK.json'),'stage3_ref2000_sha256':sha(ref),'stage3_modal_index85_sha256':sha(old),'prior_classical14_summary_sha256':sha(report_path),'prior_tasks_sha256':sha(prior/'01_TASKS.json'),'scientific_runner_sha256':sha(runner),'seed_files':seed_paths,'n_total_probes':len(tasks),'n_offgrid_candidates':8,'n_ref2000_validation_only':1,'REF2000_ID195_never_use_as_training_anchor':True,'numeric_not_global_branch_certification':True,'never_train_before_review':True}
 return tasks,proposals,provenance,runner

def validate(frozen,base,prior,out):
 insist(out.is_dir(),'Probe output directory missing')
 tasks,proposals,info,runner=build_tasks(frozen,base,prior)
 orig=loadj(out/'00_INPUTS.json')
 info['tasks_sha256']=sha(out/'01_TASKS.json');info['proposals_sha256']=sha(out/'02_PROBES.csv')
 insist(orig==info,'Inputs/provenance changed')
 insist(tasks==loadj(out/'01_TASKS.json'),'Probe tasks changed')
 insist(len(rows(out/'02_PROBES.csv'))==9,'Probe proposal CSV incomplete')
 return tasks,runner

def prepare(frozen,base,prior,out):
 insist(not out.exists(),'Probe output exists: '+str(out))
 insist(out.parent.is_dir(),'Create the output parent first')
 tasks,proposals,info,_=build_tasks(frozen,base,prior)
 out.mkdir(parents=False,exist_ok=False)
 jw(out/'01_TASKS.json',tasks)
 cw(out/'02_PROBES.csv',proposals,list(proposals[0]))
 info['tasks_sha256']=sha(out/'01_TASKS.json');info['proposals_sha256']=sha(out/'02_PROBES.csv')
 jw(out/'00_INPUTS.json',info)
 (out/'results').mkdir()
 print('[PREPARED] 8 off-grid local C00 probes + 1 REF2000 ID195 VALIDATION-ONLY check')
 print('[NO TRAINING] Numerical & modal qualification only; REF2000 ID195 is never a training anchor')

def task_run(i,frozen,base,prior,out):
 tasks,runner=validate(frozen,base,prior,out)
 insist(0<=i<9,'Task index must be 0..8')
 insist(not (out/'results'/f'task_{i:02d}').exists(),'Task result already exists; no overwrite')
 spec=importlib.util.spec_from_file_location('s4_a2_frozen_stage3_p3_runner',runner)
 mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod)
 for name,value in THRESHOLDS.items():insist(getattr(mod,name,None)==value,'Scientific P1/P3 gate modified: '+name)
 mod.VERSION=VERSION
 mod.validate=lambda _g,_b,_o:tasks
 print('[TASK]',i,tasks[i]['anchor_id'],'M=',tasks[i]['Mach'],'alpha=',tasks[i]['alpha'],flush=True)
 mod.task_run(i,out,base,out)

def summarize(frozen,base,prior,out):
 tasks,_=validate(frozen,base,prior,out)
 insist(not (out/'03_REPORT.json').exists(),'Report already exists')
 rec=[]
 for t in tasks:
  i=t['index'];dest=out/'results'/f'task_{i:02d}';p=dest/'RESULT.json';mode=dest/'modal_arrays.npz'
  if not p.is_file():rec.append({'index':i,'anchor_id':t['anchor_id'],'status':'MISSING'});continue
  r=loadj(p);s=r.get('selected_spectral')
  same=(float(r['Mach'])==t['Mach'] and float(r['alpha'])==t['alpha'] and r.get('anchor_id')==t['anchor_id'])
  passed=(same and s is not None and mode.is_file() and r.get('provisional_numeric_modal_pass') is True and not r.get('errors') and not r.get('branch_review_flags'))
  rec.append({'index':i,'anchor_id':t['anchor_id'],'Mach':t['Mach'],'alpha':t['alpha'],'cr':s['cr'] if s else None,'ci':s['ci'] if s else None,'role':t['role'],'training_allowed':False,'status':'NUMERIC_READY_BRANCH_NOT_GLOBALLY_CERTIFIED' if passed else 'REVIEW','errors':r.get('errors'), 'branch_review_flags':r.get('branch_review_flags'),'result_sha256':sha(p),'mode_sha256':sha(mode) if mode.is_file() else None})
 counts=Counter(v['status'] for v in rec)
 jw(out/'03_REPORT.json',{'version':VERSION,'counts':{k:counts.get(k,0) for k in ('MISSING','REVIEW','NUMERIC_READY_BRANCH_NOT_GLOBALLY_CERTIFIED')},'points':rec,'all_9_numerically_ready':counts.get('NUMERIC_READY_BRANCH_NOT_GLOBALLY_CERTIFIED')==9,'branch_certified_globally':False,'training_authorized':False,'n_offgrid_candidates':8,'n_validation_only':1})
 print('[REPORT]',{k:counts.get(k,0) for k in ('MISSING','REVIEW','NUMERIC_READY_BRANCH_NOT_GLOBALLY_CERTIFIED')})
 print('[IMPORTANT] Probe-only, local numerical success does not prove correct physical branch')

def main():
 ap=argparse.ArgumentParser(description=__doc__)
 for k in ('frozen3','baseline','classical14','out'):ap.add_argument('--'+k,required=True,type=Path)
 act=ap.add_mutually_exclusive_group(required=True)
 act.add_argument('--prepare',action='store_true');act.add_argument('--preflight',action='store_true');act.add_argument('--task',type=int);act.add_argument('--summarize',action='store_true')
 a=ap.parse_args();frozen=a.frozen3.resolve();base=a.baseline.resolve();prior=a.classical14.resolve();out=a.out.resolve()
 for inp in (frozen,base,prior):
  insist(out!=inp and inp not in out.parents and out not in inp.parents,'Writing into a source tree is forbidden')
 if a.prepare:prepare(frozen,base,prior,out)
 elif a.preflight:
  tasks,runner=validate(frozen,base,prior,out)
  print('[PREFLIGHT PASS]',len(tasks),'new probes; frozen P1/P3 solver SHA256',sha(runner))
 elif a.task is not None:task_run(a.task,frozen,base,prior,out)
 else:summarize(frozen,base,prior,out)
if __name__=='__main__':main()

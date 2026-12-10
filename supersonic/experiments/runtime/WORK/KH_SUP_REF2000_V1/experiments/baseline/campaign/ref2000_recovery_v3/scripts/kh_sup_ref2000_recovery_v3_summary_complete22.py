#!/usr/bin/env python3
"""V3: re-screen *originally converged* alternative roots at the 22 REF2000 V2 review coordinates.

Never reclassifies a branch solely due to small residual; preserves V2 and Blumen intact.
Uses REF2000 V2's frozen 3-stage spectral and 2-stage modal checks, with the
candidate root (not an interpolated P0/P2 predictor) as local shooting seed.
"""
from __future__ import annotations
import argparse, csv, hashlib, importlib.util, io, json, math, os, sys, tempfile, traceback
from pathlib import Path
from collections import Counter, defaultdict
sys.dont_write_bytecode = True
VERSION='KH_SUP_REF2000_RECOVERY_V3'
OLD_VERSION='KH_SUP_REF2000_PRODUCTION_V2'
REVIEW_STATES={'UNRESOLVED_SPECTRAL','REVIEW_SPECTRAL'}

def js(obj):return json.dumps(obj,indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False,default=str)+'\n'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write_once(path,content):
 path=Path(path)
 path.parent.mkdir(parents=True,exist_ok=True)
 if path.exists():
  if path.read_text()!=content:raise RuntimeError('Refuse overwrite frozen artifact: '+str(path))
  return
 with tempfile.NamedTemporaryFile('w',encoding='utf8',dir=path.parent,prefix='.'+path.name+'.',suffix='.tmp',delete=False) as f:
  f.write(content);tmp=Path(f.name)
 os.replace(tmp,path)
def get_ref(path):
 path=Path(path)/'scripts/kh_sup_ref2000_production_v2.py'
 if not path.is_file():raise RuntimeError('V2 source not found: '+str(path))
 spec=importlib.util.spec_from_file_location('ref2000_v2_frozen_recovery',path)
 mod=importlib.util.module_from_spec(spec)
 sys.modules[spec.name]=mod;spec.loader.exec_module(mod)
 if mod.VERSION!=OLD_VERSION:raise RuntimeError('Unexpected V2 source version: '+str(mod.VERSION))
 return mod

def original_results(paths,ref,science=False):
 inputs={k:paths[k] for k in ('p1','v5','p2','blumen')}
 inputs['out']=paths['ref']
 targets,blocks,science_obj=ref.verify(inputs,science=science)
 mapping={int(i):int(block['task_index']) for block in blocks for i in block['target_ids']}
 if len(mapping)!=2000 or len(targets)!=2000:raise RuntimeError('V2 mapping corrupt')
 original={}
 for t in targets:
  tid=int(t['target_id']);bid=mapping[tid]
  p=paths['ref']/'results'/f'block_{bid:03d}'/f'target_{tid:04d}'/'RESULT.json'
  if not p.is_file():raise RuntimeError('Missing V2 result '+str(p))
  original[tid]={'path':str(p),'data':json.loads(p.read_text()),'sha256':sha(p)}
 states=Counter(r['data']['status'] for r in original.values())
 if states!=Counter({'SCREEN_PASS':1978,'UNRESOLVED_SPECTRAL':21,'REVIEW_SPECTRAL':1}):
  raise RuntimeError('Unexpected V2 baseline; cannot apply designed V3: '+str(dict(states)))
 return targets,original,science_obj

def roots_from_result(result):
 roots=[]
 for name in ('box_L50','strict_L50_refined','box_L60'):
  stage=result.get('spectral',{}).get(name,{})
  if stage.get('solution'):
   x=stage['solution']
   if x.get('cr') is not None and x.get('ci') is not None:
    roots.append({'cr':float(x['cr']),'ci':float(x['ci']),'residual':float(x.get('residual',math.inf)),'source':name+'_selected'})
  for a in stage.get('attempts',[]):
   if a.get('accepted') and a.get('cr') is not None and a.get('ci') is not None:
    c_r=float(a['cr']);c_i=float(a['ci']);res=float(a.get('residual',math.inf))
    if math.isfinite(res) and res<=1.e-8 and math.isfinite(c_r) and math.isfinite(c_i) and c_i>0:
     roots.append({'cr':c_r,'ci':c_i,'residual':res,'source':name+'_attempt_'+str(a.get('name'))})
 roots.sort(key=lambda r:r['residual'])
 groups=[]
 for r in roots:
  if all(abs(complex(r['cr'],r['ci'])-complex(x['cr'],x['ci']))>2.e-5 for x in groups):
   groups.append(r)
 return sorted(groups,key=lambda r:(-r['ci'],r['cr']))

def closest_neighbors(t,targets,original):
 m=float(t['Mach']);a=float(t['alpha'])
 good=[]
 for u in targets:
  if abs(float(u['Mach'])-m)>1e-8:continue
  tid=int(u['target_id']);r=original[tid]['data']
  if r['status']!='SCREEN_PASS' or not r.get('root'):continue
  good.append({'target_id':tid,'alpha':float(u['alpha']),'cr':float(r['root']['cr']),'ci':float(r['root']['ci']),'result_sha256':original[tid]['sha256'],'result_path':original[tid]['path']})
 left=sorted((r for r in good if r['alpha']<a),key=lambda r:-r['alpha'])[:2]
 right=sorted((r for r in good if r['alpha']>a),key=lambda r:r['alpha'])[:2]
 return {'left':left,'right':right}

def prepare(paths):
 if paths['out'].exists() and any(paths['out'].iterdir()):
  # Rerun allowed only when the same frozen inputs match.
  pass
 ref=get_ref(paths['ref'])
 targets,original,_=original_results(paths,ref,False)
 problems=[]
 for t in targets:
  tid=int(t['target_id']);entry=original[tid]
  if entry['data']['status'] in REVIEW_STATES:
   candidates=roots_from_result(entry['data'])
   if not candidates:raise RuntimeError('No previously converged candidate at '+str(tid))
   problems.append({'task_index':len(problems),'target_id':tid,'Mach':float(t['Mach']),'alpha':float(t['alpha']),
       'original_status':entry['data']['status'],'original_result_path':entry['path'],'original_result_sha256':entry['sha256'],
       'candidates':candidates,'neighbors':closest_neighbors(t,targets,original),'predictor':{'cr':float(t['seed_cr']),'ci':float(t['seed_ci'])}})
 if len(problems)!=22:raise RuntimeError('Expected exactly 22 problems')
 source=paths['ref']/'scripts/kh_sup_ref2000_production_v2.py'
 m={'version':VERSION,'v2_source':str(source),'v2_source_sha256':sha(source),
    'v2_targets_sha256':sha(paths['ref']/'TARGETS_2000.json'),
    'v2_blocks_sha256':sha(paths['ref']/'BLOCKS_205.json'),
    'v2_summary_sha256':sha(paths['ref']/'REF2000_PRODUCTION_SUMMARY.json'),
    'task_count':22,'expected_baseline':{'SCREEN_PASS':1978,'UNRESOLVED_SPECTRAL':21,'REVIEW_SPECTRAL':1},
    'purpose':'Local spectral/modal requalification only; branch selection remains unresolved until continuity is evaluated',
    'no_auto_branch_acceptance':True}
 write_once(paths['out']/'V3_TASKS_22.json',js(problems))
 write_once(paths['out']/'V3_INPUT_MANIFEST.json',js(m))
 print('[PREPARED] 22 targets for separate spectral+modal re-screen, no V2 changes')
 print('[DISTRIBUTION]',dict(sorted(Counter(p['Mach'] for p in problems).items())))
 for p in problems:print('[TARGET]',p['task_index'],p['target_id'],p['Mach'],p['alpha'],'candidates',len(p['candidates']))

def preflight(paths,science=False):
 m=json.loads((paths['out']/'V3_INPUT_MANIFEST.json').read_text())
 if m['version']!=VERSION or m['task_count']!=22:raise RuntimeError('Wrong V3 manifest')
 for key,pathkey in [('v2_source_sha256','v2_source'),('v2_targets_sha256',None),('v2_blocks_sha256',None),('v2_summary_sha256',None)]:
  path=Path(m[pathkey]) if pathkey else paths['ref']/({'v2_targets_sha256':'TARGETS_2000.json','v2_blocks_sha256':'BLOCKS_205.json','v2_summary_sha256':'REF2000_PRODUCTION_SUMMARY.json'}[key])
  if sha(path)!=m[key]:raise RuntimeError('V2 input changed: '+str(path))
 tasks=json.loads((paths['out']/'V3_TASKS_22.json').read_text())
 if len(tasks)!=22 or [i['task_index'] for i in tasks]!=list(range(22)):raise RuntimeError('Invalid task indices')
 for task in tasks:
  if sha(task['original_result_path'])!=task['original_result_sha256']:raise RuntimeError('Original review result changed: '+str(task['target_id']))
  if not task['candidates']:raise RuntimeError('Empty candidate '+str(task['target_id']))
  for side in ('left','right'):
   for neighbor in task['neighbors'][side]:
    if sha(neighbor['result_path'])!=neighbor['result_sha256']:
     raise RuntimeError('Neighbor anchor result modified: '+str(neighbor['target_id']))
 ref=get_ref(paths['ref'])
 targets,original,science_obj=original_results(paths,ref,science)
 for task in tasks:
  tid=task['target_id']
  if original[tid]['data']['status']!=task['original_status']:raise RuntimeError('Original status changed')
 print('[PREFLIGHT OK] V2 frozen + 1978 passes + 22 reviews; inputs SHA verified; science imports=',science)
 return tasks,targets,original,science_obj,ref

def assess_neighbors(t,root):
 z=complex(root['cr'],root['ci']);out={}
 for side in ('left','right'):
  rows=t['neighbors'][side]
  out[side]=[{'target_id':r['target_id'],'alpha_gap':abs(r['alpha']-t['alpha']),
    'eigenvalue_distance':abs(complex(r['cr'],r['ci'])-z)} for r in rows]
 return out

def run_task(paths,index):
 tasks,targets,original,science,ref=preflight(paths,True)
 if not 0<=index<len(tasks):raise RuntimeError('Task index outside 0..21')
 t=tasks[index];tid=t['target_id'];point=targets[tid]
 folder=paths['out']/'results'/f'task_{index:03d}'
 if folder.exists():raise RuntimeError('Refusing to overwrite existing task dir '+str(folder))
 folder.mkdir(parents=True,exist_ok=False)
 prod=json.loads((paths['p1']/'code/configs/production/classical/dense_supersonic_campaign_config.json').read_text())
 if abs(float(prod['ci_upper'])-.2)>1e-10:raise RuntimeError('Unexpected historical ci_upper')
 prod=dict(prod,ci_upper=.5)
 # No V2 baseline rewrite; all candidate modes live in this V3 task directory.
 blumen_curves={name:ref.read_curves(paths['blumen']/(name+'_datasets.csv'),name) for name in ('cr','ci')}
 records=[]
 for j,c in enumerate(t['candidates']):
  directory=folder/f'candidate_{j:02d}'
  directory.mkdir(parents=True,exist_ok=False)
  row={'target_id':tid,'Mach':t['Mach'],'alpha':t['alpha'],'seed_cr':c['cr'],'seed_ci':c['ci'],
     'seed_method':'original_V2_accepted_root:'+c['source'],'seed_alpha_gap':0.}
  try:
   result=ref.run_point(row,science,prod,directory)
   result['branch_policy']='Local confirmation of original V2 accepted root; no automatic Blumen branch identification'
   rec={'candidate_index':j,'original_candidate':c,'numerical_modal_status':result['status'],
      'reasons':result.get('reasons',[]),'local_result':result,'neighbor_evidence':assess_neighbors(t,result.get('root') or c),
      'physically_identified_as_Blumen_branch':False}
   root=result.get('root')
   if root is not None:
    rec['blumen']={}
    for name,curves in blumen_curves.items():
     est,coverage=ref.blumen_estimate(curves,float(t['Mach']),float(t['alpha']))
     delta=abs(float(root[name])-est) if est is not None else None
     rec['blumen'][name]={'coverage':coverage,'estimate':est,'absolute_error':delta,
       'physical_agreement':'PASS' if delta is not None and delta<1.e-2 else
       ('REVIEW_DISCREPANCY' if delta is not None else 'NOT_EVALUABLE')}
  except Exception as e:
   rec={'candidate_index':j,'original_candidate':c,'numerical_modal_status':'EXECUTION_EXCEPTION',
      'reasons':[f'{type(e).__name__}: {e}'],'traceback':traceback.format_exc(),
      'physically_identified_as_Blumen_branch':False}
  records.append(rec)
  write_once(directory/'CANDIDATE_RESULT.json',js(rec))
  print('[V3 CANDIDATE]',tid,j,rec['numerical_modal_status'],rec['reasons'][:2],flush=True)
 summary={'version':VERSION,'target_id':tid,'Mach':t['Mach'],'alpha':t['alpha'],'original_status':t['original_status'],
  'candidate_count':len(records),'numerical_modal_screen_pass':sum(r['numerical_modal_status']=='SCREEN_PASS' for r in records),
  'branch_certified':False,'candidate_results':[f'candidate_{j:02d}/CANDIDATE_RESULT.json' for j in range(len(records))]}
 write_once(folder/'RESULT.json',js(summary))
 write_once(folder/'DONE.json',js({'version':VERSION,'task_index':index,'target_id':tid,'status':'COMPLETED_WITH_BRANCH_REVIEW'}))
 print('[V3 DONE]',index,'target',tid,'screened',summary['numerical_modal_screen_pass'],'/',len(records),flush=True)

def summarize(paths):
 tasks,targets,original,_,ref=preflight(paths,False)
 report=[];missing=[];c=Counter()
 for t in tasks:
  folder=paths['out']/'results'/f"task_{t['task_index']:03d}"
  if not (folder/'DONE.json').is_file() or not (folder/'RESULT.json').is_file():
   missing.append(t['task_index']);continue
  result=json.loads((folder/'RESULT.json').read_text())
  if result['target_id']!=t['target_id']:raise RuntimeError('Task result misassigned')
  c['task_done']+=1;c['candidate_total']+=result['candidate_count']
  c['candidate_numeric_pass']+=result['numerical_modal_screen_pass']
  if result['numerical_modal_screen_pass']>0:c['targets_with_numeric_candidate']+=1
  if result['numerical_modal_screen_pass']==0:c['targets_without_numeric_candidate']+=1
  report.append({'task_index':t['task_index'],'target_id':t['target_id'],'Mach':t['Mach'],'alpha':t['alpha'],
    'num_candidates':result['candidate_count'],'numeric_screen_pass':result['numerical_modal_screen_pass'],
    'branch_certified':False,'status':'NUMERIC_CANDIDATE_BRANCH_REVIEW' if result['numerical_modal_screen_pass'] else 'NUMERIC_REVIEW'})
 summary={'version':VERSION,'expected_tasks':22,'finished_tasks':c['task_done'],'missing_tasks':missing,
  'original_v2_screen_pass_unchanged':1978,'recovered_targets_numeric_only':c['targets_with_numeric_candidate'],
  'not_numeric_recovered':c['targets_without_numeric_candidate'],'candidate_count':c['candidate_total'],
  'candidate_numeric_modal_pass':c['candidate_numeric_pass'],
  'blumen_branch_newly_certified':0,
  'status':'TARGETED_DIAGNOSTIC_NOT_FINAL_REF2000_CERTIFICATE',
  'limitations':['Candidate seed may represent a different eigenbranch from the historical Blumen-branch predictor',
    'Same shooting formulation and two modal resolutions; not independent global branch proof',
    'No automatic replacement of the 22 original V2 failures or of 1978 screened points']}
 out=paths['out'];write_once(out/'V3_RECOVERY_SUMMARY_COMPLETE_22.json',js(summary))
 buf=io.StringIO();w=csv.DictWriter(buf,fieldnames=['task_index','target_id','Mach','alpha','num_candidates','numeric_screen_pass','branch_certified','status']);w.writeheader();w.writerows(report)
 write_once(out/'V3_RECOVERY_TABLE_COMPLETE_22.csv',buf.getvalue())
 print('[SUMMARY]',js(summary))
 return 0 if not missing else 2

def main():
 p=argparse.ArgumentParser(description=__doc__)
 for name in ('ref','p1','v5','p2','blumen','out'):p.add_argument('--'+name,required=True,type=Path)
 g=p.add_mutually_exclusive_group(required=True)
 g.add_argument('--prepare',action='store_true');g.add_argument('--preflight',action='store_true')
 g.add_argument('--task-index',type=int);g.add_argument('--summarize',action='store_true')
 args=p.parse_args();paths={k:getattr(args,k).expanduser().resolve() for k in ('ref','p1','v5','p2','blumen','out')}
 for k in ('ref','p1','v5','p2','blumen'):
  if paths['out']==paths[k] or paths['out'] in paths[k].parents or paths[k] in paths['out'].parents:
   raise RuntimeError('Output overlaps frozen input '+k)
 if args.prepare:prepare(paths)
 elif args.preflight:preflight(paths,True)
 elif args.task_index is not None:run_task(paths,args.task_index)
 else:sys.exit(summarize(paths))
if __name__=='__main__':main()

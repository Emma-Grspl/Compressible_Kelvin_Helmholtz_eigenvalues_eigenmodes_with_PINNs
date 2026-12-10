#!/usr/bin/env python3
"""Focused P3-V3 diagnostics: upper-ci bound and coexisting spectral roots.

Never modifies the immutable P1/P2/P3/V2 files. Experimental solver ci_upper=0.5
is an in-memory DIAGNOSTIC override, not a relaxed convergence criterion.
"""
from __future__ import annotations
import argparse, csv, hashlib, importlib.util, json, math, os, sys, tempfile
from pathlib import Path

sys.dont_write_bytecode=True
VER='KH_SUP_P3_TWO_BRANCH_DIAG_V3'
SOURCE_REL={
 'p1_manifest':('p1','SOURCE_SHA256.json'),
 'production_config':('p1','code/configs/production/classical/dense_supersonic_campaign_config.json'),
 'v5_script':('v5','scripts/kh_sup_p1_robust_reaudit_v5.py'),
 'p3_script':('p3','scripts/kh_sup_p3_branch_modal_qual_v1.py'),
 'p2_table':('p2','P2_SCOUT_TABLE.csv'),
 'p3_manifest':('p3','P3_INPUT_SHA256.json'),
 'v2_manifest':('v2','V2_INPUT_SHA256.json'),
 'v2_group':('v2','V2_TASKS.json'),
 'v2_m1_05':('v2','results/task_001/BRIDGE_RESULT.json'),
 'v2_m1_10':('v2','results/task_002/BRIDGE_RESULT.json'),
}


def load(path):return json.loads(path.read_text(encoding='utf8'))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def dump(obj):return json.dumps(obj,indent=2,sort_keys=True,allow_nan=False,default=str)+'\n'

def write_new(path,data):
 path.parent.mkdir(parents=True,exist_ok=True)
 if path.exists():raise RuntimeError('Refusing overwrite: '+str(path))
 with tempfile.NamedTemporaryFile('w',encoding='utf8',dir=path.parent,delete=False,prefix='.'+path.name+'.') as f:
  f.write(dump(data));tmp=Path(f.name)
 os.replace(tmp,path)


def inputs(paths):
 ret={}
 for name,(folder,rel) in SOURCE_REL.items():
  p=paths[folder]/rel
  if not p.is_file():raise RuntimeError('Missing input: '+str(p))
  ret[name]=p
 return ret


def prepare(paths):
 for k in ('p1','v5','p2','p3','v2'):
  if paths['out']==paths[k] or paths['out'] in paths[k].parents or paths[k] in paths['out'].parents:
   raise RuntimeError('Output location overlaps frozen inputs')
 if (paths['out']/'INPUT_SHA256.json').exists():
  print('[INFO] Manifest exists. Not overwritten.');return
 v2=load(paths['v2']/'results/task_001/BRIDGE_RESULT.json')
 solved=[x for seg in v2['backward']['segments'] for x in seg['intermediate_steps'] if x['status']=='SOLVED']
 if not solved:raise RuntimeError('No backwards solved step in M=1.05 V2')
 last=solved[-1]
 if not(.115 < last['alpha'] < .125 and .195 < last['ci'] < .2):
  raise RuntimeError('The intended high-ci V2 branch seed changed; inspect data')
 v2b=load(paths['v2']/'results/task_002/BRIDGE_RESULT.json')
 other=next(x for x in v2b['backward']['endpoints'] if abs(float(x['alpha'])-.09)<1e-9)
 if not (.10 < other['ci'] < .12):raise RuntimeError('Unexpected alternative root for M1.10')
 p2root=next(x for x in csv.DictReader(open(paths['p2']/'P2_SCOUT_TABLE.csv'))
             if abs(float(x['Mach'])-1.1)<1e-9 and abs(float(x['alpha'])-.09)<1e-9)
 if not (.18<float(p2root['ci'])<.2):raise RuntimeError('Unexpected P2 M1.10 seed')
 manifest={'version':VER,'source_sha256':{key:sha(f) for key,f in inputs(paths).items()},
           'tasks':{'0':'M=1.05 upper-bound exploratory continuation',
                    '1':'M=1.10 two-root strict spectral and modal audit'},
           'experiment':{'ci_upper_default':0.2,'ci_upper_diagnostic':0.5},
           'limitations':'Both roots are anchored by earlier shooting trajectories; not global branch enumeration'}
 write_new(paths['out']/'INPUT_SHA256.json',manifest)
 print('[PREPARED] 2 tasks, exact input hashes recorded; no solves')


def verify(paths,science=False):
 manifest=load(paths['out']/'INPUT_SHA256.json')
 if manifest['version']!=VER:raise RuntimeError('Wrong version')
 for key,f in inputs(paths).items():
  if sha(f)!=manifest['source_sha256'][key]:raise RuntimeError('Input hash mismatch: '+str(f))
 cfg=load(paths['p1']/'code/configs/production/classical/dense_supersonic_campaign_config.json')
 if float(cfg['ci_upper'])!=.2:raise RuntimeError('Unexpected original upper bound')
 if science:
  src=paths['p3']/'scripts/kh_sup_p3_branch_modal_qual_v1.py'
  spec=importlib.util.spec_from_file_location('p3_v3_readonly',src)
  mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod)
  qual,campaign,audit,modal,settings=mod.load_science(paths['p1'],paths['v5'])
  assert all(n in settings for n in ('box_L50','strict_L50_refined','box_L60'))
  assert all(n in [x['id'] for x in qual['modal_settings']] for n in ('modal_nominal','modal_strict'))
  print('[OK] P1 hashes and frozen shooting/modal imports')
  return cfg,qual,campaign,audit,modal,settings
 print('[OK] P3-V3 input manifest hashes unchanged')
 return cfg


def solve(campaign,setting,cfg,m,a,z,tag):
 # Allows a robust finite-difference Jacobian, unchanged residual threshold.
 d=dict(cfg,linear_ci_diff_step=.02,log_ci_diff_step=.02,max_nfev=max(220,int(cfg.get('max_nfev',120))))
 variants=[('as_is',z.real,z.imag),('ci_plus',z.real,z.imag*1.002),
           ('ci_minus',z.real,z.imag*.998),('cr_plus',z.real+.002,z.imag),('cr_minus',z.real-.002,z.imag)]
 tries=[];accepted=[]
 for name,cr0,ci0 in variants:
  if ci0<=0 or ci0>=d['ci_upper'] or cr0<=-.2 or cr0>=1.2:
   tries.append({'name':name,'valid':False,'error':'seed outside bounds'});continue
  try:
   r=campaign.solve_once(Mach=m,alpha=a,seed_cr=cr0,seed_ci=ci0,settings=setting,
                         config=d,parameterization=campaign.solver_parameterization(ci0,d))
   valid=bool(r['accepted'] and r['optimizer_success'] and float(r['residual_norm'])<=1.e-8
            and r['ci']>0 and not r['active_lower_ci'] and not r['active_upper_ci'])
   t={'name':name,'valid':valid,'cr':float(r['cr']),'ci':float(r['ci']),
      'residual':float(r['residual_norm']),'nfev':int(r['optimizer_nfev']),
      'optimizer_message':r['optimizer_message'],'distance':abs(complex(r['cr'],r['ci'])-z)}
   tries.append(t)
   if valid: accepted.append(t)
  except Exception as e:tries.append({'name':name,'valid':False,'error':type(e).__name__+': '+str(e)})
 best=min(accepted,key=lambda r:(r['distance'],r['residual'])) if accepted else None
 return best,tries


def strict_three(campaign,settings,cfg,m,a,z):
 output={};bestvals={}
 for name in ('box_L50','strict_L50_refined','box_L60'):
  best,tries=solve(campaign,settings[name],cfg,m,a,z,name)
  output[name]={'selected':best,'attempts':tries}
  if best:bestvals[name]=complex(best['cr'],best['ci'])
 base=bestvals.get('box_L50');checks={}
 if base is not None:
  for name,q in bestvals.items():
   dr=abs(q.real-base.real);di=abs(q.imag-base.imag)
   checks[name]={'delta_cr':dr,'delta_ci':di,'relative_ci':di/max(abs(base.imag),1e-12),
      'provisional_pass':dr<=1e-7 and di<=1e-7 and di/max(abs(base.imag),1e-12)<=.005}
 confirmed=(len(bestvals)==3 and all(x['provisional_pass'] for x in checks.values()))
 return {'settings':output,'differences':checks,'strict_three_confirmed':confirmed},base


def modes(modal,audit,quality,cfg,m,a,z,files_prefix):
 import numpy as np
 import pandas as pd
 arrays={};metadata={};errors=[]
 for mc in quality['modal_settings']:
  if mc['id'] not in ('modal_nominal','modal_strict'):continue
  p=dict(cfg);p.update(mc)
  try:
   aout,meta=modal.reconstruct_mode(row=pd.Series({'alpha':a,'cr':z.real,'ci':z.imag,'matching_y':1.0}),Mach=m,config=p)
   arrays[mc['id']]=aout;metadata[mc['id']]=meta
   save=files_prefix.with_name(files_prefix.name+'_'+mc['id']+'.npz')
   if save.exists():raise RuntimeError('Refusing existing mode archive: '+str(save))
   np.savez_compressed(save,**aout)
  except Exception as e:errors.append({'setting':mc['id'],'error':type(e).__name__+': '+str(e)})
 comparisons=audit.modal_errors(arrays,quality) if 'modal_strict' in arrays else []
 matchgood=all(float(v['gamma_mismatch_at_match'])<=1.e-6 and v['mu_left']>0 and v['mu_right']>0 for v in metadata.values())
 nom=next((c for c in comparisons if c['modal_setting']=='modal_nominal'),None)
 return {'metadata':metadata,'comparisons':comparisons,'errors':errors,
         'provisional_modal_pass':len(arrays)==2 and matchgood and nom is not None and nom['p_rel_l2_core']<=1e-3}


def mode_overlap(files1,files2,limit=20.,n=2401):
 import numpy as np
 with np.load(files1,allow_pickle=False) as r1,np.load(files2,allow_pickle=False) as r2:
  y=np.linspace(-limit,limit,n)
  p=[]
  for z in (r1,r2):
   a=np.interp(y,z['y'],z['p_real'])+1j*np.interp(y,z['y'],z['p_imag'])
   a=a/max(np.linalg.norm(a),1e-300)
   p.append(a)
  overlap=float(abs(np.vdot(*p)))
  dist=float(np.linalg.norm(p[0]-p[1]*np.exp(-1j*np.angle(np.vdot(*p)))))
  return {'absolute_overlap':overlap,'phase_aligned_l2':dist,'grid_halfwidth':limit}


def task1(paths,science,dest):
 cfg,qual,campaign,audit,modal,settings=science
 with (paths['p2']/'P2_SCOUT_TABLE.csv').open(newline='') as f:
  p2=next(r for r in csv.DictReader(f) if abs(float(r['Mach'])-1.1)<1e-9 and abs(float(r['alpha'])-.09)<1e-9)
 backward=load(paths['v2']/'results/task_002/BRIDGE_RESULT.json')['backward']['endpoints']
 alt=next(r for r in backward if abs(float(r['alpha'])-.09)<1e-9)
 seeds={'P2_high_ci':complex(float(p2['cr']),float(p2['ci'])),
        'V2_backward_low_ci':complex(float(alt['cr']),float(alt['ci']))}
 results={}; roots={}
 for label,z in seeds.items():
  report,root=strict_three(campaign,settings,cfg,1.1,.09,z)
  if root is not None and abs(root-z)<=.01:
   if report['strict_three_confirmed']:
    report['modal']=modes(modal,audit,qual,cfg,1.1,.09,root,dest/label)
   else:report['modal']={'not_run':'strict 3-resolution check not confirmed'}
   roots[label]=root
  else:report['modal']={'not_run':'no L50 root in expected 0.01 spectral neighborhood'}
  report['initial']={'cr':z.real,'ci':z.imag}
  report['root']={'cr':root.real,'ci':root.imag} if root is not None else None
  results[label]=report
  print(f'[M1.10] {label} strict={report["strict_three_confirmed"]} root={report["root"]}',flush=True)
 if len(roots)==2:
  labels=list(roots)
  z0,z1=(roots[k] for k in labels)
  results['two_root_comparison']={'delta_cr':abs(z0.real-z1.real),'delta_ci':abs(z0.imag-z1.imag),
                                   'separate_eigenvalues':abs(z0-z1)>1e-2}
  f0=dest/(labels[0]+'_modal_strict.npz');f1=dest/(labels[1]+'_modal_strict.npz')
  if f0.exists() and f1.exists():results['two_root_comparison']['modal_overlap']=mode_overlap(f0,f1)
 write_new(dest/'RESULT.json',{'version':VER,'task':1,'Mach':1.1,'alpha':.09,
           'ci_upper':cfg['ci_upper'],'roots':results,'certificate':False})


def task0(paths,science,dest):
 cfg,qual,campaign,audit,modal,settings=science
 trace=load(paths['v2']/'results/task_001/BRIDGE_RESULT.json')['backward']
 solved=[s for seg in trace['segments'] for s in seg['intermediate_steps'] if s['status']=='SOLVED']
 last=solved[-1];a=float(last['alpha']);z=complex(float(last['cr']),float(last['ci']))
 oldcfg=dict(cfg);cfg=dict(cfg,ci_upper=.5)  # only experimental runtime override
 log=[{'alpha':a,'cr':z.real,'ci':z.imag,'status':'P3_V2_START','ci_upper':.5}]
 current_a=a;target=.05;h=.003;fails=0
 while current_a-target>1e-10 and len(log)<300:
  step=min(h,current_a-target);next_a=current_a-step
  best,tries=solve(campaign,settings['box_L50'],cfg,1.05,next_a,z,'expanded_ci')
  if best is not None and best['distance']<=.025:
   z=complex(best['cr'],best['ci']);current_a=next_a
   log.append({'alpha':current_a,'cr':z.real,'ci':z.imag,'status':'SOLVED','h':step,
               'residual':best['residual'],'distance':best['distance'],'chosen_seed':best['name'],'attempts':tries})
   h=min(.005,step*1.4)
   print(f'[M1.05] alpha={current_a:.8f} ci={z.imag:.9f} cr={z.real:.9f}',flush=True)
  else:
   log.append({'alpha':next_a,'status':'STEP_REJECTED','h':step,'last_success_alpha':current_a,
               'best_residual':min((v['residual'] for v in tries if 'residual' in v),default=None),
               'accepted_not_close':sum(1 for v in tries if v.get('valid') and v.get('distance',1e9)>.025), 'attempts':tries})
   fails+=1
   if step<=.0001:
    print('[M1.05] cannot advance even with expanded ci bound',flush=True);break
   h=step/2
 reached=(current_a-target)<=1e-10
 # Save the whole path even when the continuation breaks.
 write_new(dest/'CONTINUATION.json',{'version':VER,'Mach':1.05,'initial_alpha':a,
          'ci_upper_historical':oldcfg['ci_upper'],'ci_upper_diagnostic':cfg['ci_upper'],
          'last_alpha':current_a,'target_alpha':target,'reached_target':reached,
          'path':log,'not_a_certificate':True})
 successful=[r for r in log if r['status'] in ('SOLVED','P3_V2_START')]
 points=[]
 if successful:
  candidates=[successful[0],successful[-1]]
  above=next((r for r in successful if r['ci']>.2),None)
  if above is not None:candidates.append(above)
  for t in (.115,.1,.075):
   candidates.append(min(successful,key=lambda r:abs(r['alpha']-t)))
  seen=set()
  for r in candidates:
   key=round(r['alpha'],10)
   if key in seen:continue
   seen.add(key)
   sr,zref=strict_three(campaign,settings,cfg,1.05,r['alpha'],complex(r['cr'],r['ci']))
   item={'alpha':r['alpha'],'previous_ci':r['ci'],'previous_cr':r['cr'],'spectral':sr}
   if zref is not None and sr['strict_three_confirmed'] and (key==round(successful[-1]['alpha'],10)):
    item['modal']=modes(modal,audit,qual,cfg,1.05,r['alpha'],zref,dest/'M105_extended_terminal')
   points.append(item)
 highroot=complex(successful[-1]['cr'],successful[-1]['ci'])
 with (paths['p2']/'P2_SCOUT_TABLE.csv').open(newline='') as f:
  p2=next(r for r in csv.DictReader(f) if abs(float(r['Mach'])-1.05)<1e-9 and abs(float(r['alpha'])-.05)<1e-9)
 p2z=complex(float(p2['cr']),float(p2['ci']))
 result={'version':VER,'task':0,'Mach':1.05,'ci_upper_historical':oldcfg['ci_upper'],
         'ci_upper_diagnostic':cfg['ci_upper'],'reached_alpha_0p05':reached,
         'ever_exceeded_original_ci_upper':any(r['ci']>.2 for r in successful),
         'p2_alpha_0p05_root':{'cr':p2z.real,'ci':p2z.imag},'checkpoints':points,
         'terminal_root':{'cr':highroot.real,'ci':highroot.imag},
         'terminal_delta_ci_P2':abs(highroot.imag-p2z.imag) if reached else None,
         'certificate':False}
 write_new(dest/'RESULT.json',result)
 print('[M1.05] reached=',reached,'above_ci_0p2=',result['ever_exceeded_original_ci_upper'],flush=True)


def summarize(paths):
 for i in (0,1):
  p=paths['out']/f'results/task_{i:03d}/RESULT.json'
  if not p.exists():print(f'[PENDING] task {i}');continue
  obj=load(p)
  if i==0:
   print('[M1.05] target reached:',obj['reached_alpha_0p05'],'ever >0.2:',obj['ever_exceeded_original_ci_upper'],
         'terminal:',obj['terminal_root'],'delta_ci P2:',obj['terminal_delta_ci_P2'])
  else:
   for name,data in obj['roots'].items():
    if name=='two_root_comparison':print('[M1.10] root separation:',data);continue
    print('[M1.10]',name,'root=',data['root'],'strict=',data['strict_three_confirmed'],
          'modal=',data['modal'].get('provisional_modal_pass'))


def main():
 pa=argparse.ArgumentParser(description=__doc__)
 for n in ('p1','v5','p2','p3','v2','out'):pa.add_argument('--'+n,required=True,type=Path)
 act=pa.add_mutually_exclusive_group(required=True)
 act.add_argument('--prepare',action='store_true');act.add_argument('--preflight',action='store_true')
 act.add_argument('--task-index',type=int);act.add_argument('--summarize',action='store_true')
 a=pa.parse_args()
 paths={n:getattr(a,n).resolve() for n in ('p1','v5','p2','p3','v2','out')}
 if a.prepare:prepare(paths);return 0
 if a.summarize:verify(paths);summarize(paths);return 0
 if a.preflight:verify(paths,science=True);print('[OK] V3 PREFLIGHT PASSED');return 0
 if a.task_index not in (0,1):raise RuntimeError('Only task 0 or 1 supported')
 science=verify(paths,science=True)
 dest=paths['out']/f'results/task_{a.task_index:03d}'
 if dest.exists():raise RuntimeError('Refuse to overwrite task result folder: '+str(dest))
 dest.mkdir(parents=True)
 if a.task_index==0:task0(paths,science,dest)
 else:task1(paths,science,dest)
 write_new(dest/'DONE.json',{'version':VER,'task':a.task_index,'scientific_complete':True,'does_not_certify':True})
 print('[DONE]',dest,flush=True)
 return 0

if __name__=='__main__':
 try:sys.exit(main())
 except Exception as e:
  import traceback
  traceback.print_exc()
  sys.exit(1)

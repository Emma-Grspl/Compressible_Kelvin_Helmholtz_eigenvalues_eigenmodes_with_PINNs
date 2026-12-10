#!/usr/bin/env python3
"""Frozen-source supersonic KH 5-expert *pilot-first* single-factor campaign.

No new classical labels. Never touch original checkpoints, source tasks, REF2000,
or historical trainers. One independent factor per treatment. Existing SHA-pinned controls are reused.
PINN_05 retains exactly 19 original full-label anchors.

Stages: prepare, smoke, status, run --phase pilot|train --index 0..5.
No automatic approval or promotion. S8 provisional, REF2000 development only.
"""
from __future__ import annotations
import argparse, csv, hashlib, importlib.util, json, os, sys, copy, subprocess, math
from collections import defaultdict
from pathlib import Path

NAME='KH_SUP_LASTDAY_ABLATIONS_V1'
# Stable array order. Do not infer this order from filesystem listing.
SPEC=[
 {'name':'P01_LR_HALF','parent':'PINN_01','control':'L01_N160_C','dataset_source':'candidate','intervention':'joint_lr_half'},
 {'name':'P01_MODAL_KQ_X2','parent':'PINN_01','control':'L01_N160_C','dataset_source':'candidate','intervention':'modal_kappa_q_x2'},
 {'name':'P02_LR_HALF','parent':'PINN_02','control':'L02_H2A_A','dataset_source':'candidate','intervention':'joint_lr_half'},
 {'name':'P02_LR_QUARTER','parent':'PINN_02','control':'L02_H2A_A','dataset_source':'candidate','intervention':'joint_lr_quarter'},
 {'name':'P04_LR_HALF','parent':'PINN_04','control':'L04_N120_A','dataset_source':'candidate','intervention':'joint_lr_half'},
 {'name':'P05_LR_HALF','parent':'PINN_05','control':'D_PINN_05','dataset_source':'source','intervention':'joint_lr_half'},
 {'name':'P07_LR_QUARTER','parent':'PINN_07','control':'D_PINN_07','dataset_source':'candidate','intervention':'joint_lr_quarter'},
 {'name':'P07_LR_075','parent':'PINN_07','control':'D_PINN_07','dataset_source':'candidate','intervention':'joint_lr_075'},
]

SCHEDULES={
 'base':(2e-4,1e-4,5e-5,5e-5),
 'slow':(1e-4,7e-5,2.5e-5,2.5e-5),
 'modal':(1.5e-4,1.5e-4,4e-5,7e-5),
}
PILOT=(3,3,3)
FULL=(2000,4000,4000)

def req(c,msg):
 if not c:raise RuntimeError('STOP: '+str(msg))
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def load(p):return json.loads(Path(p).read_text())
def csvread(p):
 with Path(p).open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def dumpnew(p,x):
 with Path(p).open('x') as f:json.dump(x,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
def verify(item,label):
 req({'path','sha256'}<=set(item),label+' missing path/SHA')
 p=Path(item['path']);req(p.is_file(),label+' missing '+str(p))
 req(sha(p)==item['sha256'],label+' SHA DRIFT '+str(p));return p

def mod(path,name):
 sp=importlib.util.spec_from_file_location(name,str(path));req(sp and sp.loader,'bad source spec '+str(path))
 x=importlib.util.module_from_spec(sp);sys.modules[name]=x;sp.loader.exec_module(x);return x

def source_index_checks(ds,idx,name,expected):
 d=csvread(ds);ix=csvread(idx)
 def truth(v):return str(v).strip().lower() in ('true','1','yes','1.0')
 active=[r for r in d if r['mach_split'].lower()=='train' and truth(r['usable_as_training_anchor'])]
 req(len(active)==expected,name+' exact complete anchor count drift')
 def key(r):return (round(float(r['Mach']),9),round(float(r['alpha']),9))
 keys=[key(r) for r in active];req(len(set(keys))==len(keys),name+' duplicate anchors')
 ind=defaultdict(list)
 for r in ix:ind[key(r)].append(r)
 for r in active:
  q=ind[key(r)]
  req(len(q)==1,name+' missing/ambiguous modal anchor '+str(key(r)))
  z=q[0]
  req(abs(float(z['cr'])-float(r['cr']))<=1e-8 and
      abs(float(z['ci'])-float(r['ci']))<=1e-8,
      name+' modal/spectral eigenvalue mismatch '+str(key(r)))
  for field,hfield in [('mode_npz','mode_npz_sha256'),('source_result','source_result_sha256')]:
   if z.get(field) or z.get(hfield):
    p=Path(z.get(field,''));req(p.is_file() and z.get(hfield) and sha(p)==z[hfield],
                              name+' full classical provenance mismatch '+field+' '+str(key(r)))
 return len(active),len({x[0] for x in keys})

def fixed_inputs(s8,audit):
 pre=audit/'PREFLIGHT_MANIFEST.json';req(pre.is_file(),'preflight manifest missing')
 pref=load(pre)
 req(pref['protocol']=='KH_SUP_FOCUS5_GLOBAL_PREFLIGHT_V1','wrong preflight')
 req((audit/'CANDIDATE_TRAINING_PROVENANCE.csv').is_file(),'preflight training report missing')
 for fname,expect in pref['outputs'].items():
  p=audit/fname;req(p.is_file() and sha(p)==expect,'preflight output drift '+fname)
 mpath=s8/'MANIFEST_S8.json';m=load(mpath)
 req(sha(mpath)==pref['source_s8_manifest']['sha256'],'S8 manifest changed')
 rpath=s8/'REPORT_RECONCILED_V1/REPORT_S8.json'
 req(sha(rpath)==pref['source_reconciled_report']['sha256'],'S8 report changed')
 tasks={t['name']:t for t in m['tasks']}
 controls={z['control'] for z in SPEC}
 req(controls<=set(tasks),'missing control candidate')
 provenance={r['candidate']:r for r in csvread(audit/'CANDIDATE_TRAINING_PROVENANCE.csv')}
 req(controls<=set(provenance),'candidate provenance not in preflight')
 return pref,m,tasks,provenance

def check_source(t, provenance):
 p=Path(t['task_path'])
 req(p.is_file() and sha(p)==t['task_sha256'],'source TASK SHA changed')
 tt=load(p)
 req(tt['name']==t['name'] and tt['parent']==t['parent'],'source TASK ID changed')
 req(Path(t['checkpoint']).is_file() and sha(t['checkpoint'])==t['checkpoint_sha256'],'control checkpoint drift')
 assert provenance['checkpoint_sha256']==t['checkpoint_sha256']
 for key in ('config','dataset','index','trainer'):verify(tt['inputs'][key],tt['name']+' '+key)
 for key in ('config','dataset','index','trainer'):
  pp=Path(tt['source'][key]);req(pp.is_file() and sha(pp)==tt['source']['hashes'][key],
                                'ancestral source SHA drift '+tt['name']+' '+key)
 return tt

def apply_change(config, entry):
 change={}
 def replace(path,new):
  v=config
  for k in path[:-1]:v=v[k]
  old=v[path[-1]]
  req(type(old) in (float,int),'non numeric config field '+str(path))
  req(math.isfinite(float(old)) and float(old)>0,'nonpositive config field '+str(path))
  v[path[-1]]=new
  change['.'.join(path)]={'old':old,'new':new}
 kind=entry['intervention']
 if kind=='spectral_width_x1p5':
  old=int(config['model']['spectral_width'])
  new=int(math.ceil(1.5*old/16))*16
  req(new>old and new<=768,'spectral width out of safe tested bound')
  replace(['model','spectral_width'],new)
 elif kind in ('modal_kappa_q_x3','modal_kappa_q_x2'):
  for k in ('modal_kappa','modal_q'):
   old=float(config['loss_weights'][k]);replace(['loss_weights',k],(2 if kind.endswith('_x2') else 3)*old)
 elif kind=='spectral_loss_x1p5':
  old=float(config['loss_weights']['spectral']);replace(['loss_weights','spectral'],1.5*old)
 elif kind in ('joint_lr_half','joint_lr_quarter','joint_lr_075','control'):pass
 else:raise RuntimeError('unknown ablation '+kind)
 return change

def schedule_for(entry,control):
 sch=control['schedule'];req(sch in SCHEDULES,'unrecognized schedule '+sch)
 lr=list(SCHEDULES[sch]);notes={}
 if entry['intervention'] in ('joint_lr_half','joint_lr_quarter','joint_lr_075'):
  fraction={'joint_lr_half':.5,'joint_lr_quarter':.25,'joint_lr_075':.75}[entry['intervention']]
  for i,key in ((2,'joint_spectral_lr'),(3,'joint_modal_lr')):
   old=lr[i];lr[i]=old*fraction;notes[key]={'old':old,'new':lr[i]}
 return lr,notes

def prepare(a):
 s8=a.s8.resolve();audit=a.audit.resolve();out=a.out.resolve()
 req(not out.exists(),'refusing to overwrite '+str(out))
 pref,m,tasks,provenance=fixed_inputs(s8,audit)
 new=[]
 for entry in SPEC:
  t=tasks[entry['control']];req(t['parent']==entry['parent'],'control parent disagreement')
  original=check_source(t,provenance[entry['control']])
  use=entry['dataset_source']
  if use=='candidate':
   inputs={k:original['inputs'][k] for k in ('config','dataset','index','trainer')}
   n=int(original['n_anchors'])
   seed=int(original['seed'])
  else:
   inputs={k:{'path':str(original['source'][k]),'sha256':original['source']['hashes'][k]}
           for k in ('config','dataset','index','trainer')}
   # original source dataset includes *only* full original anchors
   n=sum(r['mach_split'].lower()=='train' and
          r['usable_as_training_anchor'].lower() in ('true','1','yes','1.0')
          for r in csvread(inputs['dataset']['path']))
   seed=int(original['seed'])
  for k,v in inputs.items():verify(v,entry['name']+' '+k)
  nn,nmach=source_index_checks(inputs['dataset']['path'],inputs['index']['path'],entry['name'],n)
  cfg=load(inputs['config']['path']);req(int(cfg['n_modal_anchors'])==n and int(cfg['n_spectral_anchors'])==n,
                                         entry['name']+' unpaired supervision counts')
  cfg=copy.deepcopy(cfg)
  cfg['dataset_file']=inputs['dataset']['path'];cfg['modal_reference_index']=inputs['index']['path']
  # Match MEGA's explicit strict full-label training split. For candidate
  # configs this is a no-op; for the P05 original-source pair it fixes the
  # exact identical training policy shared by CONTROL and WIDTH.
  if use=='source':
   active=[r for r in csvread(inputs['dataset']['path'])
           if r['mach_split'].strip().lower()=='train' and
           str(r['usable_as_training_anchor']).strip().lower() in ('true','1','yes','1.0')]
   req('split_policy' in cfg,'source config split_policy missing')
   cfg['split_policy']['train']=sorted({float(r['Mach']) for r in active})
   cfg['split_policy']['validation']=[]
   cfg['split_policy']['test']=[]
  cfg['use_spectral_supervision']=True
  cfg['use_modal_supervision']=True
  cfg['seed']=seed
  cfg['experiment']=NAME+'_'+entry['name']
  cfg['output_dir']=str((out/'runs'/entry['name']).resolve())
  changes=apply_change(cfg,entry)
  rates,lrchanges=schedule_for(entry,original)
  task={'name':entry['name'],'parent':entry['parent'],'control':entry['control'],
        'dataset_source':use,'intervention':entry['intervention'],'n_full_anchors':n,
        'distinct_Mach':nmach,'seed':seed,'source_megacampaign':str(Path(t['campaign_root']).resolve()),
        'control_task':{'path':t['task_path'],'sha256':t['task_sha256']},
        'control_checkpoint':{'path':t['checkpoint'],'sha256':t['checkpoint_sha256']},
        'inputs':inputs,'config_changes':changes,'learning_rates':rates,'learning_rate_changes':lrchanges,
        'steps_pilot':list(PILOT),'steps_full':list(FULL),'status':'UNTRAINED',
        'note':'same seed/source as control (PINN05 has paired control); full classical triplets only; provisional S8 development; no promotion'}
  new.append((entry,task,cfg))
 # P05 uses the original 19-anchor source dataset, exactly as V1's
 # P05_BASE_CONTROL; exact pairing is checked again by the evaluator.
 req(sum(int(t['n_full_anchors'])==19 for e,t,c in new if e['name']=='P05_LR_HALF')==1,
     'P05 exact original 19 full anchors not verified')
 # All checks pass; create versioned append-only directory and config inputs.
 out.mkdir(parents=True,exist_ok=False)
 (out/'tasks').mkdir()
 for en,task,cfg in new:
  fd=out/'tasks'/en['name'];fd.mkdir()
  cp=fd/'config.json';dumpnew(cp,cfg)
  task['config']={'path':str(cp),'sha256':sha(cp)}
  dumpnew(fd/'TASK.json',task)
 manifest={'protocol':NAME,'science_status':'PILOT_FIRST_NO_PROMOTION_REF2000_DEV_S8_PROVISIONAL',
           'source_s8':{'path':str(s8/'MANIFEST_S8.json'),'sha256':sha(s8/'MANIFEST_S8.json')},
           'source_preflight':{'path':str(audit/'PREFLIGHT_MANIFEST.json'),'sha256':sha(audit/'PREFLIGHT_MANIFEST.json')},
           'reference_experiment_order':[e['name'] for e in SPEC],
           'tasks':{en['name']:{'path':str(out/'tasks'/en['name']/'TASK.json'),
                                'sha256':sha(out/'tasks'/en['name']/'TASK.json')}
                    for en,_,_ in new},
           'n_experiments':len(SPEC),'n_parents':5,'n_new_classical_anchors':0,
           'no_promotion':True,'submit_pilot_before_full':True}
 dumpnew(out/'PLAN.json',manifest)
 for i,en in enumerate(SPEC):
  t=load(out/'tasks'/en['name']/'TASK.json')
  print('FOCUS_ABLATION_PREPARED',i,en['name'],'PARENT',en['parent'],'ANCHORS',t['n_full_anchors'],
        'SEED',t['seed'],'INTERVENTION',en['intervention'],flush=True)
 print('LASTDAY_ABLATION_PREPARE_PASS 5 PARENTS 8 PILOT TASKS 0 NEW CLASSICAL ANCHORS')
 print('OUTPUT',out)

def checkplan(out):
 p=out/'PLAN.json';req(p.is_file(),'PLAN missing; execute --stage prepare')
 man=load(p);req(man['protocol']==NAME,'wrong protocol')
 verify(man['source_s8'],'S8 manifest');verify(man['source_preflight'],'global preflight')
 req(man['reference_experiment_order']==[z['name'] for z in SPEC],'array order drift')
 req(len(man['tasks'])==len(SPEC),'task inventory drift')
 return man

def checktask(out,task):
 man=checkplan(out);req(task in man['tasks'],'unknown experiment '+task)
 t=load(verify(man['tasks'][task],task+' task'))
 assert t['name']==task and t['status']=='UNTRAINED'
 for k in ('config','dataset','index','trainer'):verify(t['inputs'][k],task+' '+k)
 cp=verify(t['config'],task+' experimental config')
 cfg=load(cp);req(cfg['seed']==t['seed'] and cfg['dataset_file']==t['inputs']['dataset']['path'],task+' config seed/dataset drift')
 req(cfg['modal_reference_index']==t['inputs']['index']['path'],task+' config modal index drift')
 req(int(cfg['n_modal_anchors'])==int(cfg['n_spectral_anchors'])==t['n_full_anchors'],task+' supervised count drift')
 req(cfg.get('use_modal_supervision') is True and cfg.get('use_spectral_supervision') is True,
     task+' missing paired spectral/modal supervision')
 # Recompute structural factor modifications strictly on the pinned base config.
 orig=load(t['inputs']['config']['path']);base=copy.deepcopy(orig)
 base['dataset_file']=t['inputs']['dataset']['path'];base['modal_reference_index']=t['inputs']['index']['path']
 if t['dataset_source']=='source':
  active=[r for r in csvread(t['inputs']['dataset']['path'])
          if r['mach_split'].strip().lower()=='train' and
          str(r['usable_as_training_anchor']).strip().lower() in ('true','1','yes','1.0')]
  req('split_policy' in base,'source config split_policy missing')
  base['split_policy']['train']=sorted({float(r['Mach']) for r in active})
  base['split_policy']['validation']=[]
  base['split_policy']['test']=[]
 base['use_spectral_supervision']=True
 base['use_modal_supervision']=True
 base['seed']=t['seed'];base['experiment']=NAME+'_'+task
 base['output_dir']=str((out/'runs'/task).resolve())
 entry=next(z for z in SPEC if z['name']==task)
 ch=apply_change(base,entry);req(ch==t['config_changes'] and base==cfg,task+' unapproved config changes')
 ctask=load(verify(t['control_task'],task+' control task'))
 req(sha(t['control_checkpoint']['path'])==t['control_checkpoint']['sha256'],task+' original control checkpoint drift')
 n,nmach=source_index_checks(t['inputs']['dataset']['path'],t['inputs']['index']['path'],task,t['n_full_anchors'])
 req(nmach==t['distinct_Mach'],task+' Mach anchor count drift')
 rates,mods=schedule_for(entry,ctask)
 req(rates==t['learning_rates'] and mods==t['learning_rate_changes'],task+' learning rate change drift')
 return t,ctask,cfg

def runtime(out,t,ctask):
 import torch
 root=Path(t['source_megacampaign']);mega_plan=load(root/'PLAN.json')
 mega_script=Path(mega_plan['script'])
 req(mega_script.is_file() and sha(mega_script)==mega_plan['script_sha256'],t['name']+' MEGA launcher SHA drift')
 mega=mod(mega_script,'focus_megav1_'+t['name'])
 # MEGA's SHA checked adapter sets up the original historical Python package.
 _,hist,pkg=mega.runtime(root,ctask)
 n160=Path(mega_plan['n160'])
 modname='focus_model_'+t['name']
 trainer=hist.get_module(t['inputs']['trainer']['path'],modname)
 return trainer,hist,pkg,root,n160

def smoke(a):
 import torch
 out=a.out.resolve();man=checkplan(out)
 for z in SPEC:
  name=z['name'];t,orig,cfg=checktask(out,name)
  mark=out/'tasks'/name/'SMOKE_PASS.json'
  if mark.exists():
   x=load(mark);req(x.get('task_sha256')==man['tasks'][name]['sha256'],'stale smoke '+name)
   print('FOCUS_ABLATION_SMOKE_ALREADY_PASS',name);continue
  module,hist,pkg,root,n160=runtime(out,t,orig)
  ds=module.load_dataset(cfg)
  model=module.build_model(cfg).cpu().eval()
  machs,_=module.build_training_metadata(ds)
  spectra=module.load_spectral_targets(ds,machs,model,torch.device('cpu'))
  modes=module.load_all_modal_targets(cfg,ds,model,torch.device('cpu'))
  req(set(map(float,spectra))==set(map(float,modes)),name+' modal/spectral Mach sets mismatch')
  expected=defaultdict(int)
  for r in csvread(t['inputs']['dataset']['path']):
   if r['mach_split'].lower()=='train' and str(r['usable_as_training_anchor']).lower() in ('true','1','yes','1.0'):
    expected[(round(float(r['Mach']),6),round(float(r['alpha']),6))]+=1
  got=defaultdict(int)
  for mach,z in modes.items():
   for alpha in z['alpha'].reshape(-1).tolist():
    got[(round(float(mach),6),round(float(alpha),6))]+=1
  req(set(expected)==set(got),name+' missing modal supervised coordinates')
  req(all(n==128 for n in got.values()),name+' unexpected modal quadrature count')
  dumpnew(mark,{'task_sha256':man['tasks'][name]['sha256'],
                'n_classical_anchors':len(expected),'modal_samples':sum(got.values()),'no_new_anchors':True})
  print('FOCUS_ABLATION_SMOKE_PASS',name,'FULL_ANCHORS',len(expected),
        'MODAL_SAMPLES',sum(got.values()),flush=True)
 print('LASTDAY_ABLATION_ALL_SMOKE_PASS',len(SPEC),'/',len(SPEC))

def run(a):
 import torch
 req(os.getenv('SLURM_JOB_ID') and os.getenv('SLURM_ARRAY_TASK_ID'),'must execute from Slurm array')
 req(a.index is not None and 0<=a.index<len(SPEC),'bad array index')
 req(int(os.environ['SLURM_ARRAY_TASK_ID'])==a.index,'CLI and Slurm array index mismatch')
 req(torch.cuda.is_available(),'GPU not available')
 name=SPEC[a.index]['name'];out=a.out.resolve();man=checkplan(out)
 t,ctask,cfg=checktask(out,name)
 mark=out/'tasks'/name/'SMOKE_PASS.json'
 req(mark.is_file() and load(mark)['task_sha256']==man['tasks'][name]['sha256'],name+' smoke is missing/stale')
 if a.phase=='train':
  done=out/'pilot_runs'/name/'COMPLETE_ABLATION_V1.json'
  req(done.is_file() and load(done)['task_sha256']==man['tasks'][name]['sha256'],name+' pilot incomplete')
 dest=out/('pilot_runs' if a.phase=='pilot' else 'runs')/name
 req(not dest.exists(),'destination already exists; no overwrite '+str(dest))
 module,hist,pkg,root,n160=runtime(out,t,ctask)
 steps=PILOT if a.phase=='pilot' else FULL
 lr=t['learning_rates']
 cmd=[sys.executable,'-B',t['inputs']['trainer']['path'],
      '--config',t['config']['path'],'--output-dir',str(dest),
      '--device','cuda','--prefit-steps',str(steps[0]),'--modal-steps',str(steps[1]),
      '--joint-steps',str(steps[2]),'--spectral-lr',str(lr[0]),'--modal-lr',str(lr[1]),
      '--joint-spectral-lr',str(lr[2]),'--joint-modal-lr',str(lr[3]),
      '--n-interior','1024','--n-boundary','96','--print-every','1' if a.phase=='pilot' else '500']
 env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='10',MKL_NUM_THREADS='10',OPENBLAS_NUM_THREADS='1')
 env['PYTHONPATH']=str(root/'code')+os.pathsep+str(n160/'code')+os.pathsep+env.get('PYTHONPATH','')
 print('FOCUS_ABLATION_GPU_COMMAND',name,a.phase,' '.join(cmd),flush=True)
 r=subprocess.run(cmd,cwd=pkg,env=env)
 req(r.returncode==0,name+' GPU subprocess exit='+str(r.returncode))
 best=dest/'best_joint_checkpoint.pt';final=dest/'final_checkpoint.pt'
 req(best.is_file() and final.is_file(),name+' missing checkpoints')
 ck=torch.load(best,map_location='cpu',weights_only=False)
 req(ck.get('stage')=='joint',name+' best is not joint')
 model=module.build_model(cfg)
 model.load_state_dict(ck['model_state_dict'],strict=True)
 outcert={'protocol':NAME,'task':name,'phase':a.phase,
          'task_sha256':man['tasks'][name]['sha256'],
          'best_checkpoint_sha256':sha(best),'final_checkpoint_sha256':sha(final),
          'steps':list(steps),'classical_anchors':t['n_full_anchors'],
          'source_data_sha256':t['inputs']['dataset']['sha256'],
          'source_modal_index_sha256':t['inputs']['index']['sha256'],
          'source_trainer_sha256':t['inputs']['trainer']['sha256'],
          'no_promotion':True}
 dumpnew(dest/'COMPLETE_ABLATION_V1.json',outcert)
 print('LASTDAY_ABLATION_GPU_PASS',name,a.phase,'BEST_SHA',outcert['best_checkpoint_sha256'],flush=True)

def status(a):
 out=a.out.resolve();man=checkplan(out)
 for i,z in enumerate(SPEC):
  n=z['name'];t,orig,cfg=checktask(out,n)
  sm=out/'tasks'/n/'SMOKE_PASS.json';print('EXPERIMENT',i,n,
    'SMOKE','PASS' if sm.is_file() else 'MISSING',end=' ')
  for phase,dirname in (('PILOT','pilot_runs'),('TRAIN','runs')):
   p=out/dirname/n/'COMPLETE_ABLATION_V1.json'
   if p.is_file():
    d=load(p);valid=(d.get('task_sha256')==man['tasks'][n]['sha256'] and
                    (out/dirname/n/'best_joint_checkpoint.pt').is_file() and
                    sha(out/dirname/n/'best_joint_checkpoint.pt')==d['best_checkpoint_sha256'])
    print(phase,'PASS' if valid else 'SHA_FAIL',end=' ')
   else:print(phase,'PENDING',end=' ')
  print()
 print('LASTDAY_ABLATION_STATUS_COMPLETE')

def main():
 pa=argparse.ArgumentParser(description=__doc__)
 pa.add_argument('--stage',choices=['prepare','smoke','run','status'],required=True)
 pa.add_argument('--s8',type=Path)
 pa.add_argument('--audit',type=Path)
 pa.add_argument('--out',type=Path,required=True)
 pa.add_argument('--phase',choices=['pilot','train'],default='pilot')
 pa.add_argument('--index',type=int)
 a=pa.parse_args()
 if a.stage=='prepare':
  req(a.s8 is not None and a.audit is not None,'prepare requires --s8 --audit')
  prepare(a)
 elif a.stage=='smoke':smoke(a)
 elif a.stage=='run':run(a)
 else:status(a)

if __name__=='__main__':
 try:main()
 except Exception as exc:
  print(type(exc).__name__+': '+str(exc),file=sys.stderr)
  sys.exit(2)

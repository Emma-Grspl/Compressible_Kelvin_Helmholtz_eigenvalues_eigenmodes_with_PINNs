#!/usr/bin/env python3
"""SHA-pinned, append-only S5 + *provisional* S8 evaluation of six focus-5 ablations.

Uses historical S5 score() and historical S8 score_mode(), unchanged. No
training, reference solving, checkpoint promotion, or writes to frozen sources.
REF2000 was used for development; it is NOT an independent validation set.
Stages: selftest, prepare, worker --index 0..5, status, report.
"""
from __future__ import annotations
import argparse, csv, hashlib, importlib.util, json, math, sys
from collections import Counter, defaultdict
from pathlib import Path

NAME='KH_SUP_FOCUS5_S5S8_EVAL_V1'
EXPERIMENTS=[
 ('P01_WIDTH_X1P5','PINN_01','L01_N160_C'),
 ('P02_MODAL_KQ_X3','PINN_02','L02_H2A_A'),
 ('P04_SPECTRAL_X1P5','PINN_04','L04_N120_A'),
 ('P05_BASE_CONTROL','PINN_05','D_PINN_05'),
 ('P05_BASE_WIDTH_X1P5','PINN_05','D_PINN_05'),
 ('P07_JOINT_LR_HALF','PINN_07','D_PINN_07'),
]
EXPECTED_BASE={'PINN_01':13,'PINN_02':10,'PINN_04':13,'PINN_05':40,'PINN_07':160}
EXPECTED_N={'PINN_01':38,'PINN_02':32,'PINN_04':27,'PINN_05':49,'PINN_07':178}


def require(c,what):
 if not c:raise RuntimeError('STOP: '+str(what))

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()

def pin(path):
 p=Path(path).resolve();require(p.is_file(),'missing '+str(p))
 return {'path':str(p),'sha256':sha(p)}

def verify(info,what):
 require({'path','sha256'}<=set(info),what+' missing path/SHA')
 p=Path(info['path']);require(p.is_file() and sha(p)==info['sha256'],what+' SHA drift '+str(p))
 return p

def load(p):return json.loads(Path(p).read_text())

def read(p):
 with Path(p).open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def dump_new(p,x):
 with Path(p).open('x') as f:
  json.dump(x,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')

def csv_new(p,rows):
 require(rows,'no rows for '+str(p));keys=list(rows[0]);require(all(set(r)==set(keys) for r in rows),'nonuniform rows '+str(p))
 with Path(p).open('x',newline='') as f:
  w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)

def imported(path,name):
 spec=importlib.util.spec_from_file_location(name,str(path))
 require(spec and spec.loader,'cannot load '+str(path))
 obj=importlib.util.module_from_spec(spec);sys.modules[name]=obj;spec.loader.exec_module(obj)
 return obj

def source_manifest(out):
 man=load(out/'EVAL_PLAN.json')
 require(man['protocol']==NAME,'wrong protocol')
 for key in ('campaign_plan','campaign_source','s8_manifest','s8_reconciled','s8_provenance','s8_reconciled_pointwise',
             's5_worker','s8_scoring','s8_reference_choices','prior_pointwise','benchmark',
             's5_s8_eval_source','s8_mega_source','s5_scoring_source'):
  verify(man['sources'][key],key)
 old=load(man['sources']['s8_manifest']['path'])
 for key in ('worker_source','s8_source','reference_choices','prior_pointwise','benchmark','mega_source'):
  require(sha(old[key]['path'])==old[key]['sha256'],'original S8 dependency changed: '+key)
 camp=load(man['sources']['campaign_plan']['path'])
 require(camp['reference_experiment_order']==[x[0] for x in EXPERIMENTS],'campaign task order drift')
 for z in man['tasks']:
  verify(z['task'],z['name']+' task')
  verify(z['config'],z['name']+' config')
  verify(z['checkpoint'],z['name']+' ck')
  verify(z['complete'],z['name']+' complete')
  require(z['task']['sha256']==camp['tasks'][z['name']]['sha256'],z['name']+' parent task changed')
 return man

def prep(a):
 campaign=a.campaign.resolve();s8=a.s8.resolve();out=a.out.resolve()
 require(not out.exists(),'refusing to overwrite '+str(out))
 cs=Path(a.campaign_source).resolve()
 source=imported(cs,'focus_campaign_eval_prepare')
 camp=source.checkplan(campaign)
 s8man=load(s8/'MANIFEST_S8.json')
 require(s8man['protocol']=='KH_SUP_MEGA_24_PROVISIONAL_MODAL_S8_V1','wrong original S8')
 report=s8/'REPORT_RECONCILED_V1'
 reconciled=load(report/'REPORT_S8.json')
 provenance=load(report/'PROVENANCE_RECONCILIATION_V1.json')
 require(provenance['shared_worker_and_dependencies_ast_equivalent'] is True,'S8 V1/V2 source reconciliation not verified')
 for file,key in [('S8_SUMMARY_24.csv','summary_sha256'),('S8_POINTWISE_ALL_CANDIDATES.csv','pointwise_sha256')]:
  require(sha(report/file)==reconciled[key],'S8 reconciled '+file+' SHA drift')
 require(s8man['prior_joint_pass']==1839 and s8man['prior_unknown_modal']==16,
         'original S8 baseline changed')
 s5man=load(s8man['s5_manifest']['path'])
 s5source=Path(s5man['worker_source'])
 require(sha(s5source)==s5man['worker_source_sha256'],'S5 historical algorithm drift')
 require(sha(s8man['s8_source']['path'])==s8man['s8_source']['sha256'],'S8 score historical algorithm drift')
 old=read(s8man['prior_pointwise']['path']);bench=read(s8man['benchmark']['path'])
 ids={int(r['target_id']):r for r in old}; refs={int(r['target_id']):r for r in bench}
 require(len(ids)==len(refs)==2000 and set(ids)==set(refs),'2000 baseline coordinates missing')
 s5=imported(s5source,'focus_s5_prep')
 require(sum(s5.flag(r['s5_pass']) for r in old)==1856,'baseline S5 not 1856')
 require(sum(r['joint_category_provisional']=='JOINT_PASS' for r in old)==1839,'baseline joint not 1839')
 require(sum(r['modal_status']!='EVALUATED' for r in old)==16,'baseline modal unknown not 16')
 choices=read(s8man['reference_choices']['path'])
 ch={int(r['target_id']):r for r in choices}
 require(len(ch)==len(choices),'duplicate SHA-pinned mode choice')
 tasks=[]
 for i,(name,parent,control) in enumerate(EXPERIMENTS):
  t,original,cfg=source.checktask(campaign,name)
  require(t['parent']==parent and t['control']==control,'task parent/control drift '+name)
  ct=Path(campaign/'runs'/name/'COMPLETE_ABLATION_V1.json')
  require(ct.is_file(),'missing completed training '+name)
  done=load(ct)
  require(done['phase']=='train' and done['task']==name and done['steps']==[2000,4000,4000],
          'incomplete full training '+name)
  require(done['task_sha256']==sha(campaign/'tasks'/name/'TASK.json'),'task SHA drift '+name)
  ck=campaign/'runs'/name/'best_joint_checkpoint.pt'
  require(sha(ck)==done['best_checkpoint_sha256'],'train checkpoint SHA mismatch '+name)
  p=campaign/'tasks'/name/'TASK.json'
  pts=[r for r in old if r['expert']==parent]
  require(len(pts)==EXPECTED_N[parent] and all(int(r['target_id']) in ch for r in pts),
          'missing original reference choice / routing '+name)
  require(sum(r['joint_category_provisional']=='JOINT_PASS' for r in pts)==EXPECTED_BASE[parent],
          'baseline joint changed '+name)
  tasks.append({'index':i,'name':name,'parent':parent,'control':control,
    'task':pin(p),'config':pin(t['config']['path']),'checkpoint':pin(ck),'complete':pin(ct),
    'dataset':pin(t['inputs']['dataset']['path']),'index_file':pin(t['inputs']['index']['path']),
    'trainer':pin(t['inputs']['trainer']['path']),'n_points':len(pts),
    'seed':t['seed'],'full_anchors':t['n_full_anchors'],'control_checkpoint':t['control_checkpoint']})
 scripts={'campaign_plan':pin(campaign/'PLAN.json'),'campaign_source':pin(cs),
   's8_manifest':pin(s8/'MANIFEST_S8.json'),
   's8_reconciled':pin(report/'REPORT_S8.json'),
   's8_reconciled_pointwise':pin(report/'S8_POINTWISE_ALL_CANDIDATES.csv'),
   's8_provenance':pin(report/'PROVENANCE_RECONCILIATION_V1.json'),
   's5_worker':pin(s5man['worker_source']),
   's5_scoring_source':pin(s5man['worker_source']),
   's8_scoring':pin(s8man['s8_source']['path']),
   's8_reference_choices':pin(s8man['reference_choices']['path']),
   'prior_pointwise':pin(s8man['prior_pointwise']['path']),
   'benchmark':pin(s8man['benchmark']['path']),
   's8_mega_source':pin(s8man['mega_source']['path']),
   's5_s8_eval_source':pin(Path(__file__)),}
 out.mkdir(parents=True,exist_ok=False);(out/'workers').mkdir()
 dump_new(out/'EVAL_PLAN.json',{
  'protocol':NAME,'status':'REF2000_DEVELOPMENT_S8_PROVISIONAL_NO_MODEL_PROMOTION',
  'campaign':str(campaign),'s8_root':str(s8),'sources':scripts,'tasks':tasks,
  'baseline_joint':1839,'baseline_s5':1856,'modal_unknown_keep_unknown':16})
 print('FOCUS5_EVAL_PREPARE_PASS 6 CHECKPOINTS 5 PARENTS 373 EVALUATION_ROWS',flush=True)
 print('OUTPUT',out,'NEXT ARRAY 0-5%3 CPU',flush=True)

def evaluate(a):
 import torch
 out=a.out.resolve();man=source_manifest(out)
 require(a.index is not None and 0<=a.index<6,'invalid array index')
 z=man['tasks'][a.index];name=z['name'];parent=z['parent']
 dest=out/'workers'/name
 require(not dest.exists(),'refusing overwrite worker '+str(dest))
 camp=imported(verify(man['sources']['campaign_source'],'campaign src'),'focus_eval_campaign_'+str(a.index))
 t,control,cfg=camp.checktask(Path(man['campaign']),name)
 require(t['name']==name and t['parent']==parent,'campaign task mismatch '+name)
 require(sha(z['trainer']['path'])==z['trainer']['sha256'],'trainer drift')
 trainer,hist,pkg,source_root,n160=camp.runtime(Path(man['campaign']),t,control)
 ck=torch.load(z['checkpoint']['path'],map_location='cpu',weights_only=False)
 require(ck.get('stage')=='joint' and 'model_state_dict' in ck,'checkpoint not best joint')
 model=trainer.build_model(cfg)
 model.load_state_dict(ck['model_state_dict'],strict=True)
 model.cpu().eval()
 dtype=next(model.parameters()).dtype
 s5=imported(verify(man['sources']['s5_worker'],'s5 source'),'focus_eval_s5_'+str(a.index))
 s8=imported(verify(man['sources']['s8_scoring'],'s8 source'),'focus_eval_s8_'+str(a.index))
 mega=imported(verify(man['sources']['s8_mega_source'],'mega source'),'focus_eval_mega_'+str(a.index))
 physical_root=Path(mega.check(source_root)['root'])
 fn=s8.y_to_xi_fn(physical_root)
 old={int(r['target_id']):r for r in read(man['sources']['prior_pointwise']['path'])}
 refs={int(r['target_id']):r for r in read(man['sources']['benchmark']['path'])}
 choices={int(r['target_id']):r for r in read(man['sources']['s8_reference_choices']['path'])}
 subset=[r for r in old.values() if r['expert']==parent]
 require(len(subset)==z['n_points'],'wrong routed point count')
 s5out=[];modalout=[]
 # Predict all spectra, on CPU, exactly like original 24-worker S5 evaluation.
 preds={}
 for i in range(0,len(subset),64):
  block=subset[i:i+64]
  aa=torch.tensor([[float(r['alpha'])] for r in block],dtype=dtype)
  mm=torch.tensor([[float(r['Mach'])] for r in block],dtype=dtype)
  with torch.no_grad():cr,ci=model.get_spectrum(aa,mm)
  for r,c,im in zip(block,cr.detach().cpu().reshape(-1).tolist(),ci.detach().cpu().reshape(-1).tolist()):
   tid=int(r['target_id']);require(math.isfinite(float(c)) and math.isfinite(float(im)),name+' nonfinite spectrum '+str(tid))
   preds[tid]=(float(c),float(im))
 require(len(preds)==len(subset),'spectrum missing point')
 for r in subset:
  tid=int(r['target_id']);ref=refs[tid];loc=choices[tid]
  require(abs(float(ref['Mach'])-float(r['Mach']))<2e-6 and
          abs(float(ref['alpha'])-float(r['alpha']))<2e-6,'reference coordinate mismatch '+str(tid))
  c,im=preds[tid];s5pass=s5.score(c,im,ref)
  orig_s5=s5.flag(r['s5_pass'])
  require(loc['old_modal_status']==r['modal_status'],'original modal status drift '+str(tid))
  if r['modal_status']=='EVALUATED':
   path=Path(loc['mode_file'])
   require(path.is_file() and sha(path)==loc['mode_sha256']==r['ref_modal_sha256'],
           'reference modal SHA mismatch '+str(tid))
   vals=s8.score_mode(model,path,float(r['alpha']),float(r['Mach']),fn)
   require(vals['modal_status']=='EVALUATED',name+' new modal status unassessed '+str(tid)+' '+str(vals))
  else:
   require(loc['mode_file']=='' and loc['mode_sha256']=='','prior-unknown ref unexpectedly loaded '+str(tid))
   vals={'modal_status':'PRIOR_UNASSESSED','modal_pass':'','p_rel_l2':'',
         'p_overlap':'','dp_overlap':'','mask_n':''}
  if vals['modal_status']=='EVALUATED':
   mpass=s5.flag(vals['modal_pass']);cat=('JOINT_PASS' if s5pass and mpass else
     'MODAL_ONLY_FAIL' if s5pass else 'SPECTRAL_ONLY_FAIL' if mpass else 'BOTH_FAIL')
  else:cat='MODAL_NOT_EVALUATED'
  old_joint=r['joint_category_provisional']=='JOINT_PASS';new_joint=cat=='JOINT_PASS'
  s5out.append({'candidate':name,'parent':parent,'target_id':tid,'Mach':r['Mach'],'alpha':r['alpha'],
   'cr_ref':ref['cr_ref'],'ci_ref':ref['ci_ref'],'cr_pred':c,'ci_pred':im,
   'old_s5_pass':int(orig_s5),'new_s5_pass':int(s5pass),'recovered_s5':int(s5pass and not orig_s5),
   'regressed_s5':int(orig_s5 and not s5pass)})
  modalout.append({'candidate':name,'parent':parent,'target_id':tid,'Mach':r['Mach'],'alpha':r['alpha'],
   'old_s5_pass':int(orig_s5),'new_s5_pass':int(s5pass),
   'old_modal_status':r['modal_status'],'old_modal_pass':r['modal_pass'],
   'old_joint_class':r['joint_category_provisional'],'new_modal_status':vals['modal_status'],
   'new_modal_pass':vals['modal_pass'],'new_joint_class':cat,
   'old_joint_pass':int(old_joint),'new_joint_pass':int(new_joint),
   'recovered_joint':int(new_joint and not old_joint),'regressed_joint':int(old_joint and not new_joint),
   'old_p_rel_l2':r['p_rel_l2'],'new_p_rel_l2':vals['p_rel_l2'],
   'old_p_overlap':r['p_overlap'],'new_p_overlap':vals['p_overlap'],
   'old_dp_overlap':r['dp_overlap'],'new_dp_overlap':vals['dp_overlap'],
   'new_mask_n':vals['mask_n'],'reference_kind':r.get('reference_kind',''),
   'ref_modal_sha256':loc['mode_sha256']})
 n=len(subset);require(len(s5out)==len(modalout)==n and len({x['target_id'] for x in modalout})==n,'missing routed points')
 old5=sum(x['old_s5_pass'] for x in s5out);new5=sum(x['new_s5_pass'] for x in s5out)
 oldj=sum(x['old_joint_pass'] for x in modalout);newj=sum(x['new_joint_pass'] for x in modalout)
 recj=sum(x['recovered_joint'] for x in modalout);regj=sum(x['regressed_joint'] for x in modalout)
 require(newj-oldj==recj-regj,'paired delta mismatch')
 require(oldj==EXPECTED_BASE[parent],'baseline joint mismatch')
 dest.mkdir()
 s5path=dest/'S5_POINTWISE.csv';s8path=dest/'S8_POINTWISE.csv'
 csv_new(s5path,s5out);csv_new(s8path,modalout)
 dump_new(dest/'RESULT.json',{'protocol':NAME,'name':name,'parent':parent,'control':z['control'],
   'n':n,'old_s5':old5,'new_s5':new5,'old_joint':oldj,'new_joint':newj,
   'recovered_joint':recj,'regressed_joint':regj,
   'modal_unknown':sum(x['new_joint_class']=='MODAL_NOT_EVALUATED' for x in modalout),
   'checkpoint_sha256':z['checkpoint']['sha256'],'task_sha256':z['task']['sha256'],
   's5_csv_sha256':sha(s5path),'s8_csv_sha256':sha(s8path),'worker_source_sha256':sha(__file__)})
 print('FOCUS5_EVAL_WORKER_PASS',name,'N',n,'S5',f'{new5}/{n}',
       'JOINT',f'{newj}/{n}','BASE_JOINT',oldj,'DELTA',f'{newj-oldj:+d}',
       'RECOVERED',recj,'REGRESSED',regj,flush=True)

def status(a):
 man=source_manifest(a.out.resolve())
 for z in man['tasks']:
  f=a.out/'workers'/z['name']/'RESULT.json'
  if not f.is_file():status='PENDING'
  else:
   res=load(f);s5=a.out/'workers'/z['name']/'S5_POINTWISE.csv';s8=a.out/'workers'/z['name']/'S8_POINTWISE.csv'
   valid=(res['checkpoint_sha256']==z['checkpoint']['sha256'] and
     res['task_sha256']==z['task']['sha256'] and res['worker_source_sha256']==man['sources']['s5_s8_eval_source']['sha256'] and
     s5.is_file() and s8.is_file() and sha(s5)==res['s5_csv_sha256'] and sha(s8)==res['s8_csv_sha256'])
   status='PASS' if valid else 'SHA_FAIL'
  print('FOCUS5_EVAL_STATUS',z['name'],status,flush=True)

def report(a):
 out=a.out.resolve();man=source_manifest(out)
 require(not (out/'REPORT_FOCUS5.json').exists(),'report exists; no overwrite')
 summaries=[];allpoints=[];byname={}
 for z in man['tasks']:
  d=out/'workers'/z['name'];f=d/'RESULT.json'
  require(f.is_file(),'missing worker '+z['name'])
  res=load(f)
  require(res['name']==z['name'] and res['checkpoint_sha256']==z['checkpoint']['sha256'],
          'worker checkpoint mismatch '+z['name'])
  require(res['worker_source_sha256']==man['sources']['s5_s8_eval_source']['sha256'],
          'worker algorithm source drift '+z['name'])
  s5=d/'S5_POINTWISE.csv';s8=d/'S8_POINTWISE.csv'
  require(sha(s5)==res['s5_csv_sha256'] and sha(s8)==res['s8_csv_sha256'],
          'pointwise CSV drift '+z['name'])
  rows=read(s8)
  require(len(rows)==res['n']==z['n_points'],'inconsistent number of targets '+z['name'])
  require(len({int(r['target_id']) for r in rows})==len(rows),'duplicated targets '+z['name'])
  require(sum(int(r['new_joint_pass']) for r in rows)==res['new_joint'] and
          sum(int(r['old_joint_pass']) for r in rows)==res['old_joint'],'joint count mismatch')
  require(sum(int(r['recovered_joint']) for r in rows)==res['recovered_joint'] and
          sum(int(r['regressed_joint']) for r in rows)==res['regressed_joint'],
          'paired recovered/regressed mismatch')
  categories=Counter(r['new_joint_class'] for r in rows)
  summary={'candidate':z['name'],'parent':z['parent'],'same_seed_control':z['control'],
     'n':res['n'],'old_s5':res['old_s5'],'new_s5':res['new_s5'],
     'baseline_joint':res['old_joint'],'new_joint':res['new_joint'],
     'delta_joint':res['new_joint']-res['old_joint'],
     'recovered_joint':res['recovered_joint'],'regressed_joint':res['regressed_joint'],
     'modal_unknown':res['modal_unknown'],
     **{k:categories[k] for k in ('JOINT_PASS','SPECTRAL_ONLY_FAIL','MODAL_ONLY_FAIL','BOTH_FAIL','MODAL_NOT_EVALUATED')},
     'best_checkpoint_sha256':z['checkpoint']['sha256']}
  summaries.append(summary);allpoints.extend(rows);byname[z['name']]=rows
 require(len(summaries)==6 and len(allpoints)==373,'unexpected evaluation size')
 # Strict comparison to archived SAME-TRAINING-CONTROL candidates. P05 is
 # different: only the two new P05 experiments form a matched pair.
 old_control_rows=read(man['sources']['s8_reconciled_pointwise']['path'])
 historical_controls={}
 for r in old_control_rows:
  if r['candidate'] in {'L01_N160_C','L02_H2A_A','L04_N120_A','D_PINN_07'}:
   k=(r['candidate'],int(r['target_id']))
   require(k not in historical_controls,'duplicate historical control '+str(k))
   historical_controls[k]=r
 pairs=[]
 expected_controls={'L01_N160_C':14,'L02_H2A_A':6,'L04_N120_A':15,'D_PINN_07':142}
 for z in man['tasks']:
  name=z['name'];cname=z['control']
  if z['parent']=='PINN_05':continue
  rows=byname[name]
  matched=[historical_controls.get((cname,int(r['target_id']))) for r in rows]
  require(all(x is not None for x in matched),'missing historical control pointwise '+name)
  require(sum(x['new_modal_class']=='JOINT_PASS' for x in matched)==expected_controls[cname],
          'historical control joint count differs '+name)
  for new,old in zip(rows,matched):
   require(new['ref_modal_sha256']==old['ref_modal_sha256'] and
           new['parent']==old['parent'] and
           abs(float(new['Mach'])-float(old['Mach']))<1e-8 and
           abs(float(new['alpha'])-float(old['alpha']))<1e-8,
           'historical control route or reference mismatch '+name)
   before=int(old['new_modal_class']=='JOINT_PASS');after=int(new['new_joint_pass'])
   pairs.append({'candidate':name,'same_seed_control':cname,
      'target_id':new['target_id'],'Mach':new['Mach'],'alpha':new['alpha'],
      'control_joint_pass':before,'treatment_joint_pass':after,
      'treatment_recovered':int(after and not before),
      'treatment_regressed':int(before and not after)})
 require(len(pairs)==38+32+27+178,'historical control paired count')
 # Paired PINN05 control: exact same routed target IDs; track individual recovery/regression.
 control={int(r['target_id']):r for r in byname['P05_BASE_CONTROL']}
 treatment={int(r['target_id']):r for r in byname['P05_BASE_WIDTH_X1P5']}
 require(set(control)==set(treatment) and len(control)==49,'PINN05 paired point IDs differ')
 paired=[]
 for tid in sorted(control):
  x=control[tid];y=treatment[tid]
  require(x['ref_modal_sha256']==y['ref_modal_sha256'] and
          x['old_joint_class']==y['old_joint_class'],'PINN05 paired reference not identical')
  before=int(x['new_joint_pass']);after=int(y['new_joint_pass'])
  paired.append({'target_id':tid,'Mach':x['Mach'],'alpha':x['alpha'],
    'control_joint_pass':before,'width_joint_pass':after,
    'width_recovered_vs_control':int(after and not before),
    'width_regressed_vs_control':int(before and not after)})
 c=sum(int(r['control_joint_pass']) for r in paired)
 w=sum(int(r['width_joint_pass']) for r in paired)
 rec=sum(int(r['width_recovered_vs_control']) for r in paired)
 reg=sum(int(r['width_regressed_vs_control']) for r in paired)
 require(w-c==rec-reg,'PINN05 paired accounting mismatch')
 # Certified same-seed, same-source controls are separate from the historical
 # parent baseline. Report both changes without conflating them.
 for r in summaries:
  if r['parent']=='PINN_05':
   r['same_seed_control_joint']='' if r['candidate']=='P05_BASE_CONTROL' else c
   r['delta_vs_same_seed_control']='' if r['candidate']=='P05_BASE_CONTROL' else w-c
  else:
   match=[p for p in pairs if p['candidate']==r['candidate']]
   ctrl=sum(int(p['control_joint_pass']) for p in match)
   treated=sum(int(p['treatment_joint_pass']) for p in match)
   require(treated==r['new_joint'],'paired treatment mismatch '+r['candidate'])
   r['same_seed_control_joint']=ctrl
   r['delta_vs_same_seed_control']=treated-ctrl
 csv_new(out/'SUMMARY_6_S5S8.csv',summaries)
 csv_new(out/'POINTWISE_6_S5S8.csv',allpoints)
 csv_new(out/'P05_PAIRED_WIDTH_VS_CONTROL.csv',paired)
 csv_new(out/'HISTORICAL_SAME_SEED_PAIRS.csv',pairs)
 # This is NOT a promotion: 5-way hypothetical oracle chosen on REF2000.
 best={'PINN_01':14,'PINN_02':10,'PINN_04':15,'PINN_05':40,'PINN_07':160}
 byparent=defaultdict(list)
 for r in summaries:byparent[r['parent']].append(r)
 maxsum=sum(max([best[k]]+[z['new_joint'] for z in byparent[k]]) for k in best)
 print('FOCUS5_EVAL_REPORT_PASS 6/6 BASE_JOINT 1839',flush=True)
 for r in summaries:
  print('FOCUS5_EVAL',r['candidate'],'JOINT',r['new_joint'],'/',r['n'],
    'DELTA_BASE',f"{r['delta_joint']:+d}",'RECOVERED',r['recovered_joint'],
    'REGRESSED',r['regressed_joint'],'UNKNOWN',r['modal_unknown'],flush=True)
 for row in summaries:
  if row['parent']!='PINN_05':
   print('PAIRED_SAME_SEED',row['candidate'],'CONTROL',row['same_seed_control_joint'],
         'TREATMENT',row['new_joint'],'DELTA',f"{row['delta_vs_same_seed_control']:+d}",flush=True)
 print('PINN05_PAIRED CONTROL',c,'WIDTH',w,'DELTA',f'{w-c:+d}',
       'RECOVERED',rec,'REGRESSED',reg,flush=True)
 print('FIVE_EXPERT_REF2000_DEV_SELECTION_UPPER_DIAGNOSTIC',maxsum,
       '/324 NOT_APPROVED; NONFOCUS_EXPERTS_UNCHANGED',flush=True)
 dump_new(out/'REPORT_FOCUS5.json',{'protocol':NAME,'status':'PROVISIONAL_S8_REF2000_DEVELOPMENT_NO_PROMOTION',
    'n_candidates':6,'n_routed_point_candidate_pairs':373,
    'old_baseline_global_joint':1839,'p05_control_joint':c,'p05_width_joint':w,
    'p05_width_delta':w-c,'five_focus_dev_best_joint_observed':maxsum,
    'old_five_focus_dev_best_joint_observed':239,
    'manifest_sha256':sha(out/'EVAL_PLAN.json'),
    'summary_sha256':sha(out/'SUMMARY_6_S5S8.csv'),
    'pointwise_sha256':sha(out/'POINTWISE_6_S5S8.csv'),
    'p05_pair_sha256':sha(out/'P05_PAIRED_WIDTH_VS_CONTROL.csv'),
    'historical_same_seed_pair_sha256':sha(out/'HISTORICAL_SAME_SEED_PAIRS.csv'),
    'warnings':['REF2000 development set only; do not select and validate on same data',
                'S8 provisional, not canonically certified','Unknown modal reference count unchanged',
                'No model promotion, no change to 12 other parents']})

def selftest():
 assert len(EXPERIMENTS)==6 and sum(EXPECTED_N[p] for _,p,_ in EXPERIMENTS)==373
 assert sum(EXPECTED_N.values())==324 and sum(EXPECTED_BASE.values())==236
 assert len({z[0] for z in EXPERIMENTS})==6
 print('FOCUS5_EVAL_SELFTEST_PASS 6 CANDIDATES 373 EVALUATION_ROWS')

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--stage',required=True,choices=('selftest','prepare','worker','status','report'))
 p.add_argument('--campaign',type=Path);p.add_argument('--s8',type=Path)
 p.add_argument('--campaign-source',type=Path,default=Path.home()/'KH_SUP_FOCUS5_ABLATION_CAMPAIGN_V1.py')
 p.add_argument('--out',type=Path);p.add_argument('--index',type=int)
 a=p.parse_args()
 if a.stage=='selftest':return selftest()
 require(a.out is not None,'--out required')
 if a.stage=='prepare':
  require(a.campaign is not None and a.s8 is not None,'--campaign and --s8 required for prepare')
  return prep(a)
 if a.stage=='worker':return evaluate(a)
 if a.stage=='status':return status(a)
 return report(a)

if __name__=='__main__':
 try:main()
 except Exception as exc:
  print(type(exc).__name__+': '+str(exc),file=sys.stderr)
  sys.exit(2)

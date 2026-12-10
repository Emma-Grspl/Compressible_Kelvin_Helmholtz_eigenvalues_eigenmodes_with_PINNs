#!/usr/bin/env python3
"""Read-only scientific/provenance preflight for 5 KH supersonic PINNs.

Uses SHA-pinned, reconciled provisional S8 / frozen S5 manifests.
Checks 11 tested candidate checkpoints and their classical training sources,
plus both historical H2 children. Reports per-candidate S5/S8, training
provenance, spatial joint failure categories and trainer selection snippets.
No training, classical solve, mode evaluation, checkpoint promotion, or overwrite.
REF2000 is DEVELOPMENT; S8 MODAL IS PROVISIONAL.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

FOCUS = ('PINN_01','PINN_02','PINN_04','PINN_05','PINN_07')
CHOSEN = {
 'PINN_01': ('L01_N160_C','new',38,24),
 'PINN_02': ('L02_H2A_A','old',32,22),
 'PINN_04': ('L04_N120_A','new',27,12),
 'PINN_05': ('D_PINN_05','old',49,9),
 'PINN_07': ('D_PINN_07','old',178,18),
}
CLASSES=('JOINT_PASS','SPECTRAL_ONLY_FAIL','MODAL_ONLY_FAIL','BOTH_FAIL','MODAL_NOT_EVALUATED')

def req(cond,msg):
 if not cond: raise RuntimeError('STOP: '+str(msg))

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''): h.update(b)
 return h.hexdigest()

def j(path): return json.loads(Path(path).read_text())

def table(path):
 with Path(path).open(newline='',encoding='utf-8-sig') as f:
  return list(csv.DictReader(f))

def verified(item,description):
 req(isinstance(item,dict) and {'path','sha256'}<=set(item),description+' missing provenance')
 p=Path(item['path'])
 req(p.is_file(),description+' source missing: '+str(p))
 req(sha(p)==item['sha256'],description+' SHA mismatch: '+str(p))
 return p

def truth(value):
 v=str(value).strip().lower()
 req(v in ('true','false','1','0','yes','no','1.0','0.0'),'unrecognized bool '+repr(value))
 return v in ('true','1','yes','1.0')

def csv_payload(rows):
 from io import StringIO
 req(rows,'empty CSV output')
 s=StringIO();w=csv.DictWriter(s,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 return s.getvalue()

def training_anchor_count(csvpath,name):
 rows=table(csvpath)
 req(rows and {'Mach','alpha','mach_split','usable_as_training_anchor'}<=rows[0].keys(),
     'training dataset lacks explicit anchor markers: '+name)
 active=[r for r in rows if r['mach_split'].strip().lower()=='train' and truth(r['usable_as_training_anchor'])]
 coords={(round(float(r['Mach']),10),round(float(r['alpha']),10)) for r in active}
 req(len(coords)==len(active),name+' duplicate active anchor coordinates')
 return len(active),len({x[0] for x in coords}),coords

def loss_history(path):
 if not path.is_file():
  return {'status':'NOT_FOUND','rows':'','joint_rows':'','joint_min':'','joint_median':'',
          'joint_last20_median':'','joint_best_step':''}
 rows=table(path)
 req(rows and {'stage','step','loss'}<=rows[0].keys(),'invalid history '+str(path))
 joint=[r for r in rows if r['stage']=='joint']
 req(joint,'history has no joint rows '+str(path))
 vals=[float(r['loss']) for r in joint]
 req(all(math.isfinite(x) for x in vals),'nonfinite joint loss '+str(path))
 minimum=min(range(len(vals)),key=vals.__getitem__)
 tail=sorted(joint,key=lambda r:int(r['step']))[-min(20,len(joint)):]
 return {'status':'PRESENT','rows':len(rows),'joint_rows':len(joint),
         'joint_min':f'{vals[minimum]:.12g}','joint_median':f'{statistics.median(vals):.12g}',
         'joint_last20_median':f'{statistics.median(float(r["loss"]) for r in tail):.12g}',
         'joint_best_step':int(joint[minimum]['step'])}

def trainer_selection_excerpt(path):
 source=Path(path).read_text().splitlines()
 hits=[i for i,line in enumerate(source) if any(x in line for x in
       ('def update_best(', 'update_best(', 'optimizer.step(', 'best_losses[stage]','loss_value >= previous'))]
 sel=[];visited=set()
 for n in hits[:18]:
  for k in range(max(n-3,0),min(n+5,len(source))):
   if k not in visited:
    sel.append(f'{k+1:5d}: {source[k]}');visited.add(k)
  sel.append('---')
 return '\n'.join(sel)

def main():
 a=argparse.ArgumentParser(description=__doc__)
 a.add_argument('--s8',type=Path,required=True)
 a.add_argument('--out',type=Path,required=True)
 args=a.parse_args()
 s8=args.s8.resolve();out=args.out.resolve()
 req(not out.exists(),'output directory already exists: '+str(out))
 manifest_path=s8/'MANIFEST_S8.json'
 s8_manifest=j(manifest_path)
 req(s8_manifest.get('protocol')=='KH_SUP_MEGA_24_PROVISIONAL_MODAL_S8_V1','wrong S8 protocol')
 verified(s8_manifest['s5_manifest'],'frozen S5 manifest')
 verified(s8_manifest['s5_report'],'frozen S5 report')
 verified(s8_manifest['s5_pointwise'],'frozen S5 pointwise')
 verified(s8_manifest['prior_pointwise'],'frozen baseline pointwise')
 verified(s8_manifest['reference_choices'],'modal reference choice CSV')
 for name in ('main','addon'):
  plan=Path(s8_manifest[name])/'PLAN.json'
  req(plan.is_file() and sha(plan)==s8_manifest[name+'_plan_sha256'],name+' PLAN source SHA mismatch')
 repdir=s8/'REPORT_RECONCILED_V1'
 rep=j(repdir/'REPORT_S8.json')
 req(rep['source_manifest_sha256']==sha(manifest_path),'S8 provenance source manifest changed')
 req(rep['baseline_s5']==1856 and rep['baseline_joint_provisional']==1839,
     'unexpected S8 baseline')
 req(rep['n_candidates']==24 and rep['n_reference_unknown_prior']==16,
     'S8 report completeness baseline mismatch')
 for fname,field in [('S8_SUMMARY_24.csv','summary_sha256'),
                     ('S8_POINTWISE_ALL_CANDIDATES.csv','pointwise_sha256'),
                     ('PROVENANCE_RECONCILIATION_V1.json','provenance_sha256')]:
  p=repdir/fname;req(p.is_file() and sha(p)==rep[field],fname+' SHA mismatch')
 provenance=j(repdir/'PROVENANCE_RECONCILIATION_V1.json')
 req(provenance['shared_worker_and_dependencies_ast_equivalent'] is True,
     'S8 reconciled worker equivalence not certified')
 candidates=[t for t in s8_manifest['tasks'] if t['parent'] in FOCUS]
 candidate_names={t['name'] for t in candidates}
 expected={'L01_N160_A','L01_N160_B','L01_N160_C',
           'L02_H2A_A','L02_H2A_B','L02_H2B_CONTROL',
           'L04_N120_A','L04_N120_B','D_PINN_04_ADDON_V1',
           'D_PINN_05','D_PINN_07'}
 req(candidate_names==expected and len(candidates)==11,
     'unexpected focus candidate inventory: '+repr(candidate_names.symmetric_difference(expected)))
 s8rows=table(repdir/'S8_POINTWISE_ALL_CANDIDATES.csv')
 score_rows=table(repdir/'S8_SUMMARY_24.csv')
 scoreby={r['candidate']:r for r in score_rows}
 req(len(scoreby)==len(score_rows)==24,'unexpected S8 candidate scores')
 training=[];scores=[];selected_points=[];trainer_excerpts={}
 for t in candidates:
  name=t['name'];parent=t['parent'];campaign=Path(t['campaign_root'])
  task_path=Path(t['task_path'])
  req(task_path.is_file() and sha(task_path)==t['task_sha256'],name+' TASK SHA mismatch')
  task=j(task_path)
  req(task['name']==name and task['parent']==parent,name+' TASK identity changed')
  req(task['plan_sha256']==sha(campaign/'PLAN.json'),name+' plan SHA drift')
  inputs={k:verified(task['inputs'][k],name+' '+k) for k in ('config','dataset','index','trainer')}
  cfg=j(inputs['config'])
  req(int(cfg['n_modal_anchors'])==int(cfg['n_spectral_anchors'])==int(task['n_anchors']),
     name+' spectral/modal supervised-anchor count mismatch')
  n,nmach,coords=training_anchor_count(inputs['dataset'],name)
  req(n==int(task['n_anchors']),name+' active classical anchor count mismatch')
  # Source ancestry hashes of parent training dataset/config/index/trainer.
  for key in ('config','dataset','index','trainer'):
   info=task['source']; sourcepath=Path(info[key]); expected_hash=info['hashes'][key]
   req(sourcepath.is_file() and sha(sourcepath)==expected_hash,
       name+' historical '+key+' source SHA drift')
  run=campaign/'runs'/name
  checkpoint=Path(t['checkpoint']);selection_path=run/'checkpoint_selection.json'
  complete=run/'COMPLETE_MEGA.json'
  req(checkpoint.resolve()==(run/'best_joint_checkpoint.pt').resolve(),
      name+' not canonical best joint checkpoint')
  req(checkpoint.is_file() and sha(checkpoint)==t['checkpoint_sha256'],
      name+' checkpoint SHA drift')
  req(selection_path.is_file() and complete.is_file(),name+' incomplete selection / COMPLETE')
  selection=j(selection_path);done=j(complete)
  req(Path(selection['selected_checkpoint']).resolve()==checkpoint.resolve(),
      name+' selected checkpoint disagreement')
  req(selection.get('test_audited') is False,name+' REF2000 audit flag has changed')
  req(done['checkpoint_sha256']==t['checkpoint_sha256'],name+' COMPLETE checkpoint SHA mismatch')
  hist=loss_history(run/'training_history.csv')
  sr=scoreby[name]
  req(sr['parent']==parent and sr['checkpoint_sha256']==t['checkpoint_sha256'],
      name+' S8 report checkpoint/parent mismatch')
  these=[r for r in s8rows if r['candidate']==name]
  req(len(these)==int(sr['n']) and len({int(r['target_id']) for r in these})==len(these),
      name+' S8 pointwise identity/count mismatch')
  oldpass=sum(r['old_modal_class']=='JOINT_PASS' for r in these)
  newpass=sum(r['new_modal_class']=='JOINT_PASS' for r in these)
  req(oldpass==int(sr['old_joint_pass']) and newpass==int(sr['new_joint_pass']),
      name+' S8 pointwise class/report mismatch')
  scores.append({'parent':parent,'candidate':name,'routed_n':len(these),
     'baseline_joint':oldpass,'candidate_joint':newpass,
     'delta_joint':newpass-oldpass,'recovered':sr['joint_recovered'],
     'regressed':sr['joint_regressed'],'new_unknown':sr['modal_new_unassessed'],
     'new_s5_pass':sr['new_s5'],'new_modal_pass':sr['new_modal_pass'],
     'checkpoint_sha256':t['checkpoint_sha256']})
  training.append({'parent':parent,'candidate':name,'campaign':str(campaign),
     'task_sha256':t['task_sha256'],'checkpoint_sha256':t['checkpoint_sha256'],
     'trainer_sha256':task['inputs']['trainer']['sha256'],
     'trainer':str(inputs['trainer']),
     'config_sha256':task['inputs']['config']['sha256'],
     'dataset_sha256':task['inputs']['dataset']['sha256'],
     'index_sha256':task['inputs']['index']['sha256'],
     'classical_anchors':n,'distinct_anchor_Mach':nmach,
     'added_triplets_manifest':int(task.get('n_added_full',0)),
     'spectral_anchor_count':int(cfg['n_spectral_anchors']),
     'modal_anchor_count':int(cfg['n_modal_anchors']),
     'selection_test_audited':selection['test_audited'],**hist})
  trainer_excerpts[str(inputs['trainer'])]={
      'sha256':task['inputs']['trainer']['sha256'],
      'excerpt':trainer_selection_excerpt(inputs['trainer'])}
  print('FOCUS_CANDIDATE_SHA_PASS',name,'ANCHORS',n,'JOINT',f'{newpass}/{len(these)}',
        'DELTA',f'{newpass-oldpass:+d}','HISTORY',hist['status'],flush=True)

 # Historical H2 is part of PINN_02 baseline, not a MEGA candidate.
 mainplan=j(Path(s8_manifest['main'])/'PLAN.json')
 h2=Path(mainplan['h2']);h2manifest=j(h2/'MANIFEST_H1_H2_V1.json')
 historical=[]
 for child in ('H2_CHILD_A','H2_CHILD_B'):
  t=h2manifest['tasks'][child]
  cfg_path=Path(t['config']);ds=Path(t['dataset'])
  req(cfg_path.is_file() and sha(cfg_path)==t['config_sha256'],child+' historical config changed')
  req(ds.is_file() and sha(ds)==t['dataset_sha256'],child+' historical dataset changed')
  n,nmach,_=training_anchor_count(ds,child)
  req(n==int(t['n_training_anchors']),child+' historical active training anchors drift')
  run=h2/'runs'/child
  sel=j(run/'checkpoint_selection.json');complete=j(run/'COMPLETE_H1_H2.json')
  cp=run/'best_joint_checkpoint.pt'
  req(cp.is_file() and sha(cp)==complete['sha_best_joint'],child+' historical checkpoint SHA drift')
  req(Path(sel['selected_checkpoint']).resolve()==cp.resolve(),child+' historical selection changed')
  req(sel.get('test_audited') is False,child+' unexpected historical test audit')
  historical.append({'child':child,'anchors':n,'distinct_mach':nmach,
     'checkpoint_sha256':complete['sha_best_joint'],
     'trainer_sha256':complete['source_trainer_sha256'],
     'dataset_sha256':t['dataset_sha256'],**loss_history(run/'training_history.csv')})
  print('H2_PARENT_SHA_PASS',child,'ANCHORS',n,'CHECKPOINT',complete['sha_best_joint'][:16],flush=True)

 chosen_counts=Counter()
 for parent,(candidate,version,n,expected_fail) in CHOSEN.items():
  selected=[r for r in s8rows if r['candidate']==candidate and r['parent']==parent]
  req(len(selected)==n,parent+' selection routed n mismatch')
  cats=Counter(r[f'{version}_modal_class'] for r in selected)
  req(all(k in CLASSES for k in cats),parent+' unknown joint class')
  req(n-cats['JOINT_PASS']==expected_fail,parent+' selected pass count drift')
  for r in selected:
   selected_points.append({'parent':parent,'choice':candidate if version=='new' else 'HISTORICAL_BASELINE',
       'candidate_reference_for_route':candidate,'target_id':r['target_id'],
       'Mach':r['Mach'],'alpha':r['alpha'],'joint_class':r[f'{version}_modal_class'],
       's5_pass':r[f'{version}_s5_pass'],
       'p_rel_l2':r[f'{version}_p_rel_l2'],
       'p_overlap':r[f'{version}_p_overlap'],
       'dp_overlap':r[f'{version}_dp_overlap'],
       'ref_modal_sha256':r['ref_modal_sha256']})
  chosen_counts.update(cats)
  print('FOCUS_SELECTED',parent,'MODEL',candidate if version=='new' else 'BASELINE',
        'JOINT',cats['JOINT_PASS'],'/',n,'FAIL',n-cats['JOINT_PASS'],
        'UNKNOWN',cats['MODAL_NOT_EVALUATED'],flush=True)
 req(len(selected_points)==324,'not 324 selected routes')
 req(len({int(r['target_id']) for r in selected_points})==324,
     'selected five expert routing overlap')
 req(chosen_counts['JOINT_PASS']==239 and
     chosen_counts['MODAL_NOT_EVALUATED']==10,
     'selected 5 joint baseline drift')
 req(sum(chosen_counts[k] for k in CLASSES)==324,'selected 5 total mismatch')

 source_manifest={'protocol':'KH_SUP_FOCUS5_GLOBAL_PREFLIGHT_V1',
   'science_status':'READ_ONLY_S8_PROVISIONAL_REF2000_DEVELOPMENT_NOT_INDEPENDENT',
   'source_s8_manifest':{'path':str(manifest_path),'sha256':sha(manifest_path)},
   'source_reconciled_report':{'path':str(repdir/'REPORT_S8.json'),'sha256':sha(repdir/'REPORT_S8.json')},
   'n_focus_parents':5,'n_candidate_models':11,'n_selected_points':324,
   'n_joint_selected':239,'n_nonconfirmed_selected':85,
   'n_unknown_modal_selected':10,
   'no_training_or_checkpoint_promotion':True,
   'note':'Candidate checkpoint provenance is SHA certified; historical full training anchors certified by manifest count and active source datasets. Modal reference validity remains PROVISIONAL.'}
 # Complete validation before making the versioned report; no source files written.
 out.mkdir(parents=True,exist_ok=False)
 (out/'CANDIDATE_TRAINING_PROVENANCE.csv').write_text(csv_payload(training))
 (out/'CANDIDATE_S5_S8_JOINT.csv').write_text(csv_payload(scores))
 (out/'SELECTED_FIVE_POINTWISE.csv').write_text(csv_payload(selected_points))
 (out/'H2_HISTORICAL_PARENT_CHECKPOINTS.csv').write_text(csv_payload(historical))
 (out/'TRAINER_CHECKPOINT_SELECTION_EXCERPTS.json').write_text(json.dumps(trainer_excerpts,indent=2,sort_keys=True)+'\n')
 source_manifest['outputs']={p.name:sha(p) for p in out.iterdir() if p.is_file()}
 (out/'PREFLIGHT_MANIFEST.json').write_text(json.dumps(source_manifest,indent=2,sort_keys=True)+'\n')
 print('FOCUS5_GLOBAL_PREFLIGHT_PASS 5 PARENTS 11 CANDIDATES 324 ROUTES 85 NOT_CONFIRMED 10 MODAL_UNKNOWN')
 print('OUTPUT',out)
 print('NO GPU JOB SUBMITTED; NO MODEL PROMOTION; S8 PROVISIONAL / REF2000 DEVELOPMENT')

if __name__=='__main__':
 try: main()
 except Exception as e:
  import sys
  print(type(e).__name__+': '+str(e),file=sys.stderr)
  sys.exit(2)

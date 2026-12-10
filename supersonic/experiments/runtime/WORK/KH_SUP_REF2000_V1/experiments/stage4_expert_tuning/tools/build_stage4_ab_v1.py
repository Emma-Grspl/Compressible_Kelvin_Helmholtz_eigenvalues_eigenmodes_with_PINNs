#!/usr/bin/env python3
"""Independent A1/B1 spectral+modal anchor-density pilot.

Four fresh trainings C00/C01/C40/C41 using unchanged stage3 model/loss/seed/stages.
A chart only sees qualifying new anchors in its own region and original box.
Stage3 frozen, REF2000 eigenpairs and historical sealed test are never training inputs.
"""
from __future__ import annotations
import argparse,csv,hashlib,json,os,shutil,tempfile,ast
from pathlib import Path

STAGE3_MANIFEST='8c063b25f6f668b46dbffa0e93722e2f84c3f40d7dcf0e8ada6d978a2a8441e4'
ORIGINAL=('C00','C01','C02','C10','C11','C12','C20','C21','C22','C30','C31','C32','C40','C41')
TUNED=('C00','C01','C40','C41')
GROUP={'C00':'A1','C01':'A1','C40':'B1','C41':'B1'}
ROOTREL=Path('experiment/payload')

def die(s):raise RuntimeError('[STOP] '+s)
def must(c,s):
 if not c:die(s)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def j(p):return json.loads(Path(p).read_text())
def rows(p):
 with Path(p).open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def csvout(p,rs,fields):
 with p.open('x',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rs)
def dump(p,o):
 with p.open('x') as f:f.write(json.dumps(o,indent=2,sort_keys=True,allow_nan=False)+'\n')
def key(r):return round(float(r['Mach']),9),round(float(r['alpha']),9)
def inside(r,conf):
 return (float(conf['mach_min'])-1e-10<=float(r['Mach'])<=float(conf['mach_max'])+1e-10 and
         float(conf['alpha_min'])-1e-10<=float(r['alpha'])<=float(conf['alpha_max'])+1e-10)
def safe_rel(dest,anchor):
 must(dest.resolve()!=anchor.resolve() and not dest.resolve().is_relative_to(anchor.resolve()),'Output cannot be within immutable input')

def validate_inputs(frozen,classic,proposals):
 must(frozen.name=='new_baseline_complete_frozen','Must use immutable Stage3 frozen directory')
 marker=j(frozen/'FROZEN_OK.json');must(marker.get('complete') is True,'Frozen marker incomplete')
 must(marker['manifest_sha256']==STAGE3_MANIFEST and sha(frozen/'FILE_MANIFEST.json')==STAGE3_MANIFEST,'Unexpected immutable Stage3 hash')
 must(marker.get('stage3_coverage',{}).get('ref2000')==2000 and marker['stage3_coverage']['anchors']==85,'Wrong frozen reference')
 report=j(classic/'02_NUMERICAL_REPORT.json')
 must(report.get('all_14_numerically_ready') is True,'Fourteen classical solves not ready')
 must(report['counts']=={'MISSING':0,'REVIEW':0,'NUMERIC_READY_BRANCH_NOT_GLOBALLY_CERTIFIED':14},'Unexpected classical statuses')
 tasks=j(classic/'01_TASKS.json');must(len(tasks)==14 and len(report['points'])==14,'14 task/report rows required')
 proposals_csv=proposals/'03_OFF_GRID_ANCHOR_PROPOSALS_UNQUALIFIED.csv'
 proposal_rows=rows(proposals_csv)
 must(len(proposal_rows)==14,'Fourteen offgrid proposals missing')
 must([t['anchor_id'] for t in tasks]==[r['proposal_id'] for r in proposal_rows],'Proposal/task order changed')
 must(all(t['no_REF2000_label_use'] is True for t in tasks),'Reference leakage flag')
 old_index=rows(frozen/ROOTREL/'assets/MODAL_REFERENCE_INDEX_85.csv')
 must(len(old_index)==85 and len({key(r) for r in old_index})==85,'N85 index damaged')
 refs=rows(frozen/'upstream_frozen_B/reference/01_ALL_2000_NUMERIC_CANDIDATES.csv')
 must(len(refs)==2000,'REF2000 not 2000')
 occupy={key(r) for r in old_index};refcoords={key(r) for r in refs}
 must(len(refcoords)==2000,'REF2000 coordinates duplicated')
 configs={c:j(frozen/ROOTREL/'configs'/f'{c}.json') for c in ORIGINAL}
 for i,(t,r,rep) in enumerate(zip(tasks,proposal_rows,report['points'])):
  must(int(t['index'])==i and int(rep['index'])==i,'Classical row index invalid')
  must(rep['status']=='NUMERIC_READY_BRANCH_NOT_GLOBALLY_CERTIFIED','Numerical status not ready')
  must(t['anchor_id']==r['proposal_id']==rep['anchor_id'],'Classical proposal ID disagreement')
  must(key(t)==key(r)==key(rep),'Classical coordinates disagreement')
  must(key(t) not in occupy and key(t) not in refcoords,'Offgrid point overlaps previous labels/reference')
  occupy.add(key(t))
  result=classic/'results'/f'task_{i:02d}'/'RESULT.json'
  modes=classic/'results'/f'task_{i:02d}'/'modal_arrays.npz'
  must(result.is_file() and modes.is_file(),'Classical source files missing')
  obj=j(result)
  must(sha(result)==rep['result_sha256'] and sha(modes)==rep['modal_npz_sha256'],'Classical report/checksums differ')
  must(obj.get('provisional_numeric_modal_pass') is True and not obj.get('errors') and not obj.get('branch_review_flags'),'Classical numerical errors')
  must(obj.get('selected_spectral') is not None and key(obj)==key(t),'Spectral root mismatch')
  eligible=set(r['eligible_charts'].split(';'))
  must(eligible and eligible<=set(TUNED),'Unknown eligible chart')
  exp_group='A1' if r['region']=='S4_A_LOW_M' else 'B1'
  must((i<8 and exp_group=='A1') or (i>=8 and exp_group=='B1'),'Unrecognized pilot partition')
  # All geometric recipients must match declared eligibility, or no causal ablation interpretation.
  geom={c for c in TUNED if GROUP[c]==exp_group and inside(r,configs[c])}
  must(eligible==geom,'Proposed chart eligibility conflicts with frozen geometry: '+r['proposal_id']+': '+str((eligible,geom)))
 for c in ORIGINAL:
  must((frozen/ROOTREL/'runs'/c/'final_checkpoint.pt').is_file(),'Frozen checkpoint absent: '+c)
 source_index=frozen/ROOTREL/'assets/MODAL_REFERENCE_INDEX_85.csv'
 return old_index,configs,tasks,report,sha(source_index),sha(proposals_csv)

def build(frozen,classic,proposals,out):
 must(not out.exists(),'Payload already exists; no overwrite')
 must(out.parent.is_dir(),'Create output parent first')
 for inp in (frozen,classic,proposals):safe_rel(out,inp)
 old_index,configs,tasks,report,idxsha,propsha=validate_inputs(frozen,classic,proposals)
 tmp=Path(tempfile.mkdtemp(prefix='.'+out.name+'_PARTIAL_',dir=out.parent))
 try:
  base=frozen/ROOTREL
  shutil.copytree(base/'code',tmp/'code')
  helper=tmp/'code/scripts/pinn_supersonic/modal_n76_supervision_v1.py'
  must(helper.is_file(),'Frozen modal helper absent')
  text=helper.read_text()
  swaps={"if len(index_rows)!=85: raise RuntimeError('Expected exactly 85 nominal modal references')":
         "if len(index_rows)!=99: raise RuntimeError('Expected exactly 99 nominal modal references')",
         "if len(index)!=85: raise RuntimeError('Duplicate N85 modal coordinate')":
         "if len(index)!=99: raise RuntimeError('Duplicate N99 modal coordinate')"}
  for old,new in swaps.items():
   must(text.count(old)==1,'Unexpected helper: '+old);text=text.replace(old,new)
  ast.parse(text)
  helper.chmod(helper.stat().st_mode|0o200);helper.write_text(text)
  (tmp/'assets/modes').mkdir(parents=True);(tmp/'assets/results').mkdir(parents=True)
  (tmp/'reference_runs').mkdir();(tmp/'reference_configs').mkdir();(tmp/'reference_datasets').mkdir()
  (tmp/'configs').mkdir();(tmp/'datasets').mkdir();(tmp/'runs').mkdir()
  # Preserve all fourteen original checkpoints and their reference configurations bytewise.
  originals={}
  for c in ORIGINAL:
   src=base/'runs'/c/'final_checkpoint.pt'
   (tmp/'reference_runs'/c).mkdir()
   shutil.copy2(src,tmp/'reference_runs'/c/src.name)
   shutil.copy2(base/'configs'/f'{c}.json',tmp/'reference_configs'/f'{c}.json')
   shutil.copy2(base/'datasets'/f'{c}_anchors.csv',tmp/'reference_datasets'/f'{c}_anchors.csv')
   originals[c]=sha(src)
   must(sha(tmp/'reference_runs'/c/'final_checkpoint.pt')==originals[c],'Checkpoint copy mismatch')
  newindex=[];fields=list(old_index[0]);need={'anchor_id','Mach','alpha','cr','ci','mode_npz','source_result','mode_npz_sha256','source_result_sha256'}
  must(need<=set(fields),'Modal index N85 schema incompatible')
  for r in old_index:
   i=int(r['anchor_id'])
   must(i in range(85),'Old anchor ID not in [0,84]')
   mode=base/'assets/modes'/f'anchor_{i:03d}.npz';res=base/'assets/results'/f'anchor_{i:03d}.json'
   must(sha(mode)==r['mode_npz_sha256'] and sha(res)==r['source_result_sha256'],'Old target changed '+str(i))
   shutil.copy2(mode,tmp/'assets/modes'/mode.name);shutil.copy2(res,tmp/'assets/results'/res.name)
   v=dict(r);v['mode_npz']=str(out/'assets/modes'/mode.name);v['source_result']=str(out/'assets/results'/res.name)
   newindex.append(v)
  next_ids={}
  for t,rep in zip(tasks,report['points']):
   i=int(t['index']);num=85+i
   mode=classic/'results'/f'task_{i:02d}'/'modal_arrays.npz';res=classic/'results'/f'task_{i:02d}'/'RESULT.json'
   shutil.copy2(mode,tmp/'assets/modes'/f'anchor_{num:03d}.npz')
   shutil.copy2(res,tmp/'assets/results'/f'anchor_{num:03d}.json')
   ob=j(res);values={'anchor_id':str(num),'Mach':str(t['Mach']),'alpha':str(t['alpha']),
     'cr':str(ob['selected_spectral']['cr']),'ci':str(ob['selected_spectral']['ci']),
     'mode_npz':str(out/'assets/modes'/f'anchor_{num:03d}.npz'),
     'source_result':str(out/'assets/results'/f'anchor_{num:03d}.json'),
     'mode_npz_sha256':sha(tmp/'assets/modes'/f'anchor_{num:03d}.npz'),
     'source_result_sha256':sha(tmp/'assets/results'/f'anchor_{num:03d}.json'),
     'historical_mach_split':'train','reference_status':'LOCAL_NUMERIC_PASS_BRANCH_NOT_GLOBALLY_CERTIFIED'}
   v={k:values.get(k,'') for k in fields};newindex.append(v);next_ids[t['anchor_id']]=v
  must(len(newindex)==99 and len({key(r) for r in newindex})==99,'N99 duplicate/missing coordinates')
  csvout(tmp/'assets/MODAL_REFERENCE_INDEX_99.csv',newindex,fields)
  changes={}
  for c in TUNED:
   conf=json.loads(json.dumps(configs[c]));origrows=rows(base/'datasets'/f'{c}_anchors.csv')
   must(origrows,'Old chart anchor dataset empty: '+c)
   cols=list(origrows[0]);must({'Mach','alpha','cr','ci','mach_split','usable_as_training_anchor'}<=set(cols),'Training data schema changed')
   subset=[];existing=set()
   for row in origrows:
    k=key(row);must(k not in existing,'Old chart duplicate anchor '+c);existing.add(k);subset.append(dict(row))
   added=[]
   for t in tasks:
    reg='A1' if t['region']=='S4_A_LOW_M' else 'B1'
    if reg!=GROUP[c] or not inside(t,configs[c]):continue
    v=next_ids[t['anchor_id']]
    must(key(v) not in existing,'Already supervised coordinate '+t['anchor_id'])
    r={k:'' for k in cols}
    r.update({'Mach':v['Mach'],'alpha':v['alpha'],'cr':v['cr'],'ci':v['ci'],
              'mach_split':'train','usable_as_training_anchor':'True'})
    if 'omega_i' in r:r['omega_i']=str(float(v['alpha'])*float(v['ci']))
    if 'charts' in r:r['charts']=c
    if 'primary_chart' in r:r['primary_chart']=c
    if 'point_role' in r:r['point_role']='new_stage4_off_grid_anchor'
    if 'anchor_id' in r:r['anchor_id']=v['anchor_id']
    subset.append(r);added.append(t['anchor_id']);existing.add(key(v))
   must(added,'Targeted chart got no new references: '+c)
   subset.sort(key=lambda r:(float(r['Mach']),float(r['alpha'])))
   must(all(inside(r,conf) for r in subset),'Old/new dataset row outside chart geometry '+c)
   stem=f'S4_{GROUP[c]}_{c}'
   dataset=tmp/'datasets'/f'{stem}_anchors.csv';csvout(dataset,subset,cols)
   conf['experiment']='stage4_AB_anchor_density_v1'
   conf['dataset_file']=str(out/'datasets'/dataset.name)
   conf['output_dir']=str(out/'runs'/stem)
   conf['modal_reference_index']=str(out/'assets/MODAL_REFERENCE_INDEX_99.csv')
   conf['n_spectral_anchors']=len(subset)
   conf['n_modal_anchors']=len(subset)
   must(conf['use_modal_supervision'] is True and conf['use_spectral_supervision'] is True,'Supervision disabled '+c)
   must(conf['model']==configs[c]['model'] and conf['loss_weights']==configs[c]['loss_weights'] and conf['seed']==configs[c]['seed'],'Model/weights/seed changed')
   must(all(conf[k]==configs[c][k] for k in ('mach_min','mach_max','alpha_min','alpha_max')),'Chart bounds changed')
   confpath=tmp/'configs'/f'{stem}.json';dump(confpath,conf)
   changes[c]={'run_name':stem,'stage':GROUP[c],'n_old':len(origrows),'n_added':len(added),
              'new_ids':added,'n_total':len(subset),'config_sha256':sha(confpath),'dataset_sha256':sha(dataset),
              'baseline_checkpoint_sha256':originals[c]}
  manifest={'version':'KH_SUP_STAGE4_AB_ANCHOR_DENSITY_V1',
    'strategy':'4 charts train from scratch with unchanged seed/loss/architecture/stage budget; others untouched',
    'frozen_stage3_manifest_sha256':STAGE3_MANIFEST,
    'frozen_stage3_marker_sha256':sha(frozen/'FROZEN_OK.json'),
    'input_classical_report_sha256':sha(classic/'02_NUMERICAL_REPORT.json'),
    'classical_inputs_sha256':sha(classic/'00_INPUTS.json'),
    'original_N85_index_sha256':idxsha,'proposals_csv_sha256':propsha,
    'index_99_sha256':sha(tmp/'assets/MODAL_REFERENCE_INDEX_99.csv'),
    'trainer_sha256':sha(tmp/'code/scripts/pinn_supersonic/train_global_supersonic_kappa_q_logamp_continuousM.py'),
    'modal_helper_sha256':sha(helper),'original_checkpoint_sha256':originals,
    'new_charts':changes,'n_anchors':99,'n_original_anchors':85,'n_new_anchors':14,
    'n_retrained_charts':4,'stage_steps':[2000,4000,4000],
    'no_REF2000_labels_or_modes_in_training':True,'global_branch_certification':False,
    'REF2000_is_diagnostic_not_holdout':True,'sealed_test_untouched':True}
  dump(tmp/'STAGE4_INPUT_MANIFEST.json',manifest)
  os.rename(tmp,out)
 except Exception:
  print('[PARTIAL OUTPUT PRESERVED]',tmp,flush=True)
  raise
 print('[READY] 99 locally validated modal+spectral anchors, 14 untouched stage3 baseline checkpoints, 4 independent training configs',flush=True)
 for c in TUNED:
  v=changes[c];print('[CHART]',c,'group',v['stage'],'original',v['n_old'],'added',v['n_added'],'total',v['n_total'],flush=True)
 print('[NOTE] Numeric-ready modes are not global physical branch certificates',flush=True)

def preflight(frozen,classic,proposals,out,chart=None):
 _,conf,tasks,_,idx,props=validate_inputs(frozen,classic,proposals)
 m=j(out/'STAGE4_INPUT_MANIFEST.json')
 must(m['frozen_stage3_marker_sha256']==sha(frozen/'FROZEN_OK.json'),'Stage3 freeze marker changed')
 must(m['input_classical_report_sha256']==sha(classic/'02_NUMERICAL_REPORT.json'),'Classical report changed')
 must(m['original_N85_index_sha256']==idx and m['proposals_csv_sha256']==props,'Input index/proposals changed')
 must(m['index_99_sha256']==sha(out/'assets/MODAL_REFERENCE_INDEX_99.csv'),'N99 index changed')
 must(len(rows(out/'assets/MODAL_REFERENCE_INDEX_99.csv'))==99,'N99 index count invalid')
 must(m['trainer_sha256']==sha(out/'code/scripts/pinn_supersonic/train_global_supersonic_kappa_q_logamp_continuousM.py'),'Trainer changed')
 must(m['modal_helper_sha256']==sha(out/'code/scripts/pinn_supersonic/modal_n76_supervision_v1.py'),'Modal helper changed')
 for c in ORIGINAL:
  p=out/'reference_runs'/c/'final_checkpoint.pt'
  must(sha(p)==m['original_checkpoint_sha256'][c],'Copied old checkpoint changed '+c)
 for c in TUNED:
  v=m['new_charts'][c];stem=v['run_name']
  must(sha(out/'configs'/f'{stem}.json')==v['config_sha256'],'Config changed '+stem)
  must(sha(out/'datasets'/f'{stem}_anchors.csv')==v['dataset_sha256'],'Data changed '+stem)
  cc=j(out/'configs'/f'{stem}.json')
  rr=rows(out/'datasets'/f'{stem}_anchors.csv')
  must(len(rr)==cc['n_modal_anchors']==cc['n_spectral_anchors']==v['n_total'],'Local training anchor count differs '+stem)
  must(all(inside(r,conf[c]) for r in rr),'Dataset outside geometry '+c)
  must(cc['model']==conf[c]['model'] and cc['loss_weights']==conf[c]['loss_weights'] and cc['seed']==conf[c]['seed'],'Model protocol changed '+c)
  if c==chart:must(not (out/'runs'/stem).exists(),'Existing training run; never overwrite '+stem)
 print('[STAGE4 PREFLIGHT PASS] 99 reference modes, 4 targeted new charts, 14 original checkpoints immutable',flush=True)

def main():
 a=argparse.ArgumentParser();
 for n in ('frozen3','classical','proposals','out'):a.add_argument('--'+n,type=Path,required=True)
 op=a.add_mutually_exclusive_group(required=True);op.add_argument('--prepare',action='store_true');op.add_argument('--preflight',action='store_true')
 a.add_argument('--verify-chart',choices=TUNED)
 args=a.parse_args();kwargs=[getattr(args,n).resolve() for n in ('frozen3','classical','proposals','out')]
 if args.prepare:must(not args.verify_chart,'Chart option not allowed during prepare');build(*kwargs)
 else:preflight(*kwargs,chart=args.verify_chart)
if __name__=='__main__':main()

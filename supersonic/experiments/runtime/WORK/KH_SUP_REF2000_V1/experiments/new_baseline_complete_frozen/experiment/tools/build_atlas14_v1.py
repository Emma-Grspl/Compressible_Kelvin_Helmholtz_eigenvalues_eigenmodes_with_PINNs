#!/usr/bin/env python3
"""Create independent stage-3 14-chart atlas input from immutable B+modal + 9 qualified modes.
Old 12 checkpoint bytes remain unchanged. Only C40/C41 will train, with exact B training protocol.
The old B+modal modal helper is modified solely to require 85 index entries, not 76.
"""
from __future__ import annotations
import argparse,csv,hashlib,json,os,shutil,tempfile
from pathlib import Path
CHARTS=('C00','C01','C02','C10','C11','C12','C20','C21','C22','C30','C31','C32')
NEW=('C40','C41');PARENTS={'C40':'C30','C41':'C32'}
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def j(p):return json.loads(Path(p).read_text())
def csvrows(p):
 with Path(p).open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def writecsv(p,rows,fields):
 with p.open('x',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
def check(c,s):
 if not c:raise RuntimeError('[STOP] '+s)
def coord(r):return (round(float(r['Mach']),9),round(float(r['alpha']),9))
def dump(v):return json.dumps(v,sort_keys=True,indent=2,allow_nan=False)+'\n'

def inputs(frozen,geo,classic):
 fs=j(frozen/'FROZEN_OK.json');check(fs.get('complete') is True,'FROZEN B absent')
 geom=j(geo/'00_GEOMETRY_PLAN.json');check(geom['covered_ref2000']==2000 and geom['n_total_charts']==14,'Bad geometry')
 check(geom['frozen_B_marker_sha256']==sha(frozen/'FROZEN_OK.json'),'Geometry and frozen B differ')
 report=j(classic/'02_NUMERICAL_REPORT.json')
 check(report.get('all_9_numerically_ready') is True,'Nine new classical eigenpairs NOT numerically ready')
 check(report['counts']=={'MISSING':0,'REVIEW':0,'NUMERIC_READY_BRANCH_NOT_GLOBALLY_CERTIFIED':9},'New classical QC incomplete')
 task=j(classic/'01_TASKS.json');check(len(task)==9,'Wrong new task count')
 frozen_manifest={x['path']:x['sha256'] for x in j(frozen/'FILE_MANIFEST.json')['files']}
 def source(rel):
  check(rel in frozen_manifest,'Missing frozen file '+rel)
  p=frozen/rel;check(p.is_file() and sha(p)==frozen_manifest[rel],'Changed frozen file '+rel)
  return p
 return geom,report,task,source

def create(frozen,geo,classic,out):
 check(not out.exists(),'Payload already exists; no overwrite')
 check(out.parent.is_dir(),'Output parent directory absent')
 for root in (frozen,geo,classic):check(out!=root and out not in root.parents and root not in out.parents,'Output conflicts with source')
 geom,report,tasks,source=inputs(frozen,geo,classic)
 oldidx=csvrows(source('experiment/payload/assets/MODAL_REFERENCE_INDEX_76.csv'))
 check(len(oldidx)==76 and len({coord(x) for x in oldidx})==76,'Invalid old index')
 newidx=[]
 tmp=Path(tempfile.mkdtemp(prefix='.'+out.name+'_stage_',dir=out.parent))
 try:
  source('experiment/payload/code/scripts/pinn_supersonic/train_global_supersonic_kappa_q_logamp_continuousM.py')
  shutil.copytree(frozen/'experiment/payload/code',tmp/'code')
  for p in (tmp/'code',*tmp.rglob('*')):
   if p.is_dir():p.chmod(p.stat().st_mode|0o700)
  helper=tmp/'code/scripts/pinn_supersonic/modal_n76_supervision_v1.py'
  helper.chmod(helper.stat().st_mode|0o600)
  h=helper.read_text()
  old="if len(index_rows)!=76: raise RuntimeError('Expected exactly 76 nominal modal references')"
  new="if len(index_rows)!=85: raise RuntimeError('Expected exactly 85 nominal modal references')"
  check(h.count(old)==1,'Unexpected original modal helper line')
  h=h.replace(old,new)
  old2="if len(index)!=76: raise RuntimeError('Duplicate N76 modal coordinate')"
  new2="if len(index)!=85: raise RuntimeError('Duplicate N85 modal coordinate')"
  check(h.count(old2)==1,'Unexpected original modal index check')
  h=h.replace(old2,new2)
  helper.write_text(h)
  for folder in ('configs','datasets','runs','assets/modes','assets/results'):(tmp/folder).mkdir(parents=True,exist_ok=False)
  # Preserve all existing 12 checkpoints/logs/configs/datasets exactly bytewise.
  for ch in CHARTS:
   shutil.copytree(source(f'experiment/payload/runs/{ch}/final_checkpoint.pt').parent,tmp/'runs'/ch)
   for part,suffix in (('configs','.json'),('datasets','_anchors.csv')):
    p=source(f'experiment/payload/{part}/{ch}{suffix}')
    shutil.copy2(p,tmp/part/p.name)
  # Copy 76 actual supervised classical modes: new experiment never dereferences live B paths.
  for row in oldidx:
   i=int(row['anchor_id'])
   for kind,suffix,field in (('modes','.npz','mode_npz_sha256'),('results','.json','source_result_sha256')):
    r=f'experiment/payload/assets/{kind}/anchor_{i:03d}{suffix}'
    p=source(r)
    check(sha(p)==row[field],'Historical mode/result checksum changed: '+str(i))
    shutil.copy2(p,tmp/'assets'/kind/p.name)
   entry=dict(row)
   entry['mode_npz']=str(out/'assets/modes'/f'anchor_{i:03d}.npz')
   entry['source_result']=str(out/'assets/results'/f'anchor_{i:03d}.json')
   newidx.append(entry)
  # Nine genuine P3 results, cannot be imported from REF2000 labels.
  bynew={};fields=list(oldidx[0]);new_index_set=set()
  for t in tasks:
   i=int(t['index']);num=76+i
   sr=classic/'results'/f'task_{i:02d}'/'RESULT.json'
   sp=classic/'results'/f'task_{i:02d}'/'modal_arrays.npz'
   check(sr.is_file() and sp.is_file(),'New classical missing task '+str(i))
   result=j(sr)
   check(result['provisional_numeric_modal_pass'] is True and not result['errors'] and not result['branch_review_flags'], 'Classical new task not accepted '+str(i))
   check(result['selected_spectral'] is not None,'New spectral root absent')
   check(result['anchor_id']==t['anchor_id'] and abs(float(result['Mach'])-t['Mach'])<1e-12 and abs(float(result['alpha'])-t['alpha'])<1e-12,'New classical coordinate mismatch')
   rep=report['points'][i];check(rep['index']==i and rep['result_sha256']==sha(sr) and rep['modal_npz_sha256']==sha(sp),'Classical report hashes mismatch')
   dstm=tmp/'assets/modes'/f'anchor_{num:03d}.npz';dstr=tmp/'assets/results'/f'anchor_{num:03d}.json'
   shutil.copy2(sp,dstm);shutil.copy2(sr,dstr)
   row={field:'' for field in fields}
   values={'anchor_id':str(num),'Mach':str(t['Mach']),'alpha':str(t['alpha']),
     'cr':str(result['selected_spectral']['cr']),'ci':str(result['selected_spectral']['ci']),
     'mode_npz':str(out/'assets/modes'/dstm.name),'source_result':str(out/'assets/results'/dstr.name),
     'mode_npz_sha256':sha(dstm),'source_result_sha256':sha(dstr),
     'historical_mach_split':'train','reference_status':'LOCAL_NUMERIC_PASS_BRANCH_NOT_GLOBALLY_CERTIFIED'}
   row.update({k:v for k,v in values.items() if k in row})
   check(all(k in row for k in ('anchor_id','mode_npz','source_result','Mach','alpha','cr','ci')),'Modal index missing required columns')
   new_index_set.add(coord(row));newidx.append(row);bynew[t['anchor_id']]={'id':num,'row':row}
  check(len(newidx)==85 and len({coord(x) for x in newidx})==85,'N85 is not 85 unique coordinates')
  writecsv(tmp/'assets/MODAL_REFERENCE_INDEX_85.csv',newidx,fields)
  # Existing chart local datasets can have extra metadata fields; preserve the exact
  # schema but do not fabricate metadata for the nine new points.
  oldrows={}
  for ch in CHARTS:
   for r in csvrows(tmp/'datasets'/f'{ch}_anchors.csv'):
    oldrows.setdefault(coord(r),r)
  chartinfo={}
  for newchart,parent in PARENTS.items():
   box=geom['new_chart_bounds'][newchart]
   template=j(tmp/'configs'/f'{parent}.json')
   parent_rows=csvrows(tmp/'datasets'/f'{parent}_anchors.csv')
   cols=list(parent_rows[0]);check(all(x in cols for x in ('Mach','alpha','cr','ci','mach_split','usable_as_training_anchor')),'Dataset required fields missing')
   subset=[];keys=set()
   # Old 76 are available as bridge supervision targets (already trained elsewhere).
   for item in oldidx:
    m=float(item['Mach']);a=float(item['alpha'])
    if box['mach_min']-1e-12<=m<=box['mach_max']+1e-12 and box['alpha_min']-1e-12<=a<=box['alpha_max']+1e-12:
     original=oldrows.get(coord(item));check(original is not None,'Old bridge row missing')
     r={k:original.get(k,'') for k in cols}
     r.update({'Mach':str(m),'alpha':str(a),'cr':item['cr'],'ci':item['ci'],
       'mach_split':'train','usable_as_training_anchor':'True'})
     if 'charts' in r:r['charts']=newchart
     if 'primary_chart' in r:r['primary_chart']=newchart
     subset.append(r);keys.add(coord(r))
   for t in tasks:
    m=float(t['Mach']);a=float(t['alpha'])
    if box['mach_min']-1e-12<=m<=box['mach_max']+1e-12 and box['alpha_min']-1e-12<=a<=box['alpha_max']+1e-12:
     item=bynew[t['anchor_id']]['row'];r={k:'' for k in cols}
     r.update({'Mach':item['Mach'],'alpha':item['alpha'],'cr':item['cr'],'ci':item['ci'],
       'mach_split':'train','usable_as_training_anchor':'True'})
     if 'omega_i' in r:r['omega_i']=str(float(item['alpha'])*float(item['ci']))
     if 'charts' in r:r['charts']=newchart
     if 'primary_chart' in r:r['primary_chart']=newchart
     if 'point_role' in r:r['point_role']='new_anchor_stage3'
     if 'anchor_id' in r:r['anchor_id']=item['anchor_id']
     subset.append(r);keys.add(coord(r))
   check(len(subset)==len(keys) and len(subset)>=4,'Chart insufficient/duplicated anchors '+newchart)
   subset.sort(key=lambda r:(float(r['Mach']),float(r['alpha'])))
   path=tmp/'datasets'/f'{newchart}_anchors.csv';writecsv(path,subset,cols)
   conf=dict(template)
   conf.update(box)
   conf['experiment']='new_baseline_complete_v1'
   conf['dataset_file']=str(out/'datasets'/path.name)
   conf['output_dir']=str(out/'runs'/newchart)
   conf['modal_reference_index']=str(out/'assets/MODAL_REFERENCE_INDEX_85.csv')
   conf['use_modal_supervision']=True
   conf['use_spectral_supervision']=True
   conf['n_spectral_anchors']=len(subset)
   conf['n_modal_anchors']=len(subset)
   (tmp/'configs'/f'{newchart}.json').write_text(dump(conf))
   chartinfo[newchart]={'parent_chart':parent,'n_local_modal_spectral_uses':len(subset),
    'n_new_anchors':sum(coord(r) in new_index_set for r in subset),'bounds':box,
    'config_sha256':sha(tmp/'configs'/f'{newchart}.json'),'dataset_sha256':sha(path),
    'model_architecture_unchanged':conf['model']==template['model'],
    'all_loss_weights_unchanged':conf['loss_weights']==template['loss_weights'],
    'seed_unchanged':conf['seed']==template['seed']}
   check(chartinfo[newchart]['model_architecture_unchanged'] and chartinfo[newchart]['all_loss_weights_unchanged'] and chartinfo[newchart]['seed_unchanged'],'Historical model/weights/seed unexpectedly changed')
  info={'version':'KH_SUP_NEW_BASELINE_COMPLETE_TRAINING_INPUT_V1',
    'strategy':'12 old checkpoint bytes copied untouched, only two new charts trained from scratch',
    'frozen_B_sha256':sha(frozen/'FROZEN_OK.json'),'geometry_sha256':sha(geo/'00_GEOMETRY_PLAN.json'),
    'new9_report_sha256':sha(classic/'02_NUMERICAL_REPORT.json'),
    'original_chart_runs':{ch:sha(tmp/'runs'/ch/'final_checkpoint.pt') for ch in CHARTS},
    'new_charts':chartinfo,'modal_index_sha256':sha(tmp/'assets/MODAL_REFERENCE_INDEX_85.csv'),
    'patched_only_index_cardinality_helper':sha(helper),
    'trainer_sha256':sha(tmp/'code/scripts/pinn_supersonic/train_global_supersonic_kappa_q_logamp_continuousM.py'),
    'training_steps':[2000,4000,4000],'label_budget_original':76,'label_budget_new':9,'unique_label_budget':85,
    'reference_warning':'REF2000 used for geometric chart coverage, NEVER as new supervised eigenpair data; branch not globally certified',
    'test_status':'historical sealed independent test not used'}
  (tmp/'STAGE3_INPUT_MANIFEST.json').write_text(dump(info))
  os.rename(tmp,out)
 except Exception:
  print('[INCOMPLETE STAGE]',tmp,'retained for investigation');raise
 print('[READY] 12 original checkpoints copied bytewise; 2 new trainable charts; all 85 modes in isolated payload')
 print('[CONFIGS]',json.dumps(chartinfo,indent=2))
 print('[GATE] Run preflight and modal gradient check before GPU training')

def preflight(frozen,geo,classic,out,verify_chart=None):
 info=j(out/'STAGE3_INPUT_MANIFEST.json')
 check(info['frozen_B_sha256']==sha(frozen/'FROZEN_OK.json'),'Frozen B changed')
 check(info['geometry_sha256']==sha(geo/'00_GEOMETRY_PLAN.json'),'Geometry changed')
 check(info['new9_report_sha256']==sha(classic/'02_NUMERICAL_REPORT.json'),'Classical results changed')
 check(info['modal_index_sha256']==sha(out/'assets/MODAL_REFERENCE_INDEX_85.csv'),'N85 modal index changed')
 check(len(csvrows(out/'assets/MODAL_REFERENCE_INDEX_85.csv'))==85,'N85 index incomplete')
 for ch in CHARTS:
  check(sha(out/'runs'/ch/'final_checkpoint.pt')==info['original_chart_runs'][ch],'Old checkpoint modified '+ch)
 for ch in NEW:
  v=info['new_charts'][ch]
  check(sha(out/'configs'/f'{ch}.json')==v['config_sha256'],'New config modified '+ch)
  check(sha(out/'datasets'/f'{ch}_anchors.csv')==v['dataset_sha256'],'New dataset modified '+ch)
  cfg=j(out/'configs'/f'{ch}.json');data=csvrows(out/'datasets'/f'{ch}_anchors.csv')
  check(len(data)==v['n_local_modal_spectral_uses'] and cfg['n_spectral_anchors']==len(data) and cfg['n_modal_anchors']==len(data),'Count mismatch '+ch)
  check(all(str(r['mach_split']).lower()=='train' and str(r['usable_as_training_anchor']).lower() in ('true','1','yes') for r in data),'Nontraining anchor in '+ch)
  if verify_chart is None or verify_chart==ch:
   check(not (out/'runs'/ch).exists(),'New run directory already exists '+ch)
 print('[STAGE3 PREFLIGHT PASS] 12 old frozen models unaffected, two new N85 spectral+modal charts ready')

def main():
 ap=argparse.ArgumentParser()
 for name in ('frozen','geometry','classical','out'):ap.add_argument('--'+name,required=True,type=Path)
 act=ap.add_mutually_exclusive_group(required=True);act.add_argument('--prepare',action='store_true');act.add_argument('--preflight',action='store_true')
 ap.add_argument('--verify-chart',choices=NEW)
 a=ap.parse_args();vals=[getattr(a,x).resolve() for x in ('frozen','geometry','classical','out')]
 if a.prepare:
  check(a.verify_chart is None,'verify-chart cannot be combined with prepare');create(*vals)
 else:preflight(*vals,verify_chart=a.verify_chart)
if __name__=='__main__':main()

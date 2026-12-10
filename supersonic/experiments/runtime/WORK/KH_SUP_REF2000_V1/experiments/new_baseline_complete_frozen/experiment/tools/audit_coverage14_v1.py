#!/usr/bin/env python3
"""Independent stage3 14-chart REF2000 spectral audit: primarily COVERAGE.
Never selects oracle expert; all chart predictions and overlaps retained.
REF2000 is diagnostic set and not untouched test. Read-only checkpoints.
"""
from __future__ import annotations
import argparse,hashlib,json,os,tempfile,sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
CHARTS=('C00','C01','C02','C10','C11','C12','C20','C21','C22','C30','C31','C32','C40','C41')
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def require(b,msg):
 if not b:raise RuntimeError('[STOP] '+msg)
def coord(m,a):return(round(float(m),9),round(float(a),9))
def bounds(df,con):
 eps=1e-10
 return (df.Mach.between(float(con['mach_min'])-eps,float(con['mach_max'])+eps)&
         df.alpha.between(float(con['alpha_min'])-eps,float(con['alpha_max'])+eps))
def spectrum(model,frame):
 z=[];device=next(model.parameters()).device;dtype=next(model.parameters()).dtype
 with torch.no_grad():
  for start in range(0,len(frame),256):
   b=frame.iloc[start:start+256];a=torch.tensor(b.alpha.to_numpy(float),dtype=dtype,device=device).reshape(-1,1)
   m=torch.tensor(b.Mach.to_numpy(float),dtype=dtype,device=device).reshape(-1,1)
   cr,ci=model.get_spectrum(a,m)
   z.append(np.column_stack((cr.cpu().numpy().reshape(-1),ci.cpu().numpy().reshape(-1))))
 return np.concatenate(z) if z else np.zeros((0,2))
def stats(frame):
 if frame.empty:return {'n':0}
 result={'n':int(len(frame)),'unique_targets':int(frame.target_id.nunique())}
 for k in ('cr_abs_error','ci_abs_error','spectral_error'):
  x=frame[k].to_numpy(float);result[k+'_mean']=float(x.mean());result[k+'_p95']=float(np.quantile(x,.95));result[k+'_max']=float(x.max())
 return result

def main():
 a=argparse.ArgumentParser();a.add_argument('--payload',type=Path,required=True);a.add_argument('--frozen',type=Path,required=True);a.add_argument('--out',type=Path,required=True)
 args=a.parse_args();p=args.payload.resolve();f=args.frozen.resolve();out=args.out.resolve()
 require(not out.exists(),'Audit output exists');require(out!=p and p not in out.parents,'Output inside payload')
 require(out.parent.is_dir(),'Missing audit output parent')
 info=json.loads((p/'STAGE3_INPUT_MANIFEST.json').read_text());require(info['frozen_B_sha256']==sha(f/'FROZEN_OK.json'),'Frozen B changed')
 refpath=f/'frozen_baseline/reference/01_ALL_2000_NUMERIC_CANDIDATES.csv';require(refpath.is_file(),'Missing exact REF2000')
 ref=pd.read_csv(refpath);require(len(ref)==2000 and sorted(ref.target_id.astype(int))==list(range(2000)),'Bad REF2000 IDs')
 require(set(['Mach','alpha','cr','ci','source']).issubset(ref.columns),'Missing REF2000 columns')
 require(np.isfinite(ref[['Mach','alpha','cr','ci']].to_numpy(float)).all(),'Invalid reference values')
 index=pd.read_csv(p/'assets/MODAL_REFERENCE_INDEX_85.csv')
 require(len(index)==85 and len({coord(m,a) for m,a in zip(index.Mach,index.alpha)})==85,'Bad N85 index')
 keys={coord(m,a) for m,a in zip(index.Mach,index.alpha)}
 exclude=ref[[coord(m,a) in keys for m,a in zip(ref.Mach,ref.alpha)]].target_id.astype(int).tolist()
 require(len(exclude)==11,'Additional new labels collide with REF2000 or old train changed')
 available=ref[~ref.target_id.isin(exclude)].copy();require(len(available)==1989,'Unexpected available target count')
 configs={};for_geo=[]
 for ch in CHARTS:
  cp=p/'runs'/ch/'final_checkpoint.pt';require(cp.is_file(),'Missing checkpoint '+ch)
  config=json.loads((p/'configs'/f'{ch}.json').read_text())
  configs[ch]=config
  if ch in info['original_chart_runs']:require(sha(cp)==info['original_chart_runs'][ch],'Old checkpoint differs '+ch)
  for_geo.append(bounds(ref,config))
 coverage=np.column_stack([v.to_numpy(bool) for v in for_geo]).any(axis=1)
 require(int(coverage.sum())==2000,'Geometry FAIL: REF2000 uncovered='+str(ref.loc[~coverage,'target_id'].tolist()))
 sys.path.insert(0,str(p/'code'))
 from scripts.pinn_supersonic import train_global_supersonic_kappa_q_logamp_continuousM as trainer
 records=[];perchart={};verified_weights={}
 for ch in CHARTS:
  cpfile=p/'runs'/ch/'final_checkpoint.pt';checkpoint=torch.load(cpfile,map_location='cpu',weights_only=False)
  config=checkpoint['config'];require(isinstance(config,dict),'Bad checkpoint config '+ch)
  model=trainer.build_model(config).to('cpu')
  model.load_state_dict(checkpoint['model_state_dict'],strict=True);model.eval()
  subset=available[bounds(available,configs[ch])].copy()
  if subset.empty:
   print('[WARN]',ch,'no nonanchor REF2000 points covered',flush=True);continue
  data=spectrum(model,subset);subset['cr_pred']=data[:,0];subset['ci_pred']=data[:,1]
  subset['cr_abs_error']=abs(subset.cr_pred-subset.cr);subset['ci_abs_error']=abs(subset.ci_pred-subset.ci)
  subset['spectral_error']=np.hypot(subset.cr_pred-subset.cr,subset.ci_pred-subset.ci)
  require(np.isfinite(subset[['cr_pred','ci_pred','spectral_error']].to_numpy(float)).all(),'Nonfinite prediction '+ch)
  subset['chart']=ch;subset['checkpoint_sha256']=sha(cpfile)
  perchart[ch]=stats(subset);records.append(subset)
  print('[CHART]',ch,'targets',len(subset),'mean',perchart[ch]['spectral_error_mean'],'max',perchart[ch]['spectral_error_max'],flush=True)
 allpred=pd.concat(records,ignore_index=True)
 covered=set(allpred.target_id.astype(int));uncovered=sorted(set(available.target_id.astype(int))-covered)
 require(not uncovered,'1989 nonanchor targets NOT fully covered: '+str(uncovered[:20]))
 counts=allpred.groupby('target_id').size().rename('n_charts');allpred=allpred.merge(counts,left_on='target_id',right_index=True)
 seam=[]
 for tid,sub in allpred.groupby('target_id'):
  if len(sub)<2:continue
  z=sub[['cr_pred','ci_pred']].to_numpy(float);r=max((float(np.linalg.norm(z[i]-z[k])) for i in range(len(z)) for k in range(i+1,len(z))),default=0.)
  seam.append({'target_id':int(tid),'Mach':float(sub.Mach.iloc[0]),'alpha':float(sub.alpha.iloc[0]),'n_charts':len(sub),'chart_names':';'.join(sorted(sub.chart)),'max_interchart_spectral_distance':r})
 total=stats(allpred)
 ci_range=float(ref.ci.max()-ref.ci.min());cr_range=float(ref.cr.max()-ref.cr.min())
 total.update({'cr_normalized_mean_percent':100*total['cr_abs_error_mean']/cr_range,
    'ci_normalized_mean_percent':100*total['ci_abs_error_mean']/ci_range,
    'cr_normalized_max_percent':100*total['cr_abs_error_max']/cr_range,
    'ci_normalized_max_percent':100*total['ci_abs_error_max']/ci_range})
 summary={'version':'KH_SUP_NEW_BASELINE_COMPLETE_AUDIT_V1','ref2000_count':2000,'geometric_coverage':2000,
   'training_coordinate_overlaps_with_ref2000':len(exclude),'nontraining_ref2000_total':1989,
   'nontraining_ref2000_covered':len(covered),'uncovered_nontraining_ids':uncovered,
   'n_charts':len(CHARTS),'new_charts':['C40','C41'],'n_unique_training_anchors':85,
   'number_of_chart_predictions':len(allpred),'n_overlap_targets':len(seam),
   'per_chart':perchart,'all_chart_predictions':total,
   'original_12_checkpoint_SHA256_preserved':True,
   'reference_sha256':sha(refpath),'mode_index_sha256':sha(p/'assets/MODAL_REFERENCE_INDEX_85.csv'),
   'caveat':'Coverage on frozen 2000-point diagnostic REF2000; no independent sealed test. Error distributions per-chart not routed atlas.',
   'stage3_decision':'PASS geometric coverage' if len(covered)==1989 else 'FAIL'}
 tmp=Path(tempfile.mkdtemp(prefix='.'+out.name+'_stage_',dir=out.parent))
 try:
  (tmp/'00_SUMMARY.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n')
  allpred.sort_values(['target_id','chart']).to_csv(tmp/'01_ALL_14_CHART_PREDICTIONS.csv',index=False,float_format='%.16g')
  pd.DataFrame(seam,columns=('target_id','Mach','alpha','n_charts','chart_names','max_interchart_spectral_distance')).to_csv(tmp/'02_OVERLAP_SEAMS.csv',index=False)
  os.rename(tmp,out)
 except Exception:print('[INCOMPLETE]',tmp);raise
 print('[COVERAGE PASS] 2000/2000 geometry; 1989/1989 untrained REF2000 positions; NO oracle routing')
 print('[RESULT]',out)
if __name__=='__main__':main()

#!/usr/bin/env python3
"""Compare S4-A1, S4-B1, combined A1+B1 with fixed Stage3 REF2000 chart predictions.
Diagnostics on REF2000 are not an independent sealed test; no oracle chart routing.
"""
from __future__ import annotations
import argparse,csv,hashlib,json,os,sys,tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import torch
CHARTS=('C00','C01','C40','C41')
STEMS={c:'S4_'+('A1' if c in ('C00','C01') else 'B1')+'_'+c for c in CHARTS}
MANIFEST='8c063b25f6f668b46dbffa0e93722e2f84c3f40d7dcf0e8ada6d978a2a8441e4'

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def require(x,msg):
 if not x:raise RuntimeError('[STOP] '+msg)
def report_frame(frame,ranges):
 frame=frame.copy()
 for c in ('cr','ci'):
  frame[c+'_abs_err']=(frame[c+'_pred']-frame[c]).abs()
  frame[c+'_norm_pct']=100*frame[c+'_abs_err']/ranges[c]
  require(np.isfinite(frame[c+'_norm_pct'].to_numpy(float)).all(),'Nonfinite '+c)
 frame['both_pass']=(frame.cr_norm_pct<5)&(frame.ci_norm_pct<5)
 grouped=frame.groupby('target_id').both_pass.agg(['any','all']).rename(columns={'any':'any_pass','all':'all_pass'})
 hard=int((~grouped.any_pass).sum());routing=int((grouped.any_pass & ~grouped.all_pass).sum())
 out={'n_chart_predictions':int(len(frame)),'n_unique_coordinates':int(len(grouped)),
      'hard_no_chart_passes':hard,'routing_sensitive_diagnostic_only':routing,
      'all_charts_pass':int(grouped.all_pass.sum()),
      'charts_with_at_least_one_pass_diagnostic_only':int(grouped.any_pass.sum()),
      'no_oracle_routing':True,'reference_branch_not_globally_certified':True}
 for c in ('cr','ci'):
  arr=frame[c+'_norm_pct'].to_numpy(float)
  out[c]={'mean_norm_pct':float(arr.mean()),'max_norm_pct':float(arr.max()),
          'n_chart_prediction_failures':int((arr>=5).sum())}
 out['per_chart']={}
 for name,g in frame.groupby('chart'):
  out['per_chart'][name]={'n':int(len(g)),
      'cr_mean_pct':float(g.cr_norm_pct.mean()),'cr_max_pct':float(g.cr_norm_pct.max()),
      'ci_mean_pct':float(g.ci_norm_pct.mean()),'ci_max_pct':float(g.ci_norm_pct.max()),
      'cr_fail':int((g.cr_norm_pct>=5).sum()),'ci_fail':int((g.ci_norm_pct>=5).sum())}
 return out,grouped

def spectrum(model,frame):
 vals=[];model.eval();device=next(model.parameters()).device;dtype=next(model.parameters()).dtype
 with torch.no_grad():
  for start in range(0,len(frame),256):
   b=frame.iloc[start:start+256]
   m=torch.tensor(b.Mach.to_numpy(float),device=device,dtype=dtype).reshape(-1,1)
   a=torch.tensor(b.alpha.to_numpy(float),device=device,dtype=dtype).reshape(-1,1)
   cr,ci=model.get_spectrum(a,m)
   vals.append(np.column_stack([cr.detach().cpu().numpy().ravel(),ci.detach().cpu().numpy().ravel()]))
 return np.concatenate(vals)

def main():
 parser=argparse.ArgumentParser()
 parser.add_argument('--payload',required=True,type=Path)
 parser.add_argument('--frozen3',required=True,type=Path)
 parser.add_argument('--out',required=True,type=Path)
 a=parser.parse_args();p=a.payload.resolve();f=a.frozen3.resolve();out=a.out.resolve()
 require(not out.exists(),'Audit already exists')
 require(out.parent.is_dir(),'Create output parent first')
 require(f.name=='new_baseline_complete_frozen' and json.loads((f/'FROZEN_OK.json').read_text())['manifest_sha256']==MANIFEST,'Frozen Stage3 identity changed')
 manifest=json.loads((p/'STAGE4_INPUT_MANIFEST.json').read_text())
 require(manifest['frozen_stage3_manifest_sha256']==MANIFEST and manifest['n_anchors']==99,'Unexpected stage4 payload')
 ref=pd.read_csv(f/'upstream_frozen_B/reference/01_ALL_2000_NUMERIC_CANDIDATES.csv')
 original_file=f/'experiment/audits/ref2000_coverage14_v1/01_ALL_14_CHART_PREDICTIONS.csv'
 original=pd.read_csv(original_file)
 require(len(ref)==2000 and len(original)==3369 and original.target_id.nunique()==1989,'Fixed REF2000 input counts changed')
 require(set(original.chart.unique())==set(manifest['original_checkpoint_sha256']),'Chart identities changed')
 ranges={c:float(ref[c].max()-ref[c].min()) for c in ('cr','ci')}
 require(all(0<r<2 for r in ranges.values()),'Invalid component ranges')
 code=(p/'code').resolve();os.chdir(code);sys.path.insert(0,str(code))
 from scripts.pinn_supersonic import train_global_supersonic_kappa_q_logamp_continuousM as trainer
 require(Path(trainer.__file__).resolve()==(code/'scripts/pinn_supersonic/train_global_supersonic_kappa_q_logamp_continuousM.py'),'Wrong imported trainer')
 newpred={}
 for chart in CHARTS:
  stem=STEMS[chart]
  cp=p/'runs'/stem/'final_checkpoint.pt'
  require(cp.is_file(),'No checkpoint: '+stem)
  baseline_cp=p/'reference_runs'/chart/'final_checkpoint.pt'
  require(sha(baseline_cp)==manifest['original_checkpoint_sha256'][chart],'Old checkpoint modified '+chart)
  ck=torch.load(cp,map_location='cpu',weights_only=False)
  config=ck.get('config');require(isinstance(config,dict),'Invalid trained checkpoint config '+stem)
  target=json.loads((p/'configs'/f'{stem}.json').read_text())
  require(config['model']==target['model'] and config['loss_weights']==target['loss_weights'] and config['seed']==target['seed'],'Protocol drift in checkpoint '+stem)
  model=trainer.build_model(config).to('cpu');model.load_state_dict(ck['model_state_dict'],strict=True)
  subset=original[original.chart==chart].copy();require(len(subset)>0,'Missing chart baseline predictions')
  vals=spectrum(model,subset)
  require(len(vals)==len(subset) and np.isfinite(vals).all(),'Nonfinite prediction '+stem)
  newpred[chart]=(subset.index.to_numpy(),vals)
  print('[PREDICTED]',stem,len(subset),'REF2000 nonanchor coords',flush=True)
 variants={'stage3_baseline':set(), 'S4_A1':{'C00','C01'},'S4_B1':{'C40','C41'},'S4_AB_combined':set(CHARTS)}
 summary={'version':'KH_SUP_STAGE4_AB_ANCHOR_DENSITY_AUDIT_V1',
          'reference':'REF2000 fixed diagnostic grid, not untouched independent test',
          'normalization_ranges':ranges,'stage3_frozen_manifest_sha256':MANIFEST,
          'stage3_prediction_csv_sha256':sha(original_file),
          'all_original_14_model_weights_untouched':True,
          'all_new4_checkpoints_exist':True,'variants':{}}
 temp=Path(tempfile.mkdtemp(prefix='.'+out.name+'_',dir=out.parent))
 try:
  for variant,replace in variants.items():
   frame=original.copy(deep=True)
   for chart in replace:
    ix,pred=newpred[chart]
    frame.loc[ix,'cr_pred']=pred[:,0]
    frame.loc[ix,'ci_pred']=pred[:,1]
   stats,group=report_frame(frame,ranges)
   require(stats['n_unique_coordinates']==1989 and stats['n_chart_predictions']==3369,'Coverage affected')
   summary['variants'][variant]=stats
   frame.to_csv(temp/f'{variant}_ALL_CHART_PREDICTIONS.csv',index=False)
   flags=group.reset_index();flags[~flags.any_pass].to_csv(temp/f'{variant}_NO_EXPERT_PASSES.csv',index=False)
   print('[AUDIT]',variant,'hard',stats['hard_no_chart_passes'],
     'CR max',stats['cr']['max_norm_pct'],'CI max',stats['ci']['max_norm_pct'],flush=True)
  (temp/'00_SUMMARY.json').write_text(json.dumps(summary,indent=2,sort_keys=True,allow_nan=False)+'\n')
  os.rename(temp,out)
 except Exception:
  print('[PARTIAL AUDIT]',temp,flush=True);raise
 print('[AUDIT DONE]',out,flush=True)
if __name__=='__main__':main()

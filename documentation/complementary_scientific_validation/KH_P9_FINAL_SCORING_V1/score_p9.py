#!/usr/bin/env python3
import argparse, csv, hashlib, io, json, posixpath, tarfile
from pathlib import Path
import numpy as np
import pandas as pd
ap=argparse.ArgumentParser()
for k in ['evaluation','plan','reference','direct-scoring','runtime','out']: ap.add_argument('--'+k,type=Path,required=True)
a=ap.parse_args()
H={'evaluation':'708f86825913b8d9a2d79f7076771a493fe2455adfba5077c894312a5cf4c3b6','plan':'68646ef69734b0054b75a1e25963a8b201733812f02f0ea1e71774625df7f553','reference':'c10377ad449b23306bbba902ab0291850d2b371068a274b2433c80c388357d27','direct_scoring':'ce671389ed5479fe20bbb4831d8c70b14182bd6812b8ea574d3bcc7aed717621','runtime':'c7973fad79a65ff3ca613dbe0c4291c3b589ac46cc8eddca2e3b6228780eebed'}
def sha(b):return hashlib.sha256(b).hexdigest()
def read(p,h):
 assert sha(p.read_bytes())==h,p
 with tarfile.open(p) as t:
  d={}
  for m in t:
   if m.isfile():
    assert m.name not in d,m.name
    d[m.name]=t.extractfile(m).read()
 return d
def verify(d,k):
 seen=set()
 for line in d[k].decode().splitlines():
  h,n=line.split(maxsplit=1);p=posixpath.normpath(posixpath.join(posixpath.dirname(k),n.lstrip('*')))
  assert p not in seen and sha(d[p])==h,p;seen.add(p)
 return seen
def rows(b):return list(csv.DictReader(io.StringIO(b.decode())))
def df(b):return pd.read_csv(io.BytesIO(b),float_precision='round_trip')
def npz(b):return np.load(io.BytesIO(b),allow_pickle=False)
def close(x,y):return np.allclose(x,y,rtol=0,atol=5e-15,equal_nan=True)
D={k:read(getattr(a,k),h) for k,h in H.items()};e,p,r,d,rt=[D[k] for k in H];rp='KH_P2_REFERENCE_RELEASE_V1/';pp='KH_P9_EVALUATION_V1_1/';dp='KH_P2_DIRECT_SCORING_V1/'
outer=verify(e,'results/SHA256SUMS');assert outer==set(e)-{'results/SHA256SUMS'}
for src,prefix in [(p,pp),(r,rp),(d,dp),(rt,'KH_P2_DIRECT_RUNTIME_V1/')]: assert verify(src,prefix+'SHA256SUMS')==set(src)-{prefix+'SHA256SUMS'}
plan=json.loads(p[pp+'PLAN.json']);jobs=plan['jobs'];assert len(jobs)==35
pairs=rows(p[pp+'PAIR_QUERIES.csv']);assert len(pairs)==1195
rf=df(r[rp+'REFERENCE_POINTWISE.csv']).set_index('target_id');reg=df(r[rp+'PROVENANCE/FROZEN_MODEL_REGISTRY.csv']).set_index(['regime','configuration','chart']);direct=df(d[dp+'P2_DIRECT_POINTWISE_12000.csv']).set_index(['regime','configuration','target_id']);assert direct.index.is_unique
runtime=df(rt["KH_P2_DIRECT_RUNTIME_V1/MODEL_HASHES.csv"]).set_index(["regime","configuration","chart"])
allrows=[];results=[];nested=0;hashes=set()
for j in jobs:
 k=j['index'];prefix=f'results/MODEL_{k:02d}/';nested+=len(verify(e,prefix+'SHA256SUMS'));c=json.loads(e[prefix+'COMPLETE.json']);assert c['job']==j and c['n']==j['n'] and c['reference_access'] is False and c['training_calls']==0
 ck=c['dataonly_checkpoint_sha256'];assert len(ck)==64 and ck!=j['original_checkpoint_sha256'];hashes.add(ck)
 original=reg.loc[j['regime'],j['configuration'],j['chart']];assert original.checkpoint_sha256==j['original_checkpoint_sha256'] ; assert runtime.loc[j['regime'],j['configuration'],j['chart']].config_sha256==j['original_config_sha256']
 rr=rows(e[prefix+'POINTWISE.csv']);expected=[x for x in pairs if int(x['index'])==k];assert len(rr)==len(expected)==j['n']
 for x,y in zip(rr,expected):assert all(x[key]==v for key,v in y.items()) and x['dataonly_checkpoint_sha256']==ck
 allrows+=rr
 f=df(e[prefix+'POINTWISE.csv']);b=direct.loc[list(zip(f.regime,f.configuration,f.target_id))].reset_index();assert (b.chart==f.chart).all() and (b.checkpoint_sha256==f.checkpoint_sha256).all()
 for col in ['Mach','alpha','eta','cr_pred','ci_pred']:assert close(f[col],b[col]),col
 ref=rf.loc[f.target_id].reset_index();assert all(close(f[col],ref[col]) for col in ['Mach','alpha','eta'])
 for col in ['scoring_primary','scoring_conservative','reference_status']:f[col]=ref[col];assert (b[col]==ref[col]).all()
 for col in ['cr','ci']:f[col+'_ref']=ref[col];assert close(b[col+'_ref'],ref[col])
 z=npz(e[prefix+'MODES.npz']);short='SUB' if j['regime']=='subsonic' else 'SUP';rz=npz(r[rp+short+'_REFERENCE_COMMON241.npz']);assert np.array_equal(z['target_id'],f.target_id.to_numpy()) and np.array_equal(z['y'],rz['y']) and z['p'].shape==z['q'].shape==(len(f),241) and np.isfinite(z['p']).all() and np.isfinite(z['q']).all()
 ii=np.flatnonzero(f.scoring_primary==1);ri=pd.Index(rz['target_id']).get_indexer(f.target_id.iloc[ii]);assert (ri>=0).all()
 assert close(ref.ci.iloc[ii],rz['ci'][ri]) and close(ref.cr.iloc[ii],rz['cr'][ri]);mask=rz['mask'][ri];assert np.array_equal(mask,abs(rz['p'][ri])>=.02*rz['native_p_max'][ri,None]);assert (mask.sum(1)>=32).all()
 x=z['p'][ii]*mask;y=rz['p'][ri]*mask;qx=z['q'][ii]*mask;qy=rz['q'][ri]*mask
 norm=lambda x:np.linalg.norm(x,axis=1);prod=(x.conj()*y).sum(1);assert (norm(x)>0).all() and (norm(qx)>0).all();factor=prod/norm(x)**2
 for col,v in {'p_rel':norm(factor[:,None]*x-y)/norm(y),'q_rel':norm(factor[:,None]*qx-qy)/norm(qy),'p_overlap':abs(prod)/norm(x)/norm(y),'q_overlap':abs((qx.conj()*qy).sum(1))/norm(qx)/norm(qy)}.items(): f.loc[ii,'dataonly_'+col]=v
 for col in ['ci_abs','ci_reg','omega_abs','cr_abs','cr_reg','p_rel','q_rel','p_overlap','q_overlap']:
  f['pinn_'+col]=b[col+'_native' if col in ['p_rel','q_rel','p_overlap','q_overlap'] else col]
 for label,cc in [('ci','ci'),('cr','cr')]:
  f['dataonly_'+label+'_abs']=abs(f['dataonly_'+cc]-f[cc+'_ref']);f['dataonly_'+label+'_reg']=f['dataonly_'+label+'_abs']/np.maximum(abs(f[cc+'_ref']),.05)
 f['dataonly_omega_abs']=f.alpha*f.dataonly_ci_abs
 for model in ['pinn','dataonly']:
  for th,ab,rel,om,pr,qo in [('strict',.005,.05,.001,.1,.95),('canonical',.01,.1,.002,.35,.8),('permissive',.02,.2,.004,.5,.7)]:
   g=lambda name:f[model+'_'+name];sp=(g('ci_abs')<=ab)&(g('ci_reg')<=rel)&(g('omega_abs')<=om)
   if short=='SUP':sp&=(g('cr_abs')<=ab)&(g('cr_reg')<=rel)
   md=(g('p_rel')<=pr)&(g('p_overlap')>=.9)&(g('q_overlap')>=qo)
   for name,v in [('spectral',sp),('modal',md),('joint',sp&md)]:f[model+'_'+th+'_'+name]=v.astype('boolean').mask(f.scoring_primary==0)
 assert f.loc[ii,'pinn_canonical_joint'].tolist()==b.loc[ii,'joint_pass_native'].tolist()
 results.append(f)
assert len(hashes)==35 and allrows==rows(e['results/PAIRED_PREDICTIONS.csv'])
S=pd.concat(results,ignore_index=True);assert len(S)==1195 and not S.duplicated(['regime','configuration','target_id']).any();assert S.groupby('regime').size().to_dict()=={'subsonic':468,'supersonic':727}
R=json.loads(e['results/REPORT.json']);assert R['models']==35 and R['n_pairs']==1195 and not R['reference_access'] and R['training_calls']==R['solver_calls']==0
summary=[];errs=[]
for pop in ['scoring_primary','scoring_conservative']:
 for regime,g in S[S[pop]==1].groupby('regime'):
  groups=[('ALL','ALL',g)]+[('ALL',ch,x) for ch,x in g.groupby('chart')]+[(co,'ALL',x) for co,x in g.groupby('configuration')]+[(co,ch,x) for (co,ch),x in g.groupby(['configuration','chart'])]
  for co,ch,x in groups:
   base=dict(population=pop,regime=regime,configuration=co,chart=ch,n=len(x),distinct_coordinates=x.target_id.nunique())
   for th in ['strict','canonical','permissive']:
    u=x['pinn_'+th+'_joint'];v=x['dataonly_'+th+'_joint'];summary.append(dict(**base,threshold=th,pinn_joint=int(u.sum()),dataonly_joint=int(v.sum()),pinn_spectral=int(x['pinn_'+th+'_spectral'].sum()),dataonly_spectral=int(x['dataonly_'+th+'_spectral'].sum()),pinn_modal=int(x['pinn_'+th+'_modal'].sum()),dataonly_modal=int(x['dataonly_'+th+'_modal'].sum()),both=int((u&v).sum()),pinn_only=int((u&~v).sum()),dataonly_only=int((~u&v).sum()),neither=int((~u&~v).sum()),delta_pp=100*(u.mean()-v.mean())))
   for metric in ['ci_abs','ci_reg','omega_abs','cr_abs','cr_reg','p_rel','q_rel','p_overlap','q_overlap']:
    if regime=='subsonic' and metric.startswith('cr_'):continue
    for model in ['pinn','dataonly']:
     v=x[model+'_'+metric];errs.append(dict(**base,metric=metric,model=model,median=v.median(),p95=v.quantile(.95),p05=v.quantile(.05),maximum=v.max()))
a.out.mkdir(exist_ok=False,parents=True);S.to_csv(a.out/'POINTWISE.csv',index=False);sm=pd.DataFrame(summary);sm.to_csv(a.out/'SUMMARY.csv',index=False);pd.DataFrame(errs).to_csv(a.out/'ERROR_STATISTICS.csv',index=False)
S[(S.scoring_primary==1)&(~S.pinn_canonical_joint|~S.dataonly_canonical_joint)].to_csv(a.out/'FAILURES.csv',index=False)
status=dict(status='P9_PAIRED_SCORING_COMPLETE',input_sha256=H,outer_manifest_entries=len(outer),nested_manifest_entries=nested,n_models=len(hashes),n_pairs=len(S),n_primary=int(S.scoring_primary.sum()),n_conservative=int(S.scoring_conservative.sum()),training_calls=0,solver_calls=0,notes=['Identical native reference pressure mask and pressure-derived complex alignment for both models. Original PINN scores read from verified P2 direct scoring. Nominal seed pairing, not bitwise initialization identity. Selected routed experts only; repeated coordinates not independent.'])
(a.out/'STATUS.json').write_text(json.dumps(status,indent=2)+'\n');print(json.dumps(status,indent=2));print(sm.query("population=='scoring_primary' and configuration=='ALL' and threshold=='canonical'").to_string(index=False));print(sm.query("population=='scoring_primary' and configuration=='ALL' and chart=='ALL'").to_string(index=False));print(pd.DataFrame(errs).query("population=='scoring_primary' and configuration=='ALL' and chart=='ALL'").to_string(index=False))

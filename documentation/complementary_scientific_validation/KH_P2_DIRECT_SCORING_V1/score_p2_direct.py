#!/usr/bin/env python3
"""Frozen P2 direct scoring; no neural inference or classical solver calls."""
import argparse, csv, hashlib, io, json, posixpath as pp, tarfile
from pathlib import Path
import numpy as np
import pandas as pd

ap=argparse.ArgumentParser()
ap.add_argument("--direct",type=Path,required=True)
ap.add_argument("--reference",type=Path,required=True)
ap.add_argument("--historical",type=Path,required=True)
ap.add_argument("--out",type=Path,required=True)
a=ap.parse_args()
out=a.out
out.mkdir(exist_ok=True,parents=True)
assert not any(out.glob("*.csv")), "Output already exists"
def sha(p):
    with p.open("rb") as f:
        h=hashlib.sha256()
        for b in iter(lambda:f.read(2**20),b""):h.update(b)
        return h.hexdigest()
def read_tar(p):
    with tarfile.open(p) as t:
        return {m.name:t.extractfile(m).read() for m in t if m.isfile()}
def verify(d,key):
    lines=d[key].decode().splitlines()
    for l in lines:
        h,n=l.split(maxsplit=1)
        path=pp.normpath(pp.join(pp.dirname(key),n.lstrip("*")))
        assert hashlib.sha256(d[path]).hexdigest()==h,path
    return len(lines)

hashes={"direct":"7b161404aefaa5700051f66f42b79e69cd8b747fa68e961b2c6e366b4fcf098f","reference":"c10377ad449b23306bbba902ab0291850d2b371068a274b2433c80c388357d27","historical":"97af18291c93408737d47278815bd81bad9f22e5b746d9919ac5f649d7e2f9f3"}
for k,v in hashes.items():assert sha(getattr(a,k))==v,k
d=read_tar(a.direct)
r=read_tar(a.reference)
h=read_tar(a.historical)
assert verify(d,"results/SHA256SUMS")==63
for k in d:
    if k.endswith("/SHA256SUMS") and k!="results/SHA256SUMS":assert verify(d,k)==4
assert verify(r,"KH_P2_REFERENCE_RELEASE_V1/SHA256SUMS")==18
for k in h:
    if k.endswith("/SHA256SUMS"):verify(h,k)
rf=pd.read_csv(io.BytesIO(r["KH_P2_REFERENCE_RELEASE_V1/REFERENCE_POINTWISE.csv"]))
reg=pd.read_csv(io.BytesIO(r["KH_P2_REFERENCE_RELEASE_V1/PROVENANCE/FROZEN_MODEL_REGISTRY.csv"]))
# score all and verify metadata
from pathlib import Path
assert len(reg)==501 and not reg.duplicated(['regime','configuration','chart']).any()
regmap=reg.set_index(['regime','configuration','chart']).checkpoint_sha256.to_dict()
full=pd.read_csv(io.BytesIO(d['results/DIRECT_PREDICTIONS_12000.csv']),float_precision='round_trip')
scored=[]; can=[]; pieces=[]
for conf in sorted(reg.configuration.unique()):
    pref='results/'+conf+'/'
    f=pd.read_csv(io.BytesIO(d[pref+'POINTWISE.csv']),float_precision='round_trip')
    c=pd.read_csv(io.BytesIO(d[pref+'CANARIES.csv']))
    meta=json.loads(d[pref+'COMPLETE.json'])
    regime=f.regime.iloc[0]; short='SUB' if regime=='subsonic' else 'SUP'
    assert len(f)==1000 and f.target_id.is_unique and f.configuration.eq(conf).all()
    assert meta['reference_access']==False and meta['no_training']==True
    assert len(c)==(50 if short=='SUB' else 17)
    assert c.chart.is_unique
    for x in c.itertuples():
        assert x.checkpoint_sha256==regmap[regime,conf,x.chart]
        assert max(abs(x.ci_difference),abs(x.cr_difference))<=x.tolerance
    c['configuration']=conf;c['regime']=regime;can.append(c)
    assert all(x.checkpoint_sha256==regmap[regime,conf,x.chart] for x in f.itertuples())
    pieces.append(f)
    rr=rf[rf.regime==short].set_index('target_id').loc[f.target_id].reset_index()
    for col in ['Mach','alpha','eta']:
        assert np.allclose(f[col],rr[col],rtol=0,atol=5e-15,equal_nan=True)
    z=np.load(io.BytesIO(d[pref+'MODES.npz']))
    rz=np.load(io.BytesIO(r[f'KH_P2_REFERENCE_RELEASE_V1/{short}_REFERENCE_COMMON241.npz']))
    assert np.array_equal(z['target_id'],f.target_id.to_numpy()) and np.array_equal(z['y'],rz['y'])
    assert np.isfinite(z['p']).all() and np.isfinite(z['q']).all()
    ii=np.flatnonzero(rr.scoring_primary.to_numpy()==1)
    ri=pd.Index(rz['target_id']).get_indexer(f.target_id.iloc[ii])
    assert (ri>=0).all() and len(set(ri))==len(ri)
    assert np.allclose(rr.ci.iloc[ii],rz['ci'][ri],atol=1e-15,rtol=0)
    assert np.allclose(rr.cr.iloc[ii],rz['cr'][ri],atol=1e-15,rtol=0)
    assert np.array_equal(rz['mask'][ri],np.abs(rz['p'][ri])>=.02*rz['native_p_max'][ri,None])
    a,b=z['p'][ii],rz['p'][ri]; qa,qb=z['q'][ii],rz['q'][ri]
    def metrics(mask):
        x=a*mask;y=b*mask;qx=qa*mask;qy=qb*mask
        prod=(x.conj()*y).sum(1); norm=lambda x:np.linalg.norm(x,axis=1)
        assert np.min(mask.sum(1))>=32
        factor=prod/(norm(x)**2)
        return {'mask_n':mask.sum(1),'p_rel':norm(factor[:,None]*x-y)/norm(y),'q_rel':norm(factor[:,None]*qx-qy)/norm(qy),'p_overlap':np.abs(prod)/norm(x)/norm(y),'q_overlap':np.abs((qx.conj()*qy).sum(1))/norm(qx)/norm(qy)}
    mm=metrics(np.abs(b)>=.02*np.abs(b).max(1)[:,None] if short=='SUB' else rz['mask'][ri])
    nn=metrics(rz['mask'][ri])
    for col in ['reference_status','scoring_primary','scoring_conservative','historical_R2_ci','cr','ci']:
        f[col if col not in ['cr','ci'] else col+'_ref']=rr[col]
    f['ci_abs']=abs(f.ci_pred-f.ci_ref);f['ci_reg']=f.ci_abs/np.maximum(abs(f.ci_ref),.05);f['omega_abs']=f.alpha*f.ci_abs
    f['cr_abs']=abs(f.cr_pred-f.cr_ref);f['cr_reg']=f.cr_abs/np.maximum(abs(f.cr_ref),.05)
    for k,v in mm.items(): f.loc[ii,k]=v
    for k,v in nn.items(): f.loc[ii,k+'_native']=v
    spec=(f.ci_abs<=.01)&(f.ci_reg<=.1)&(f.omega_abs<=.002)
    if short=='SUP': spec&=(f.cr_abs<=.01)&(f.cr_reg<=.1)
    modal=(f.p_rel<=.35)&(f.p_overlap>=.9)&(f.q_overlap>=.8)&(f.mask_n>=32)
    modal_native=(f.p_rel_native<=.35)&(f.p_overlap_native>=.9)&(f.q_overlap_native>=.8)&(f.mask_n_native>=32)
    f['spectral_pass']=spec.astype('boolean').mask(f.scoring_primary==0)
    f['modal_pass']=modal.astype('boolean').mask(f.scoring_primary==0)
    f['joint_pass']=(spec&modal).astype('boolean').mask(f.scoring_primary==0)
    f['joint_pass_native']=(spec&modal_native).astype('boolean').mask(f.scoring_primary==0)
    scored.append(f)
s=pd.concat(scored,ignore_index=True); cc=pd.concat(can,ignore_index=True)

pd.testing.assert_frame_equal(s[full.columns].sort_values(['configuration','target_id']).reset_index(drop=True),full.sort_values(['configuration','target_id']).reset_index(drop=True))
assert len(s)==12000 and len(cc)==501
assert len(s[s.scoring_primary==1])==11997
assert len(s[s.scoring_conservative==1])==11964
assert not s[s.scoring_primary==1][['ci_abs','p_rel','q_rel','p_overlap','q_overlap']].isna().any().any()
assert np.max(np.abs(s.loc[s.scoring_primary==1,'p_rel']**2+s.loc[s.scoring_primary==1,'p_overlap']**2-1))<1e-12
s.to_csv(out/"P2_DIRECT_POINTWISE_12000.csv",index=False)
cc.to_csv(out/"CANARY_AUDIT_501.csv",index=False)
s[s.scoring_primary==0].to_csv(out/"AMBIGUOUS_UNSCORED.csv",index=False)
s[(s.scoring_primary==1)&(~s.joint_pass)].to_csv(out/"P2_DIRECT_FAILURES.csv",index=False)
hist=[]
for regime in ['subsonic','supersonic']:
    hf=pd.read_csv(io.BytesIO(next(v for k,v in h.items() if k.endswith('/'+regime+'_normalized_metrics.csv'))))
    hist.append(hf[hf.method=='direct'])
hist=pd.concat(hist)
rows=[];sens=[];errors=[];fails=[]
for pop in ['scoring_primary','scoring_conservative']:
    z=s[s[pop]==1]
    for regime,gg in z.groupby('regime'):
        for config,g in [('ALL',gg),*gg.groupby('configuration')]:
            hh=hist[hist.regime==regime]
            if config!='ALL':hh=hh[hh.configuration==config]
            n=len(g);j=int(g.joint_pass.sum())
            rows.append(dict(population=pop,regime=regime,configuration=config,n=n,spectral=int(g.spectral_pass.sum()),modal=int(g.modal_pass.sum()),joint=j,joint_rate=j/n,historical_n=len(hh),historical_joint=int(hh.archived_joint.sum()),historical_rate=hh.archived_joint.mean(),delta_percentage_points=100*(j/n-hh.archived_joint.mean()),n_distinct_coordinates=g.target_id.nunique()))
            for metric in ['ci_abs','ci_reg','omega_abs','cr_abs','cr_reg','p_rel','q_rel','p_overlap','q_overlap']:
                if regime=='subsonic' and metric.startswith('cr_'):continue
                errors.append(dict(population=pop,regime=regime,configuration=config,metric=metric,n=n,median=g[metric].median(),p95=g[metric].quantile(.95),minimum=g[metric].min(),maximum=g[metric].max()))
            for label,x,pr,omega,p0,q0 in [('strict',.005,.05,.001,.1,.95),('canonical',.01,.1,.002,.35,.8),('permissive',.02,.2,.004,.5,.7)]:
                sp=(g.ci_abs<=x)&(g.ci_reg<=pr)&(g.omega_abs<=omega)&((g.regime=='subsonic')|((g.cr_abs<=x)&(g.cr_reg<=pr)))
                md=(g.p_rel<=p0)&(g.p_overlap>=.9)&(g.q_overlap>=q0)
                sens.append(dict(population=pop,regime=regime,configuration=config,threshold=label,n=n,spectral=int(sp.sum()),modal=int(md.sum()),joint=int((sp&md).sum()),joint_rate=(sp&md).mean()))
            fail=g[~g.joint_pass]
            fails.append(dict(population=pop,regime=regime,configuration=config,n_fail=len(fail),n_distinct_failed_coordinates=fail.target_id.nunique(),ci_abs_fail=int((g.ci_abs>.01).sum()),ci_reg_fail=int((g.ci_reg>.1).sum()),omega_abs_fail=int((g.omega_abs>.002).sum()),cr_abs_fail=int((g.cr_abs>.01).sum()),cr_reg_fail=int((g.cr_reg>.1).sum()),p_rel_fail=int((g.p_rel>.35).sum()),p_overlap_fail=int((g.p_overlap<.9).sum()),q_overlap_fail=int((g.q_overlap<.8).sum())))
for name,table in [('SUMMARY',rows),('THRESHOLD_SENSITIVITY',sens),('ERROR_STATISTICS',errors),('FAILURE_COUNTS',fails)]:
    pd.DataFrame(table).to_csv(out/(name+'.csv'),index=False)
ext=s[s.reference_status=='EXTENDED_CONTINUATION']
ext.to_csv(out/"EXTENDED_CONTINUATION_DIAGNOSTICS.csv",index=False)
status=dict(status="DIRECT_SCORING_COMPLETE",input_archive_sha256=hashes,n_predictions=len(s),n_primary=int(s.scoring_primary.sum()),n_conservative=int(s.scoring_conservative.sum()),n_canaries=len(cc),max_canary_ci_difference=float(cc.ci_difference.abs().max()),max_canary_cr_difference=float(cc.cr_difference.abs().max()),n_native_mask_joint_changes=int((s.joint_pass!=s.joint_pass_native).fillna(False).sum()),n_training_calls=0,n_solver_calls=0,thresholds={"ci_abs_max":.01,"ci_reg_max":.1,"omega_abs_max":.002,"cr_abs_max_sup":.01,"cr_reg_max_sup":.1,"p_rel_max":.35,"p_overlap_min":.9,"q_overlap_min":.8},notes=["Sub direct mask uses common-grid reference maximum; SUP uses native reference maximum.","Use pressure-derived complex alignment for both p and q.","Ambiguous point remains unscored.","Comparison to historical test is descriptive; distributions and SUB reference generation differ."])
(out/"STATUS.json").write_text(json.dumps(status,indent=2)+"\n")
print(json.dumps(status,indent=2))

#!/usr/bin/env python3
import argparse, csv, hashlib, io, json, posixpath, tarfile
from pathlib import Path
import numpy as np
import pandas as pd

def sha(x): return hashlib.sha256(x).hexdigest()
def readtar(x):
    with tarfile.open(fileobj=io.BytesIO(x)) as t:
        d={}
        for m in t:
            if m.isfile():
                assert m.name not in d
                d[m.name]=t.extractfile(m).read()
        return d
def manifest(d,k):
    ls=d[k].decode().splitlines()
    for l in ls:
        h,n=l.split(maxsplit=1); p=posixpath.normpath(posixpath.join(posixpath.dirname(k),n.lstrip('*'))); assert sha(d[p])==h,p
    return len(ls)
def df(d,k):return pd.read_csv(io.BytesIO(d[k]),float_precision='round_trip')
def same(a,b):return np.allclose(a,b,rtol=0,atol=5e-15,equal_nan=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--shooting',type=Path,required=True);p.add_argument('--reference',type=Path,required=True);p.add_argument('--direct-scoring',type=Path,required=True);p.add_argument('--plan',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    raw={k:getattr(a,k).read_bytes() for k in ('shooting','reference','direct_scoring')}; hashes={k:sha(v) for k,v in raw.items()}
    assert hashes['reference']=='c10377ad449b23306bbba902ab0291850d2b371068a274b2433c80c388357d27';assert hashes['direct_scoring']=='ce671389ed5479fe20bbb4831d8c70b14182bd6812b8ea574d3bcc7aed717621'
    s,r,d=[readtar(raw[k]) for k in raw]; base='KH_P2_REFERENCE_RELEASE_V1/'; ds='KH_P2_DIRECT_SCORING_V1/';assert manifest(r,base+'SHA256SUMS')==18;manifest(d,ds+'SHA256SUMS');ref=df(r,base+'REFERENCE_POINTWISE.csv'); direct=df(d,ds+'P2_DIRECT_POINTWISE_12000.csv');rows=[]; mode_count=0; receipt_count=0
    pref='results/';assert manifest(s,pref+'SHA256SUMS')==317;assert len(s)==318
    assert hashes['shooting']=='1259fd25ee6daf6311daeda88db2a3a67b16a8df0b35ffc9da719c390fbd2cdf'
    pl=readtar(a.plan.read_bytes());pp='KH_P2_CLASSIC_SHOOTING_V1/';manifest(pl,pp+'SHA256SUMS');hashes['plan']=sha(a.plan.read_bytes())
    rep=json.loads(s[pref+'REPORT.json']);assert rep['n']==10000 and rep['n_batches']==313 and not rep['reference_access'];assert sha(pl[pp+'SHA256SUMS'])==rep['preflight']['plan_manifest_sha256'];assert sha(s[pref+'TODO.csv'])==rep['preflight']['todo_sha256']
    f=df(s,pref+'POINTWISE_NUMERICAL.csv');todo=df(s,pref+'TODO.csv');assert len(f)==len(todo)==10000 and f.attempt_id.is_unique;pd.testing.assert_frame_equal(f[todo.columns],todo);pd.testing.assert_frame_equal(todo.sort_values('attempt_id').reset_index(drop=True),df(pl,pp+'ATTEMPTS.csv').sort_values('attempt_id').reset_index(drop=True),check_exact=True);assert todo.n_logical.eq(1).all()
    zs={};ix={}
    for reg in ['SUB','SUP']:
        z=np.load(io.BytesIO(r[base+reg+'_REFERENCE_COMMON241.npz']),allow_pickle=False);z={k:z[k] for k in z.files};zs[reg]=z;ix[reg]={str(t):i for i,t in enumerate(z['target_id'])};assert np.array_equal(z['mask'],abs(z['p'])>=.02*z['native_p_max'][:,None])
    print('MANIFESTS_AND_PLAN_PASS',flush=True)
    refrows=ref.set_index('target_id');f=f.set_index('attempt_id');td=todo.set_index('attempt_id');seen=set()
    for batch in range(313):
        b=readtar(s[pref+f'batches/BATCH_{batch:03}.tar.gz']); ids={k.split('/')[0] for k in b};assert ids==set(todo.iloc[batch*32:(batch+1)*32].attempt_id)
        for aid in sorted(ids):
            assert aid not in seen;seen.add(aid); x=f.loc[aid];c=json.loads(b[aid+'/COMPLETE.json']); assert c['input']['attempt_id']==aid; assert not c['reference_used_for_root_selection'] and not c['reference_used_for_reconstruction'];assert c['modal_status']==x.modal_status and bool(c['root_certified'])==bool(x.root_certified)
            for k,v in c['files'].items(): assert sha(b[aid+'/'+k])==v
            assert set(c['files'])=={k.split('/')[1] for k in b if k.startswith(aid+'/') and not k.endswith('/COMPLETE.json')}
            for k in ['Mach','alpha','seed_cr','seed_ci']:assert same(float(c['input'][k]),td.loc[aid,k]) and same(td.loc[aid,k],x[k])
            for k in ['test_id','regime','method']: assert c['input'][k]==td.loc[aid,k]==x[k]
            for k in ['cr','ci','residual','root_seconds','modal_seconds']:
                assert same(float(c[k]) if c[k] is not None else np.nan,x[k]),(aid,k,c[k],x[k])
            rr=refrows.loc[x.test_id];z=zs[rr.regime];idx=ix[rr.regime];assert same([rr.Mach,rr.alpha],[x.Mach,x.alpha]);row=dict(x,attempt_id=aid,reference_status=rr.reference_status,scoring_primary=rr.scoring_primary,scoring_conservative=rr.scoring_conservative,ci_ref=rr.ci,cr_ref=rr.cr);receipt_count+=1
            good=c['modal_status']=='CERTIFIED';assert good==(aid+'/MODE.npz' in b)
            if good:
                mode_count+=1; q=np.load(io.BytesIO(b[aid+'/MODE.npz']),allow_pickle=False); assert np.array_equal(q['y'],z['y']);p0=q['p_real']+1j*q['p_imag'];q0=q['dp_real']+1j*q['dp_imag'];assert np.isfinite(p0).all() and np.isfinite(q0).all()
            if rr.scoring_primary:
                j=idx[x.test_id];assert same([rr.cr,rr.ci],[z['cr'][j],z['ci'][j]])
                if c['root_certified']:
                    row['ci_abs']=abs(x.ci-rr.ci);row['ci_reg']=row['ci_abs']/max(abs(rr.ci),.05);row['omega_abs']=x.alpha*row['ci_abs'];row['cr_abs']=abs(x.cr-rr.cr);row['cr_reg']=row['cr_abs']/max(abs(rr.cr),.05)
                if good:
                    mask=z['mask'][j];assert mask.sum()>=32; pp=z['p'][j][mask];qq=z['q'][j][mask];u=p0[mask];v=q0[mask];factor=np.vdot(u,pp)/np.vdot(u,u); row.update(mask_n=int(mask.sum()),p_rel=np.linalg.norm(factor*u-pp)/np.linalg.norm(pp),q_rel=np.linalg.norm(factor*v-qq)/np.linalg.norm(qq),p_overlap=abs(np.vdot(u,pp))/np.linalg.norm(u)/np.linalg.norm(pp),q_overlap=abs(np.vdot(v,qq))/np.linalg.norm(v)/np.linalg.norm(qq))
            rows.append(row)
    t=pd.DataFrame(rows); assert receipt_count==10000;assert seen==set(f.index)==set(td.index);print("RECEIPTS_PASS",receipt_count,mode_count,flush=True)
    assert t.scoring_primary.sum()==9995 and t.scoring_conservative.sum()==9940
    t['configuration']=t.method; t['family']=t.method.str.replace(r'^random_.*','random',regex=True); sums=[]; paired=[]; times=[]; errors=[]
    for label,lim,rel,om,pl,qo in [('strict',.005,.05,.001,.1,.95),('canonical',.01,.1,.002,.35,.8),('permissive',.02,.2,.004,.5,.7)]:
        sp=t.root_certified & (t.ci_abs<=lim)&(t.ci_reg<=rel)&(t.omega_abs<=om)&(t.regime.eq('subsonic')|((t.cr_abs<=lim)&(t.cr_reg<=rel)));md=t.modal_status.eq('CERTIFIED')&(t.p_rel<=pl)&(t.p_overlap>=.9)&(t.q_overlap>=qo)&(t.mask_n>=32)
        for k,v in [('spectral',sp),('modal',md),('joint',sp&md)]:t[label+'_'+k]=v.astype('boolean').mask(t.scoring_primary==0)
        for pop in ['scoring_primary','scoring_conservative']:
            for (reg,fam),gg in t[t[pop]==1].groupby(['regime','family']):
                for conf,g in [('ALL',gg),*gg.groupby('configuration')]:
                    n=len(g);j=int(g[label+'_joint'].sum());sums.append(dict(population=pop,regime=reg,method=fam,configuration=conf,threshold=label,n=n,certified=int(g.modal_status.eq('CERTIFIED').sum()),spectral=int(g[label+'_spectral'].sum()),modal=int(g[label+'_modal'].sum()),joint=j,rate=j/n))
                    if label=='canonical':
                        for k in ['ci_abs','cr_abs','omega_abs','p_rel','q_rel','p_overlap','q_overlap']:
                            v=g[k].dropna();errors.append(dict(population=pop,regime=reg,method=fam,configuration=conf,metric=k,n=len(v),median=v.median(),p95=v.quantile(.95),maximum=v.max()))
    for (reg,fam),gg in t.groupby(['regime','family']):
        for conf,g in [('ALL',gg),*gg.groupby('configuration')]:
            for subset,h in [('all_attempts',g),('certified',g[g.modal_status=='CERTIFIED'])]:
                for k,v in [('root',h.root_seconds),('modal',h.modal_seconds),('root_plus_modal',h.root_seconds+h.modal_seconds)]:times.append(dict(regime=reg,method=fam,configuration=conf,subset=subset,metric=k,n=v.count(),median=v.median(),mean=v.mean(),p95=v.quantile(.95)))
    a.out.mkdir(parents=True,exist_ok=False)
    for name,val in [('POINTWISE',t),('SUMMARY',pd.DataFrame(sums)),('TIMINGS',pd.DataFrame(times)),('ERROR_STATISTICS',pd.DataFrame(errors)),('FAILURES',t[(t.scoring_primary==1)&(~t.canonical_joint.fillna(False))])]:val.to_csv(a.out/(name+'.csv'),index=False)
    (a.out/'STATUS.json').write_text(json.dumps(dict(input_sha256=hashes,n_receipts=receipt_count,n_modes=mode_count,n_primary=9995,n_conservative=9940,mask='native reference max, as in historical shooting',reference_access_during_shooting=False,solver_calls_scoring=0),indent=2)+'\n')
    print(pd.DataFrame(sums).query("threshold=='canonical'").to_string(index=False))
if __name__=='__main__':main()

import argparse,hashlib,json
from pathlib import Path
import pandas as pd
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--classic',type=Path,required=True);p.add_argument('--direct',type=Path,required=True);p.add_argument('--hybrid',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
c=pd.read_csv(a.classic/'POINTWISE.csv');d=pd.read_csv(a.direct/'P2_DIRECT_POINTWISE_12000.csv');h=pd.read_csv(a.hybrid/'POINTWISE.csv');assert len(c)==10000 and len(d)==12000 and len(h)==6000
c['family']=c.method.str.replace(r'^random_.*','random',regex=True);d['family']='PINN_direct';h['family']='PINN_seeded';d['test_id']=d.target_id;d['root_certified']=True;d['modal_status']='DIRECT_PREDICTION'
for k in ['p_rel','q_rel','p_overlap','q_overlap','mask_n']:d[k]=d[k+'_native']
for g in [c,d,h]:
 for label,lim,rel,om,pl,qo in [('strict',.005,.05,.001,.1,.95),('canonical',.01,.1,.002,.35,.8),('permissive',.02,.2,.004,.5,.7)]:
  sp=g.root_certified & (g.ci_abs<=lim)&(g.ci_reg<=rel)&(g.omega_abs<=om)&(g.regime.eq('subsonic')|((g.cr_abs<=lim)&(g.cr_reg<=rel)));md=g.modal_status.isin(['CERTIFIED','DIRECT_PREDICTION'])&(g.p_rel<=pl)&(g.p_overlap>=.9)&(g.q_overlap>=qo)&(g.mask_n>=32)
  for k,v in [('spectral',sp),('modal',md),('joint',sp&md)]:g[label+'_'+k]=v.astype('boolean').mask(g.scoring_primary==0)
assert d[d.scoring_primary==1].canonical_joint.astype(bool).eq(d[d.scoring_primary==1].joint_pass.astype(bool)).all()
sums=[];fails=[];paired=[];errors=[]
for pop in ['scoring_primary','scoring_conservative']:
 for tab in [c,d,h]:
  for (reg,fam),gg in tab[tab[pop]==1].groupby(['regime','family']):
   groups=[('ALL',gg),*gg.groupby('configuration')]
   if fam=='PINN_direct' and reg=='subsonic':groups.append(('N720_ONLY',gg[gg.configuration.str.startswith('N720')]))
   for conf,g in groups:
    for label in ['strict','canonical','permissive']:
     n=len(g);j=int(g[label+'_joint'].sum());sums.append(dict(population=pop,regime=reg,method=fam,configuration=conf,threshold=label,n=n,spectral=int(g[label+'_spectral'].sum()),modal=int(g[label+'_modal'].sum()),joint=j,rate=j/n))
    if conf=='ALL':
     fails.append(dict(population=pop,regime=reg,method=fam,n=len(g),no_root=int((~g.root_certified).sum()),modal_not_certified=int((g.root_certified&~g.modal_status.isin(['CERTIFIED','DIRECT_PREDICTION'])).sum()),spectral_mismatch=int((g.root_certified&g.modal_status.isin(['CERTIFIED','DIRECT_PREDICTION'])&~g.canonical_spectral).sum()),modal_mismatch=int((g.root_certified&g.modal_status.isin(['CERTIFIED','DIRECT_PREDICTION'])&g.canonical_spectral&~g.canonical_modal).sum()),joint=int(g.canonical_joint.sum())))
     for k in ['ci_abs','cr_abs','omega_abs','p_rel','q_rel','p_overlap','q_overlap']:
      v=g[k].dropna();errors.append(dict(population=pop,regime=reg,method=fam,metric=k,n=len(v),median=v.median(),p95=v.quantile(.95),maximum=v.max()))
 for reg,hh in h[h[pop]==1].groupby('regime'):
  for meth,gg in c[(c[pop]==1)&(c.regime==reg)].groupby('method'):
   for conf,hi in hh.groupby('configuration'):
    j=gg[['test_id','canonical_joint']].merge(hi[['test_id','canonical_joint']],on='test_id',suffixes=('_classic','_hybrid'),validate='one_to_one');assert len(j)==len(hi)==len(gg);aa=j.canonical_joint_classic;bb=j.canonical_joint_hybrid;paired.append(dict(population=pop,regime=reg,method=meth,hybrid_configuration=conf,n=len(j),both_pass=int((aa&bb).sum()),classic_only=int((aa&~bb).sum()),hybrid_only=int((~aa&bb).sum()),both_fail=int((~aa&~bb).sum())))
S=pd.DataFrame(sums); F=pd.DataFrame(fails);assert (F[['no_root','modal_not_certified','spectral_mismatch','modal_mismatch','joint']].sum(axis=1)==F.n).all()
for name,tab in [('SUMMARY_ALL_METHODS',S),('FAILURE_TAXONOMY',F),('PAIRED_CLASSIC_HYBRID',pd.DataFrame(paired)),('ERROR_STATISTICS_ALL',pd.DataFrame(errors))]:tab.to_csv(a.out/(name+'.csv'),index=False)
status=dict(n_logical=sum(len(x) for x in [c,d,h]),n_primary=int(sum(x.scoring_primary.sum() for x in [c,d,h])),n_conservative=int(sum(x.scoring_conservative.sum() for x in [c,d,h])),mask='native reference max all methods',source_pointwise_sha256={k:hashlib.sha256(f.read_bytes()).hexdigest() for k,f in [('classic',a.classic/'POINTWISE.csv'),('direct',a.direct/'P2_DIRECT_POINTWISE_12000.csv'),('hybrid',a.hybrid/'POINTWISE.csv')]})
(a.out/'CONSOLIDATION_STATUS.json').write_text(json.dumps(status,indent=2)+'\n');print(status);print(S[(S.configuration.isin(['ALL','N720_ONLY']))&(S.population=='scoring_primary')].to_string(index=False));print(F.to_string(index=False))

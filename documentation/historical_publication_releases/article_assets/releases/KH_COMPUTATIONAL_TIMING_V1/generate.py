#!/usr/bin/env python3
"""Read-only postprocessing of sealed timing archives; no model execution."""
from pathlib import Path
import hashlib, tarfile, json, io, math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
I=ROOT/'inputs'; T=ROOT/'tables'; F=ROOT/'figures'
for p in (T,F): p.mkdir(exist_ok=True)
def sha(b): return hashlib.sha256(b).hexdigest()
def check(x,msg):
    if not x: raise RuntimeError(msg)
archive=I/'KH_COMPUTATIONAL_TIMING_RESULTS_20261215_V2.tar.gz'; hist=I/'KH_HISTORICAL_TIMINGS_V1.tar.gz'
expected={archive.name:'f3998707341965e197aeacb407e4957412e6c61d921fb3cb9d96f56c8334a733',hist.name:'108c4b0089dfcfc178d6c7ecb833fb8c73e11bf61552c197d4d1b35b3d12658e','kh_t2_pilot.py':'e0d3fd57e0800ef1aaf266c93a426285e827fab07538451c8b694e59d78ec342'}
for n,h in expected.items(): check(sha((I/n).read_bytes())==h,n)
H={'SUB_PINN_SEEDED.csv':'e7fc9f68dc42b50667dea956c3b2f9679d9a05a9865eb7c8040ce06b325c4e6c','SUB_RANDOM_SEEDED.csv':'555e596e0e9bd8a9b1cd65f48cdd103ee492621a6eafd0e485345713702d460f','SUP_ALL_POINTWISE.csv':'e92b80bc2ff3454d76703426ecbcf14151299fa1829e4416790b0b52b3aea59d'}
with tarfile.open(hist) as t:
    check(set(t.getnames())==set(H),'historical members')
    historical={}
    for n,h in H.items():
        b=t.extractfile(n).read();check(sha(b)==h,n);historical[n]=pd.read_csv(io.BytesIO(b),dtype={'config':str,'test_id':str,'target_id':str})
sub=pd.concat([historical['SUB_PINN_SEEDED.csv'],historical['SUB_RANDOM_SEEDED.csv']],ignore_index=True);sup=historical['SUP_ALL_POINTWISE.csv']
sub['group']=sub.method.map({'PINN_SEEDED_SHOOTING':'PINN-seeded','RANDOM_SEEDED_SHOOTING':'Random-seeded'});sup['group']=sup.method.map({'PINN_SEEDED_SHOOTING':'PINN-seeded','RANDOM_SHOOTING':'Random-seeded'})
check(len(sub)==24000 and not sub.duplicated(['method','config','test_id']).any(),'sub keys');check(len(sup)==12000 and not sup.duplicated(['configuration','target_id']).any(),'sup keys')
check(sub.groupby('group').size().to_dict()=={'PINN-seeded':18000,'Random-seeded':6000},'sub counts');check(sup.groupby('group').size().to_dict()=={'PINN-seeded':6000,'Random-seeded':6000},'sup counts')
check(np.allclose(sup.spectral_pipeline_seconds,sup.initialization_seconds+sup.pinn_inference_seconds+sup.solve_seconds,rtol=0,atol=1e-10),'sup spectral sum');check(np.allclose(sup.total_pipeline_seconds,sup.spectral_pipeline_seconds+sup.modal_seconds,rtol=0,atol=1e-10),'sup total sum')
check(sup.cpu_model.nunique()==sup.modal_cpu_model.nunique()==1 and 'Gold 6248' in sup.cpu_model.iloc[0] and sup.cpu_model.iloc[0]==sup.modal_cpu_model.iloc[0],'sup historical cpu')
check(sup.modal_status.value_counts().to_dict()=={'EVALUATED':8928,'NO_CONVERGED_ROOT':3034,'RECONSTRUCTION_NOT_CERTIFIED':38},'sup status');check((sup.loc[sup.modal_status=='NO_CONVERGED_ROOT','modal_seconds']==0).all(),'no-root modal zeros')
a=tarfile.open(archive);names=a.getnames();b1='KH_T1_PILOT_V1_20261215_094620';b2='KH_T2_FIXED_ROOT_TIMING_PILOT_V1_20261214_173912'
def get(p): return a.extractfile(p).read()
def js(p): return json.loads(get(p))
def jl(p): return [json.loads(x) for x in get(p).splitlines() if x.strip()]
mb=get(b2+'/PILOT_MANIFEST.json');md=sha(mb);m=json.loads(mb);check(md=='eb8c219bd09077458a82c611e34fbf6f0d5b6a028815bc47904eb3e5c9fe8373','T2 manifest');check(m['script_sha256']==expected['kh_t2_pilot.py'],'T2 script')
r1=[];r2=[];receipts=[]
for i in range(12):
    for kind,base in [('T1',b1),('T2',b2)]:
        p=f'{base}/PILOT/task_{i}'; c=js(p+'/COMPLETE.json'); rt=js(p+'/RUNTIME.json'); raw=get(p+'/TIMINGS.jsonl');rr=jl(p+'/TIMINGS.jsonl')
        check(c['status']=='PASS' and c['n_points']==64 and sha(raw)==c['timings_sha256'],p)
        check('Gold 6248' in rt['cpu'] and len(rt['affinity'])==1 and all(v=='1' for v in rt['threads'].values()),p+' runtime')
        check(c['new_spectral_searches']==0,p+' new searches')
        if kind=='T1':
            sel=js(p+'/SELECTION.json');check(sha(get(p+'/SELECTION.json'))==c['selection_sha256'],p+' selection sha');ids={str(x['id']) for x in sel['selection']};check(len(ids)==64 and {(str(x['id']),x['rep']) for x in rr}=={(k,j) for k in ids for j in range(7)},p+' keys');check(len(rr)==448 and len({x['expert'] for x in rr})==c['active_experts'] and c['active_experts']==(50 if i<9 else 17),p+' coverage');check(all(x['config']==c['configuration'] for x in rr),p+' cfg');r1.extend({**x,'regime':'Subsonic' if i<9 else 'Supersonic','id':str(x['id'])} for x in rr)
        else:
            check(c['manifest_sha256']==rt['manifest_sha256']==md,p+' manifest');rr=[x for x in rr if x['kind']=='primary'];check(len(rr)==448 and c['n_primary_repeats']==448,p+' repeats');check(all(x['p_relative_l2']==x['dp_relative_l2']==0 for x in rr),p+' fields');r2.extend(rr)
        receipts.append({'campaign':kind,'task':i,'status':'PASS','n_points':64,'n_rows':len(rr),'cpu':rt['cpu'],'affinity':str(rt['affinity']),'threads':str(rt['threads']),'timings_sha256':c['timings_sha256'],'max_modal_metric_difference':c.get('max_modal_metric_difference',None),'active_experts':c.get('active_experts',None),'preparation_s':c.get('preparation_s',None),'model_loading_s':c.get('model_loading_s',None),'warmup_s':c.get('warmup_s',None)})
a.close()
d1=pd.DataFrame(r1);d2=pd.DataFrame(r2);check(len(d1)==len(d2)==5376,'counts');keys=['method','config','point_id'];check(not d2.duplicated(keys+['rep']).any(),'T2 duplicate');check(set(map(tuple,d2[keys+['rep']].values))=={(x['method'],x['config'],x['point_id'],j) for x in m['selected'] for j in range(7)},'T2 manifest keys')
f1=['total_s','routing_s','spectral_s','modal_s','seed_total_s'];f2=['total_s','nominal_s','strict_s','fields_s','remaining_s'];check(np.isfinite(d1[f1]).all().all() and (d1[f1]>0).all().all(),'T1 finite');check(np.isfinite(d2[f2]).all().all() and (d2[f2]>=0).all().all(),'T2 finite')
p1=d1.groupby(['regime','config','id','expert'],as_index=False)[f1].median();p2=d2.groupby(keys,as_index=False)[f2].median();check(len(p1)==len(p2)==768,'point count')
p2['group']=p2.method.map({'PINN_SEEDED':'PINN-seeded','RANDOM':'Random-seeded'});sjoin=sub.rename(columns={'test_id':'point_id'})[['group','config','point_id','solve_total_s','root_certified','joint_success','ci_pred']];matched=p2.merge(sjoin,on=['group','config','point_id'],validate='one_to_one');check(len(matched)==768 and matched.root_certified.all(),'matched roots');man=pd.DataFrame([{'method':x['method'],'config':x['config'],'point_id':x['point_id'],'historical_solve_s':x['historical_solve_s'],'ci_manifest':x['root']['ci']} for x in m['selected']]);matched=matched.merge(man,on=keys,validate='one_to_one');check(np.allclose(matched.solve_total_s,matched.historical_solve_s,rtol=1e-12,atol=1e-12) and np.allclose(matched.ci_pred,matched.ci_manifest,rtol=1e-12,atol=1e-14),'matched source values');matched['recomposed_s']=matched.solve_total_s+matched.total_s
p1.to_csv(T/'T1_POINT_MEDIANS_SECONDS.csv',index=False);p2.to_csv(T/'T2_SUB_POINT_MEDIANS_SECONDS.csv',index=False);matched.to_csv(T/'SUB_MATCHED_RECOMPOSITION_SECONDS.csv',index=False);pd.DataFrame(receipts).to_csv(T/'PILOT_RECEIPTS.csv',index=False)
rows=[]; vectors={}
def stat(reg,method,stage,scope,v,config='ALL'):
    x=np.asarray(v,dtype=float)*1000;check(len(x)>0 and np.isfinite(x).all() and (x>=0).all(),stage)
    d=dict(regime=reg,method=method,component=stage,population=scope,configuration=config,n=len(x),mean_ms=x.mean(),median_ms=np.median(x),p05_ms=np.quantile(x,.05),p95_ms=np.quantile(x,.95),p99_ms=np.quantile(x,.99),max_ms=x.max());rows.append(d)
    if config=='ALL': vectors[(reg,method,stage,scope)]=x
    return d
for reg,g in p1.groupby('regime'):
    for cfg,q in [('ALL',g),*list(g.groupby('config'))]:
        for f in f1: stat(reg,'Direct PINN',f,'T1: median of 7',q[f],cfg)
for name,g in [('All',p2),*list(p2.groupby('group'))]:
    for f in f2: stat('Subsonic',name,f,'T2: median of 7, certified roots',g[f])
for name,g in p2.groupby('config'):
    for f in f2: stat('Subsonic',g.group.iloc[0],f,'T2: median of 7, certified roots',g[f],name)
for reg,df,cfgcol,solve in [('Subsonic',sub,'config','solve_total_s'),('Supersonic',sup,'configuration','solve_seconds')]:
    for group,g in df.groupby('group'):
        for cfg,q in [('ALL',g),*list(g.groupby(cfgcol))]:
            stat(reg,group,'spectral_solve','Historical: all attempts',q[solve],cfg)
            if reg=='Supersonic':
                for field in ['spectral_pipeline_seconds','total_pipeline_seconds']: stat(reg,group,field,'Historical: all attempts',q[field],cfg)
                for label,mask in [('Historical: root-converged attempts',q.modal_status!='NO_CONVERGED_ROOT'),('Historical: evaluated modes',q.modal_status=='EVALUATED'),('Historical: uncertified reconstructions',q.modal_status=='RECONSTRUCTION_NOT_CERTIFIED')]:
                    if mask.any():stat(reg,group,'modal_seconds',label,q.loc[mask,'modal_seconds'],cfg)
for label,mask in [('Historical: root-converged attempts',sup.modal_status!='NO_CONVERGED_ROOT'),('Historical: evaluated modes',sup.modal_status=='EVALUATED')]:stat('Supersonic','All','modal_seconds',label,sup.loc[mask,'modal_seconds'])
for group,g in matched.groupby('group'):stat('Subsonic',group,'recomposed_s','T2 matched sample: certified roots only, excludes seed',g.recomposed_s)
S=pd.DataFrame(rows);S.to_csv(T/'TIMING_STATISTICS_MS.csv',index=False,float_format='%.10g')
cv=[]
for kind,d,k,fs in [('T1',d1,['regime','config','id'],f1),('T2',d2,keys,f2)]:
    for f in fs:
        gp=d.groupby(k)[f];v=100*gp.std(ddof=1)/gp.mean()
        for group,x in v.groupby(level=0):cv.append(dict(campaign=kind,group=group,component=f,n=len(x),median_cv_percent=x.median(),p95_cv_percent=x.quantile(.95),p99_cv_percent=x.quantile(.99),max_cv_percent=x.max()))
pd.DataFrame(cv).to_csv(T/'REPEAT_VARIABILITY.csv',index=False)
counts=[]
for reg,df,root,joint,evalcol in [('Subsonic',sub,'root_certified','joint_success','modal_numeric_C1_pass'),('Supersonic',sup,'root_converged','joint_pass','modal_status')]:
    for group,g in df.groupby('group'):
        counts.append(dict(regime=reg,method=group,attempts=len(g),roots=int(g[root].sum()),modal_evaluated_or_C1_pass=int((g[evalcol]=='EVALUATED').sum()) if reg=='Supersonic' else int(g[evalcol].sum()),joint_success=int(g[joint].sum()),joint_success_percent=100*g[joint].mean()))
C=pd.DataFrame(counts);C.to_csv(T/'HISTORICAL_OUTCOMES.csv',index=False)
check(C.joint_success.tolist()==[17991,4580,5847,3079],'joint totals')
# Publication figures: empirical CDFs avoid misleading quartile/mean mixing.
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none','savefig.bbox':'tight'})
colors={'Direct PINN':'#176b87','PINN-seeded':'#176b87','Random-seeded':'#b36b25','Classical':'#555555'}
def ecdf(ax,x,label,color,ls='-'):
    x=np.sort(np.asarray(x)); ax.step(x,np.arange(1,len(x)+1)/len(x),where='post',label=label,color=color,ls=ls,lw=1.6)
def axstyle(ax,title,xlabel):
    ax.set_xscale('log');ax.set_ylim(0,1.025);ax.set_title(title,loc='left',fontweight='medium');ax.set_xlabel(xlabel);ax.set_ylabel('Empirical cumulative fraction');ax.grid(axis='both',alpha=.16,which='major');ax.legend(loc='lower right',frameon=False,fontsize=8)
def save(fig,name):
    for ext in ['pdf','svg','png']:fig.savefig(F/f'{name}.{ext}',dpi=300)
    plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(7.1,3.0),layout='constrained')
for ax,reg in zip(axs,['Subsonic','Supersonic']):
    x=vectors[(reg,'Direct PINN','total_s','T1: median of 7')];scope='T2: median of 7, certified roots' if reg=='Subsonic' else 'Historical: evaluated modes';field='total_s' if reg=='Subsonic' else 'modal_seconds';y=vectors[(reg,'All',field,scope)]
    ecdf(ax,x,f'Direct PINN (n={len(x):,})',colors['Direct PINN']);ecdf(ax,y,f'Classical mode (n={len(y):,})',colors['Classical'],'--');axstyle(ax,('(a) ' if reg=='Subsonic' else '(b) ')+reg,'Latency (ms)');ax.set_xlim(2,1200);ax.legend(loc='center',bbox_to_anchor=(.56,.52),frameon=False,fontsize=7)
save(fig,'CT01_DIRECT_AND_FIXED_ROOT')
fig,axs=plt.subplots(1,2,figsize=(7.1,3.0),layout='constrained')
for ax,reg in zip(axs,['Subsonic','Supersonic']):
    for group in ['PINN-seeded','Random-seeded']:
        x=vectors[(reg,group,'spectral_solve','Historical: all attempts')];ecdf(ax,x,f'{group} (n={len(x):,})',colors[group],'-' if group=='PINN-seeded' else '--')
    axstyle(ax,('(a) ' if reg=='Subsonic' else '(b) ')+reg,'Root-search latency (ms)');ax.set_xlim(150,220000)
save(fig,'CT02_HISTORICAL_SPECTRAL_SEARCH')
fig,axs=plt.subplots(1,2,figsize=(7.1,3.0),layout='constrained')
for ax,field,title in zip(axs,['spectral_pipeline_seconds','total_pipeline_seconds'],['(a) Spectral pipeline','(b) Spectral + modal components']):
    for group in ['PINN-seeded','Random-seeded']:
        x=vectors[('Supersonic',group,field,'Historical: all attempts')];ecdf(ax,x,f'{group} (n={len(x):,})',colors[group],'-' if group=='PINN-seeded' else '--')
    axstyle(ax,title,'Accumulated latency (ms)');ax.set_xlim(150,220000)
save(fig,'CT03_SUPERSONIC_PIPELINE')
# LaTeX fragments; explicitly state timing boundaries in accompanying captions.
def lookup(reg,method,field,scope):return S[(S.regime==reg)&(S.method==method)&(S.component==field)&(S.population==scope)&(S.configuration=='ALL')].iloc[0]
def tex_table(name,caption,label,items):
    lines=[r'\begin{table}[t]',r'\centering',r'\small',r'\caption{'+caption+'}',r'\label{'+label+'}',r'\begin{tabular}{llrrrr}',r'\hline',r'Regime & Operation & $n$ & Mean & Median & P95 \\',r'\hline']
    for reg,op,d in items:lines.append(f'{reg} & {op} & {int(d.n)} & {d.mean_ms:.3f} & {d.median_ms:.3f} & {d.p95_ms:.3f} '+r'\\')
    lines += [r'\hline',r'\end{tabular}',r'\end{table}',''];(T/name).write_text('\n'.join(lines))
items=[]
for reg in ['Subsonic','Supersonic']:
    for op,f in [('Routing','routing_s'),('Spectrum','spectral_s'),('Modal prediction','modal_s'),('Routed spectral prediction','seed_total_s'),('Full direct inference','total_s')]:items.append((reg,op,lookup(reg,'Direct PINN',f,'T1: median of 7')))
tex_table('CT_T1_DIRECT.tex','Direct inference latencies in ms on a single logical CPU (Xeon Gold 6248), with preloaded models and a 241-point grid. Statistics use the per-point median of seven repetitions. Loading, warmup and reference scoring are excluded. Operations are timed independently; their medians are not additive.','tab:direct_timing',items)
items=[]
for reg in ['Subsonic','Supersonic']:
    for group in ['PINN-seeded','Random-seeded']:
        items.append((reg,group+' search',lookup(reg,group,'spectral_solve','Historical: all attempts')))
        field,scope=('total_s','T2: median of 7, certified roots') if reg=='Subsonic' else ('modal_seconds','Historical: root-converged attempts');items.append((reg,group+' fixed-root',lookup(reg,group,field,scope)))
        if reg=='Supersonic':items.append((reg,group+' cumulative',lookup(reg,group,'total_pipeline_seconds','Historical: all attempts')))
tex_table('CT_T2_CLASSICAL.tex','Classical timings in ms. Root search includes all attempts. Fixed-root timings are conditional on certified subsonic roots (seven repetitions per selected root) or converged supersonic roots (historical single measurements, including uncertified reconstructions). Supersonic cumulative latency is the sum of archived spectral pipeline and modal timings, not continuous wall time. Historical subsonic CPU identity is unverified.','tab:classical_timing',items)
ratios=[]
for reg in ['Subsonic','Supersonic']:
    p=lookup(reg,'PINN-seeded','spectral_solve','Historical: all attempts');r=lookup(reg,'Random-seeded','spectral_solve','Historical: all attempts');ratios.append(dict(regime=reg,comparison='Random/PINN root-search, all attempts',mean_ratio=r.mean_ms/p.mean_ms,median_ratio=r.median_ms/p.median_ms))
p=lookup('Supersonic','PINN-seeded','total_pipeline_seconds','Historical: all attempts');r=lookup('Supersonic','Random-seeded','total_pipeline_seconds','Historical: all attempts');ratios.append(dict(regime='Supersonic',comparison='Random/PINN cumulative components, all attempts',mean_ratio=r.mean_ms/p.mean_ms,median_ratio=r.median_ms/p.median_ms))
for reg in ['Subsonic','Supersonic']:
    p=lookup(reg,'Direct PINN','total_s','T1: median of 7');r=lookup(reg,'All','total_s' if reg=='Subsonic' else 'modal_seconds','T2: median of 7, certified roots' if reg=='Subsonic' else 'Historical: root-converged attempts');ratios.append(dict(regime=reg,comparison='Fixed-root classical / direct PINN, descriptive unpaired',mean_ratio=r.mean_ms/p.mean_ms,median_ratio=r.median_ms/p.median_ms))
pd.DataFrame(ratios).to_csv(T/'DESCRIPTIVE_RATIOS.csv',index=False)
overlap=p1[p1.regime=='Subsonic'][['config','id']].merge(p2[p2.group=='PINN-seeded'][['config','point_id']],left_on=['config','id'],right_on=['config','point_id']);
report={'status':'PASS_POSTPROCESSING','input_archive_sha256':expected,'historical_member_sha256':H,'T1_points':len(p1),'T1_repetitions':len(d1),'T2_sub_roots':len(p2),'T2_sub_repetitions':len(d2),'T1_T2_sub_overlap':len(overlap),'sup_reconstruction_source_counts':sup.reconstruction_source.value_counts().to_dict(),'new_scientific_computations':0,'new_slurm_jobs':0,'limits':['T1 and T2 selection deterministic, not representative','Historical subsonic solve CPU identity unverified','Sup historical single timing; no continuous end-to-end wall time','T2 sub is cached replay C1, not full historical S8-v2 certification','No full-population subsonic modal or total latency available','Matched subsonic recomposition excludes seed generation and failures without roots; not wall time']}
(ROOT/'VALIDATION.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2));print(pd.DataFrame(ratios).to_string(index=False));print(S[(S.component=='recomposed_s')].to_string(index=False));print('ASSETS_PASS')

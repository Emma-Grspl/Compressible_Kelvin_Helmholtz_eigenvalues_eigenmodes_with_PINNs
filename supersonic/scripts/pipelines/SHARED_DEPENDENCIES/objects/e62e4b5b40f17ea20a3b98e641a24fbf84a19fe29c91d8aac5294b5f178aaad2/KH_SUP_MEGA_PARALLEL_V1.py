#!/usr/bin/env python3
"""KH supersonic multi-expert adaptive campaign, append-only & strict full triplets.

Local execution requires Jean Zay historical N120, frozen N160 V3, H2 split02,
verified N160 V5 utility module, and N160 joint provisional audit pointwise.
Stages: selftest, prepare, classical, status, rescue-list, finalize, smoke,
        gpu-list, gpu. Dataset and manifest promotion deliberately NOT implemented.

Reference REF2000 coordinates used for exclusion and development failure locations
only; never used as numerical training labels. This does NOT imply independent test.
"""
from __future__ import annotations
import argparse, csv, hashlib, importlib.util, inspect, json, math, os, shutil, subprocess, sys
from collections import Counter, defaultdict
from pathlib import Path

# 100 new full classical triplets as a *target*, across 14 experts.
QUOTAS = {'PINN_07':12,'PINN_10':12,'PINN_13':8,'PINN_15':8,
          'PINN_12':8,'PINN_09':8,'PINN_08':8,'PINN_05':8,
          'PINN_04':6,'PINN_11':6,'PINN_14':6,'PINN_03':4,
          'PINN_06':4,'PINN_17':2}
assert sum(QUOTAS.values()) == 100
# Only CLI switches exercised by the archived N160 full-triplet trainer.
SCHEDULES = {
  'base':  ('2e-4','1e-4','5e-5','5e-5'),
  'slow':  ('1e-4','7e-5','2.5e-5','2.5e-5'),
  'modal': ('1.5e-4','1.5e-4','4e-5','7e-5'),
}
LEARNING = [
 ('L01_N160_A','PINN_01','N160','base',261101),
 ('L01_N160_B','PINN_01','N160','slow',261102),
 ('L01_N160_C','PINN_01','N160','modal',261103),
 ('L02_H2A_A','PINN_02','H2_CHILD_A','base',261201),
 ('L02_H2A_B','PINN_02','H2_CHILD_A','modal',261202),
 ('L02_H2B_CONTROL','PINN_02','H2_CHILD_B','base',261203),
 ('L04_N120_A','PINN_04','N120','base',261401),
 ('L04_N120_B','PINN_04','N120','slow',261402),
 ('L10_N120_A','PINN_10','N120','base',262001),
 ('L10_N120_B','PINN_10','N120','slow',262002),
]
REF_TOL=2e-6
OLD_TOL=1e-5
POINT_MIN=3e-5  # additional rectangle-scale point spacing from frozen REF
PILOT=(3,3,3)
FULL=(2000,4000,4000)


def must(ok,msg):
    if not ok: raise RuntimeError('STOP: '+str(msg))
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for z in iter(lambda:f.read(1<<20),b''):h.update(z)
    return h.hexdigest()
def jsonable(x):
    try:
        import numpy as np
        if isinstance(x,np.generic): return x.item()
        if isinstance(x,np.ndarray): return x.tolist()
    except ImportError: pass
    if isinstance(x,complex):return {'real':x.real,'imag':x.imag}
    if isinstance(x,Path):return str(x)
    raise TypeError('Cannot JSON serialize '+type(x).__name__)
def dump(p,d):
    Path(p).write_text(json.dumps(d,indent=2,sort_keys=True,allow_nan=False,default=jsonable)+'\n')
def load(p):return json.loads(Path(p).read_text())
def read(p):
    with Path(p).open(newline='',encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    must(bool(rows),'empty CSV '+str(p))
    return rows
def write(p,rows,columns=None):
    must(rows,'refusing empty CSV '+str(p))
    columns=columns or list(rows[0]); columns=list(columns)
    with Path(p).open('w',newline='',encoding='utf-8') as f:
        wr=csv.DictWriter(f,fieldnames=columns,extrasaction='ignore');wr.writeheader();wr.writerows(rows)
def xy(r):return (float(r['Mach']),float(r['alpha']))
def ck(p):return (round(p[0],9),round(p[1],9))
def yes(x):return str(x).lower().strip() in ('true','yes','1','1.0')
def active_dataset(p):
    rows=read(p)
    must(all(r.get('mach_split','').lower()=='train' and yes(r.get('usable_as_training_anchor','false')) for r in rows),
         'nontrain/noncomplete anchors in '+str(p))
    must(len({ck(xy(r)) for r in rows})==len(rows),'duplicate local anchor '+str(p))
    return rows

def module(name,path):
    spec=importlib.util.spec_from_file_location(name,str(path))
    must(spec is not None and spec.loader is not None,'import spec '+str(path))
    m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m

def halton(i,b):
    v=0.; den=1.
    while i:
        i,r=divmod(i,b);den*=b;v+=r/den
    return v

def paths(n160):
    p=load(n160/'PLAN_N160.json')
    must(sha(n160/'PLAN_N160.json')==load(n160/'MANIFEST_N160_JOINT.json')['plan_sha256'],
         'frozen N160 manifest/plan SHA mismatch')
    ref=[]
    for key in ('reference_corrected','reference_benchmark'):
        f=Path(p[key]);must(f.is_file() and sha(f)==p[key+'_sha256'],'REF SHA '+key)
        rs=read(f);must(len(rs)==2000,'REF2000 count '+key);ref.extend(map(xy,rs))
    root=Path(p['root']);must(root.is_dir(),'root missing')
    return p,root,ref


def gather(n160,h2):
    """True FULL classical spectral/modal sources, SHA pinned.
    N160 for 01/06/07; all others N120, plus two special H2 datasets.
    """
    nplan,root,ref=paths(n160)
    run=Path(nplan['historical_run'])
    historic=load(run/'TASKS.json')
    hist={t['pinn_id']:t for t in historic if int(t.get('N',0))==120}
    must(len(hist)==17,'historical 17 expert tasks expected')
    nm=load(n160/'MANIFEST_N160_JOINT.json')
    sources={};all_old=[]
    for parent,t in sorted(hist.items()):
        for k,h in [('dataset','dataset_sha256'),('config','config_sha256'),('trainer','trainer_sha256'),('mode_index','mode_index_sha256')]:
            f=Path(t[k]);must(f.is_file() and sha(f)==t[h],parent+' N120 '+k+' SHA drift')
        all_old.extend(map(xy,active_dataset(Path(t['dataset']))))
        if parent in ('PINN_01','PINN_06','PINN_07'):
            s=nm['tasks'][parent]
            src={'dataset':s['dataset'],'config':s['config'],'index':s['modal_index'],
                 'trainer':s['trainer'],'origin_trainer':t['trainer'],
                 'source':'N160','parent':parent,
                 'hashes':{'dataset':s['dataset_sha256'],'config':s['config_sha256'],
                           'index':s['modal_index_sha256'],'trainer':s['trainer_sha256']}}
        else:
            src={'dataset':t['dataset'],'config':t['config'],'index':t['mode_index'],
                 'trainer':t['trainer'],'origin_trainer':t['trainer'],
                 'source':'N120','parent':parent,
                 'hashes':{'dataset':t['dataset_sha256'],'config':t['config_sha256'],
                           'index':t['mode_index_sha256'],'trainer':t['trainer_sha256']}}
        sources[parent]=src
    must(len({ck(z) for z in all_old})==120,'expected 120 original unique full anchors')
    # All 40 N160 computed anchors, INCLUDING the eight PINN_01 anchors that
    # are not active in the selected hybrid, must veto further selection.
    n160_new=[]
    for x in read(n160/'CANDIDATES_40.csv'):
        r=n160/'classical'/x['id']/'RESULT.json'; f=n160/'classical'/x['id']/'mode_full.npz'
        must(r.is_file() and f.is_file(),'missing N160 certified full triplet '+x['id'])
        d=load(r)
        must(d['status']=='NUMERIC_AND_SEED_CONSISTENT' and sha(f)==d['mode_npz_sha256'],
             'N160 full triplet invalid '+x['id'])
        n160_new.append(xy(x))
    must(len({ck(z) for z in n160_new})==40,'N160 new unique count')
    # Reuse N120 H2 child training data; no supplemental spectral-only labels.
    hm=load(h2/'MANIFEST_H1_H2_V1.json')
    ht={}
    for child in ('H2_CHILD_A','H2_CHILD_B'):
        z=hm['tasks'][child]
        ht[child]={'dataset':z['dataset'],'config':z['config'],
                   'index':hm['modal_reference_index'],'trainer':hm['trainer'],
                   'origin_trainer':hm['trainer'],'source':child,'parent':'PINN_02',
                   'hashes':{'dataset':z['dataset_sha256'],'config':z['config_sha256'],
                             'index':hm['modal_reference_index_sha256'],
                             'trainer':hm['trainer_sha256']}}
    sources.update(ht)
    for parent,s in sources.items():
        for k,v in s['hashes'].items():
            must(Path(s[k]).is_file() and sha(s[k])==v,'source drift '+parent+' '+k)
        ds=active_dataset(Path(s['dataset']));idx=read(Path(s['index']))
        ix=defaultdict(list)
        for row in idx: ix[ck(xy(row))].append(row)
        for a in ds:
            matches=ix[ck(xy(a))]
            must(len(matches)==1 and abs(float(matches[0]['cr'])-float(a['cr']))<1e-8 and
                 abs(float(matches[0]['ci'])-float(a['ci']))<1e-8,
                 'incomplete spectral/modal triplet '+parent+' '+str(xy(a)))
            # Verify the actual frozen complex-mode bytes, not just the CSV.
            mode=matches[0]
            for pathkey,hashkey in (('mode_npz','mode_npz_sha256'),
                                    ('source_result','source_result_sha256')):
                if mode.get(pathkey) or mode.get(hashkey):
                    f=Path(mode.get(pathkey,''))
                    must(bool(mode.get(hashkey)) and f.is_file() and sha(f)==mode[hashkey],
                         'historical modal provenance changed '+parent+' '+pathkey)
    forbidden=list(dict((ck(z),z) for z in all_old+n160_new).values())
    must(len(forbidden)==160,'160 unique produced classical anchors expected')
    return nplan,root,ref,forbidden,sources


def select(parent,base,points,ref_tree,forbidden_tree,all_ref,all_forbidden,n,used):
    """Deterministic greedy hotspot+coverage placement, no REF labels.

    Selection may reach up to 0.09 normalized chart units beyond the current
    convex hull, but demands proximity to >=2 certified anchor seeds. Classical
    branch-continuation tests independently decide whether it is usable.
    """
    import numpy as np
    from scipy.spatial import cKDTree, ConvexHull
    config=load(base['config']);bounds=[float(config[k]) for k in ('mach_min','mach_max','alpha_min','alpha_max')]
    ml,mh,al,ah=bounds; must(ml<mh and al<ah,'bad chart geometry '+parent)
    A=np.asarray([xy(x) for x in active_dataset(Path(base['dataset']))]);
    def scale(v):
        v=np.asarray(v,dtype=float);return (v-np.array([ml,al]))/np.array([mh-ml,ah-al])
    hullpts=scale(A); must(len(A)>=3,'insufficient anchors '+parent)
    hull=ConvexHull(hullpts)
    poly=hullpts[hull.vertices]
    fails=[];weights=[]
    for x in points:
        if x['expert']!=parent or x['joint_category_provisional']=='JOINT_PASS':continue
        fails.append(xy(x));cat=x['joint_category_provisional']
        weights.append({'BOTH_FAIL':1.3,'MODAL_ONLY_FAIL':1.15,'SPECTRAL_ONLY_FAIL':1.,
                        'MODAL_NOT_EVALUATED':0.45}.get(cat,0.))
    must(fails,'no failures to motivate density '+parent)
    treefail=cKDTree(scale(fails));seedtree=cKDTree(hullpts)
    rngstart=10000*int(parent[-2:])+197
    grid=[]
    for j in range(1,16001):
        # Avoid exact chart vertices and high-risk degenerate boundary seeds.
        u=.006+.988*halton(j+rngstart,2);v=.006+.988*halton(j+rngstart,3)
        grid.append((round(ml+(mh-ml)*u,10),round(al+(ah-al)*v,10)))
    Q=np.asarray(grid);QS=scale(Q)
    from scipy.spatial import Delaunay
    tri=Delaunay(poly)
    inside=(tri.find_simplex(QS)>=0)
    # euclidean distance to convex-hull segments in normalized geometry.
    outdist=np.full(len(Q),np.inf)
    for a,b in zip(poly,np.roll(poly,-1,axis=0)):
        direction=b-a
        t=np.clip(((QS-a)*direction).sum(axis=1)/max(float(direction@direction),1e-15),0,1)
        dist=np.linalg.norm(QS-(a+t[:,None]*direction),axis=1)
        outdist=np.minimum(outdist,dist)
    outdist=np.where(inside,0.,outdist)
    d2,_=seedtree.query(QS,k=2)
    df,idx=treefail.query(QS,k=1)
    # One point per candidate: REF veto in both physical axes in every catalog.
    refclose=ref_tree.query_ball_point(Q,r=REF_TOL,p=np.inf)
    priorclose=forbidden_tree.query_ball_point(Q,r=OLD_TOL,p=np.inf)
    # Additional normalized margin from any REF location to avoid near copies.
    refnorm_tree=cKDTree(scale(all_ref))
    ref_norm=refnorm_tree.query(QS,k=1)[0]
    good=(~np.array([bool(x) for x in refclose])) & (~np.array([bool(x) for x in priorclose])) & \
          (ref_norm>POINT_MIN) & (d2[:,0]>.012) & (d2[:,1]<.36) & (outdist<=.09)
    candidates=np.flatnonzero(good)
    must(len(candidates)>=n*10,'insufficient safe candidate space for '+parent)
    # Density near failed *regions*; do not select the REF2000 point itself.
    weight=np.asarray(weights)
    meanfail=weight[idx]*np.exp(-(df/.115)**2)
    spread=np.minimum(d2[:,0],.26)/.26
    edge=np.minimum(outdist,.09)/.09
    extrapolate={'PINN_07','PINN_08','PINN_09','PINN_11','PINN_14','PINN_15','PINN_17','PINN_03'}
    escale=0.60 if parent in extrapolate else .05
    scores=3.1*meanfail+0.8*spread+escale*edge-1.5*np.maximum(d2[:,1]-.25,0)
    chosen=[];idxchosen=[]
    # Diversity: trade off hotspot score vs distance from already chosen points.
    for _ in range(n):
        cand=[i for i in candidates if i not in idxchosen and
              (not idxchosen or np.min(np.linalg.norm(QS[idxchosen]-QS[i],axis=1))>.045)]
        must(cand,'not enough distinct candidates for '+parent)
        best=max(cand,key=lambda i:(float(scores[i]) + .40*(min(np.linalg.norm(QS[idxchosen]-QS[i],axis=1)) if idxchosen else .2),
                                    float(Q[i,0]),float(Q[i,1])))
        idxchosen.append(best)
        chosen.append({'Mach':f'{Q[best,0]:.10f}','alpha':f'{Q[best,1]:.10f}',
                       'nearest_anchor_normalized':round(float(d2[best,0]),8),
                       'second_anchor_normalized':round(float(d2[best,1]),8),
                       'nearest_failed_target_normalized':round(float(df[best]),8),
                       'outside_anchor_hull':bool(not inside[best]),
                       'hull_extension_normalized':round(float(outdist[best]),8),
                       'candidate_score':round(float(scores[best]),8)})
    return chosen


def prepare(a):
    must(not a.out.exists(),'output already exists; use fresh versioned path')
    nplan,root,ref,forbidden,sources=gather(a.n160,a.h2)
    sourcepoint=a.n160/'results/MODAL_S8_N160_COMPARE_V1/N160_HYBRID_S5_MODAL_POINTWISE_2000.csv'
    from collections import Counter
    pr=read(sourcepoint)
    must(len(pr)==2000 and len({int(x['target_id']) for x in pr})==2000,'bad REF2000 pointwise IDs')
    must(Counter(x['joint_category_provisional'] for x in pr)==
         Counter({'JOINT_PASS':1839,'SPECTRAL_ONLY_FAIL':133,
                  'MODAL_ONLY_FAIL':8,'BOTH_FAIL':4,'MODAL_NOT_EVALUATED':16}),
         'pointwise taxonomy drift')
    # Pin against previous N160 provisional S8 manifest.
    mr=load(a.n160/'results/MODAL_S8_N160_COMPARE_V1/MANIFEST_RESULT.json')
    must(sha(sourcepoint)==mr['new_2000_csv_sha256'],'pointwise SHA drift')
    must(len(ref)==4000 and len({ck(p) for p in forbidden})==160,'REF or historical anchor count drift')
    from scipy.spatial import cKDTree
    rt=cKDTree(ref);ft=cKDTree(forbidden)
    out=a.out
    allc=[];used=list(forbidden)
    # Primary first, reserve second. Reserve positions are never run by initial CPU array.
    assigned=defaultdict(list)
    for p,n in QUOTAS.items():
        s=select(p,sources[p],pr,rt,cKDTree(used),ref,used,n+max(4,math.ceil(.60*n)),used)
        for k,x in enumerate(s):
            x.update(parent=p,priority='PRIMARY' if k<n else 'RESERVE',priority_rank=k)
            assigned[p].append(x)
        used += [xy(x) for x in s]
    # Enforce pairwise collision across all proposed candidates, old/new and REF.
    for i,x in enumerate(used[160:]):
        pt=xy(x) if isinstance(x,dict) else x
        must(all(not (abs(pt[0]-q[0])<=REF_TOL and abs(pt[1]-q[1])<=REF_TOL) for q in ref),
             'REF2000 collision '+str(i))
        must(all(not (abs(pt[0]-q[0])<=OLD_TOL and abs(pt[1]-q[1])<=OLD_TOL) for q in used[:160]),
             'old/new anchor collision '+str(i)+' pt='+str(pt)+' old='+str(next((q for q in used[:160] if abs(pt[0]-q[0])<=OLD_TOL and abs(pt[1]-q[1])<=OLD_TOL),None)))
    primaries=[];reserves=[]
    for p in QUOTAS:
        primaries.extend(assigned[p][:QUOTAS[p]])
        reserves.extend(assigned[p][QUOTAS[p]:])
    allc=primaries+reserves
    for i,x in enumerate(allc):x['id']=f'MEGA_{i:03d}';x['array_index']=i
    v5=Path.home()/'kh_sup_n160_joint_v5.py'
    adapter=Path(__file__).resolve()
    must(v5.is_file(),'verified V5 script missing '+str(v5))
    loader=a.n160/'code/n160_modal_loader.py'
    must(loader.is_file(),'N160 strict modal loader missing')
    out.mkdir(parents=True)
    for d in ('classical','logs','tasks','code','results','pilot_runs','runs'):(out/d).mkdir()
    shutil.copy2(loader,out/'code/n160_modal_loader.py')
    write(out/'CANDIDATES.csv',allc)
    # Not a physical branch qualification, only a locked proposal.
    plan={'protocol':'KH_SUP_MEGA_PARALLEL_V1','root':str(root),'n160':str(a.n160),
          'h2':str(a.h2),'n160_plan_sha256':sha(a.n160/'PLAN_N160.json'),
          'ref_files':{key:{'path':nplan[key],'sha256':nplan[key+'_sha256']}
                       for key in ('reference_corrected','reference_benchmark')},
          'pointwise':str(sourcepoint),'pointwise_sha256':sha(sourcepoint),
          'adapter':str(v5),'adapter_sha256':sha(v5),
          'script':str(adapter),'script_sha256':sha(adapter),
          'modal_loader_sha256':sha(out/'code/n160_modal_loader.py'),
          'candidate_sha256':sha(out/'CANDIDATES.csv'),
          'quotas':QUOTAS,'primary':len(primaries),'reserves':len(reserves),
          'task_index_order':[task_name(x) for x in QUOTAS]+[r[0] for r in LEARNING],
          'sources':sources,'learning':LEARNING,
          'policy':'development-selected locations REF2000 coordinates excluded; all classical triplets cr/ci/mode from certified solver and independent continuation; no promotion'}
    dump(out/'PLAN.json',plan)
    (out/'PRIMARY_ARRAY.txt').write_text(f'0-{len(primaries)-1}%12\n')
    print('MEGA_PREPARE_PASS','QUOTAS',sum(QUOTAS.values()),'CPU_PRIMARY',len(primaries),
          'FROZEN_RESERVE',len(reserves),'LEARNING',len(LEARNING),'N160_PROVENANCE_PINNED')
    print('PRIMARY_ARRAY',f'0-{len(primaries)-1}%12')
    for p,n in QUOTAS.items(): print('DENSITY',p,'TARGET',n,'RESERVE',len(assigned[p])-n)


def check(out):
    pp=out/'PLAN.json';must(pp.is_file(),'stage prepare not complete')
    p=load(pp)
    # This script is also pinned; never silently change executable mid-campaign.
    must(sha(Path(p['script']))==p['script_sha256'],'campaign Python source changed')
    must(sha(Path(p['adapter']))==p['adapter_sha256'],'verified classical V5 source changed')
    must(sha(out/'CANDIDATES.csv')==p['candidate_sha256'],'candidates changed')
    must(sha(out/'code/n160_modal_loader.py')==p['modal_loader_sha256'],'modal loader changed')
    must(sha(Path(p['pointwise']))==p['pointwise_sha256'],'development table changed')
    must(sha(Path(p['n160'])/'PLAN_N160.json')==p['n160_plan_sha256'],'N160 base changed')
    for x in p['ref_files'].values():
        must(sha(x['path'])==x['sha256'],'REF2000 catalog changed')
    for k,s in p['sources'].items():
        for field,h in s['hashes'].items():
            must(sha(s[field])==h,'source '+k+' '+field+' changed')
    return p


def classical(a):
    p=check(a.out);candidate=read(a.out/'CANDIDATES.csv')
    must(a.index is not None and 0<=a.index<len(candidate),'invalid CPU array index')
    x=candidate[a.index];name=x['id']; dest=a.out/'classical'/name
    if dest.exists():
        r=dest/'RESULT.json';must(r.is_file(),'previous failed attempt retained; use reserve for '+name)
        d=load(r);f=Path(d['mode_npz']);must(f.is_file() and sha(f)==d['mode_npz_sha256'],'prior result invalid')
        print('CLASSICAL_ALREADY_COMPLETE_SHA_PASS',name);return
    dest.mkdir()
    source=p['sources'][x['parent']]
    cfg=load(source['config']); old=active_dataset(Path(source['dataset']))
    ml,mh,al,ah=[float(cfg[k]) for k in ('mach_min','mach_max','alpha_min','alpha_max')]
    point=xy(x)
    ranked=sorted(old,key=lambda r:math.hypot((float(r['Mach'])-point[0])/(mh-ml),
                                                 (float(r['alpha'])-point[1])/(ah-al)))
    attempts=[];accepted=[];continuation=[];status='BLOCKED';reason='not started'
    try:
        n=module('n160_v5_cl_'+name,p['adapter'])
        must(len(inspect.signature(n.numerical_mode).parameters)==3,'V5 numerical_mode signature unexpected')
        solver=n.load_classical(Path(p['root']))
        seeds=[]
        for z in ranked[:10]:
            v=(float(z['cr']),float(z['ci']))
            if v[1]>0 and v not in seeds:seeds.append(v)
        must(len(seeds)>=2,name+' fewer than two distinct certified seeds')
        options={'root_tolerance':1e-8,'max_nfev':115,'ci_floor':1e-12,
          'ci_upper':0.25,'cr_half_width':0.12,'ci_factor':200.,
          'method':'DOP853','fallbacks':[
          dict(name='strict_L30',extent=30.,matching_y=1.,max_step=.25,rtol=1e-10,atol=1e-12),
          dict(name='strict_L40',extent=40.,matching_y=1.,max_step=.20,rtol=1e-11,atol=1e-13)]}
        for j,(cr,ci) in enumerate(seeds[:5]):
            try:
                res,att=solver.solve_with_fallbacks(Mach=point[0],alpha=point[1],
                         seed_cr=cr,seed_ci=ci,config=options)
                attempts.append({'seed':j,'root':res,'detail':att})
                if res is not None and bool(res['accepted']):accepted.append((j,res))
                if len(accepted)>=2:break
            except Exception as exc:attempts.append({'seed':j,'exception':repr(exc)})
        must(len(accepted)>=2,'fewer than two independent accepted roots')
        r1=accepted[0][1];r2=accepted[1][1]
        must(max(abs(r1['cr']-r2['cr']),abs(r1['ci']-r2['ci']))<=2e-5,
             'independent numerical roots disagree')
        strict=solver.SolverSettings('mega_strict_L40',40.,1.,.15,3e-11,3e-13)
        sec=solver.solve_once(Mach=point[0],alpha=point[1],seed_cr=r1['cr'],
                             seed_ci=r1['ci'],settings=strict,config=options)
        must(bool(sec['accepted']) and max(abs(r1['cr']-sec['cr']),
             abs(r1['ci']-sec['ci']))<=2e-5,'strict independent solve does not agree')
        frame,stats=n.numerical_mode(solver.base,point,complex(sec['cr'],sec['ci']))
        must(math.hypot(float(stats['delta_kappa_at_match']),
                        float(stats['delta_q_at_match']))<=1e-4,'modal stitching mismatch')
        settings=solver.SolverSettings('mega_branch_path',30.,1.,.25,1e-10,1e-12)
        for z in ranked[:7]:
            m0,a0=xy(z);cr,ci=float(z['cr']),float(z['ci']);hist=[];success=True
            for frac in (1/3,2/3,1.):
                ma=m0+(point[0]-m0)*frac;aa=a0+(point[1]-a0)*frac
                try:
                    r=solver.solve_once(Mach=ma,alpha=aa,seed_cr=cr,seed_ci=ci,
                                        settings=settings,config=options)
                    if not bool(r['accepted']):success=False;hist.append('NOT_ACCEPTED');break
                    cr,ci=float(r['cr']),float(r['ci']);hist.append([ma,aa,cr,ci])
                except Exception as exc:success=False;hist.append(repr(exc));break
            same=success and max(abs(cr-sec['cr']),abs(ci-sec['ci']))<=2e-5
            continuation.append({'starting_anchor':[m0,a0],'path_succeeded':bool(success),
                                 'same_root':bool(same),'history':hist})
            if sum(z['same_root'] for z in continuation)>=2:break
        must(sum(z['same_root'] for z in continuation)>=2,
             'fewer than two independent complete-anchor branch continuations')
        import numpy as np
        arrays={
          'modal_nominal__y':frame['y'].to_numpy(dtype=float),
          'modal_nominal__p_real':frame['p_real'].to_numpy(dtype=float),
          'modal_nominal__p_imag':frame['p_imag'].to_numpy(dtype=float),
          'modal_nominal__kappa':frame['kappa'].to_numpy(dtype=float),
          'modal_nominal__q':frame['q'].to_numpy(dtype=float)}
        for v in arrays.values():must(np.isfinite(v).all(),'nonfinite modal output')
        f=dest/'mode_full.npz';np.savez_compressed(f,**arrays)
        result={'id':name,'parent':x['parent'],'Mach':point[0],'alpha':point[1],
                'cr':float(sec['cr']),'ci':float(sec['ci']),
                'omega_i':point[1]*float(sec['ci']),
                'status':'NUMERIC_AND_SEED_CONSISTENT','solver':sec,
                'modal_stats':stats,'continuation':continuation,
                'mode_npz':str(f.resolve()),'mode_npz_sha256':sha(f),
                'certification_scope':'independent numerics + two classical-branch continuations; NOT external Blumen qualification'}
        dump(dest/'RESULT.json',result);status='NUMERIC_AND_SEED_CONSISTENT';reason=''
        print('MEGA_CLASSICAL_TRIPLET_PASS',name,x['parent'],'SHA',sha(f),flush=True)
    except Exception as exc:
        reason=repr(exc)
        print('MEGA_CLASSICAL_BLOCKED',name,x['parent'],reason,file=sys.stderr,flush=True)
    dump(dest/'ATTEMPTS.json',{'candidate':x,'status':status,'reason':reason,
                              'accepted_seeds':[j for j,_ in accepted],
                              'attempts':attempts,'continuation':continuation,
                              'solver_source':p['adapter']})
    must(status=='NUMERIC_AND_SEED_CONSISTENT',name+': '+reason)


def verified_result(out,c):
    f=out/'classical'/c['id']/'RESULT.json';mode=f.parent/'mode_full.npz'
    if not f.is_file():return None
    d=load(f)
    must(d['status']=='NUMERIC_AND_SEED_CONSISTENT' and d['id']==c['id'] and
         d['parent']==c['parent'] and
         abs(d['Mach']-float(c['Mach']))<1e-9 and
         abs(d['alpha']-float(c['alpha']))<1e-9 and
         mode.is_file() and sha(mode)==d['mode_npz_sha256'],
         'invalid frozen triplet '+c['id'])
    must(float(d['ci'])>0 and math.isfinite(float(d['cr'])),'bad new spectrum '+c['id'])
    import numpy as np
    with np.load(mode,allow_pickle=False) as z:
        need={'modal_nominal__y','modal_nominal__p_real','modal_nominal__p_imag',
              'modal_nominal__kappa','modal_nominal__q'}
        must(need.issubset(z.files),'incomplete mode '+c['id'])
        for k in need:must(np.isfinite(z[k]).all(),'nonfinite mode '+c['id'])
    return d


def rescue_list(a):
    p=check(a.out);candidate=read(a.out/'CANDIDATES.csv');by=defaultdict(list)
    # Prevent a premature reserve launch while primary CPU jobs remain queued or
    # have not even produced an attempt directory. Slurm exit state is still
    # independently inspected by the user using sacct.
    missing_primary=[c['id'] for c in candidate if c['priority']=='PRIMARY'
                     and not (a.out/'classical'/c['id']).is_dir()]
    must(not missing_primary,'primary classical tasks not started/finished; first missing '+
         ','.join(missing_primary[:8]))
    if shutil.which('squeue') and os.environ.get('USER'):
        queued=subprocess.run(['squeue','-h','-u',os.environ['USER'],
                               '-n','KH_MEGA_CLASSICAL'],capture_output=True,text=True)
        must(queued.returncode==0 and not queued.stdout.strip(),
             'classical CPU array still queued/running: '+queued.stdout.strip())
    for c in candidate:by[c['parent']].append(c)
    indices=[]
    for parent,n in p['quotas'].items():
        v=by[parent]
        valid=sum(verified_result(a.out,c) is not None for c in v)
        missing=max(0,n-valid)
        if missing:
            reserve=[c for c in v if c['priority']=='RESERVE' and not (a.out/'classical'/c['id']).exists()]
            selected=reserve[:min(len(reserve),max(missing*2,missing+2))]
            indices.extend(int(c['array_index']) for c in selected)
            print('NEEDS_RESCUE',parent,'MISSING',missing,'AVAILABLE_RESERVE',len(reserve),
                  'SUGGESTED',len(selected))
    if not indices:print('RESCUE_NOT_NEEDED_OR_EXHAUSTED')
    target=a.out/'RESCUE_ARRAY.txt'
    # Generated text may be rerun, but no source/classical data is changed.
    target.write_text(','.join(map(str,sorted(indices)))+'%12\n' if indices else '\n')
    print('RESCUE_ARRAY',target,repr(target.read_text().strip()))


def task_name(parent):return 'D_'+parent

def finalize(a):
    p=check(a.out);cand=read(a.out/'CANDIDATES.csv');by=defaultdict(list)
    for c in cand:by[c['parent']].append(c)
    all_tasks=[]
    # Learning branch is independent from classical completion.
    for name,parent,variant,schedule,seed in p['learning']:
        source=p['sources'][variant] if variant in ('H2_CHILD_A','H2_CHILD_B') else p['sources'][parent]
        if variant=='N120' and source['source']!='N120':
            must(False,'wrong historical source '+name)
        if variant=='N160' and source['source']!='N160':
            must(False,'wrong enriched source '+name)
        spec={'name':name,'parent':parent,'variant':variant,'source':source,
              'new':[],'schedule':schedule,'seed':seed,'class':'LEARNING'}
        try:
            make_task(a.out,p,spec)
            all_tasks.append(name)
        except Exception as exc:
            print('TASK_BLOCKED',name,repr(exc),file=sys.stderr)
    for parent,n in p['quotas'].items():
        passed=[]
        for c in by[parent]:
            if verified_result(a.out,c) is not None:passed.append(c)
        if len(passed)<n:
            print('DENSITY_NOT_READY',parent,'CERTIFIED',len(passed),'REQUIRED',n)
            continue
        selected=passed[:n]
        spec={'name':task_name(parent),'parent':parent,'variant':'DENSITY',
              'source':p['sources'][parent],'new':selected,'schedule':'base',
              'seed':266000+int(parent[-2:]),'class':'DENSITY'}
        try:
            make_task(a.out,p,spec)
            all_tasks.append(spec['name'])
        except Exception as exc:
            print('TASK_BLOCKED',spec['name'],repr(exc),file=sys.stderr)
    print('MEGA_FINALIZE_STATUS','READY_TASKS',len(all_tasks),'LEARNING',len(LEARNING),
          'DENSITY',len(all_tasks)-len(LEARNING),'TARGET_DENSITY',len(QUOTAS))


def make_task(out,p,spec):
    name=spec['name'];folder=out/'tasks'/name
    if folder.exists():
        must((folder/'TASK.json').is_file(),'incomplete pre-existing task '+name)
        check_task(out,name)
        print('TASK_ALREADY_SHA_PASS',name);return
    source=spec['source'];base=active_dataset(Path(source['dataset']));midx=read(Path(source['index']))
    new=[]
    for c in spec['new']:
        d=verified_result(out,c);must(d is not None,'uncertified new complete triplet')
        new.append((c,d))
    must(len({ck(xy(c)) for c,d in new})==len(new),'new duplicate anchor')
    patched_trainer=None
    if new:
        original=Path(source['origin_trainer']).read_text()
        pattern='from modal_base_abl_v1 import ('
        must(original.count(pattern)==1,'historical trainer modal import drift '+name)
        patched_trainer=original.replace(pattern,'from n160_modal_loader import (',1)
    folder.mkdir()
    ds=list(base);keys=list(base[0]);ind=list(midx);ifields=list(midx[0])
    for c,d in new:
        add={k:'' for k in keys}
        add.update(Mach=f"{d['Mach']:.10f}",alpha=f"{d['alpha']:.10f}",
                   cr=f"{d['cr']:.17g}",ci=f"{d['ci']:.17g}",
                   mach_split='train',usable_as_training_anchor='True')
        if 'anchor_rank' in add:add['anchor_rank']=str(len(ds)+1)
        ds.append(add)
        fi=out/'classical'/c['id']/'RESULT.json'
        mode=out/'classical'/c['id']/'mode_full.npz'
        addm={k:'' for k in ifields}
        addm.update(Mach=add['Mach'],alpha=add['alpha'],cr=add['cr'],ci=add['ci'],
                    mode_npz=str(mode.resolve()),mode_npz_sha256=sha(mode),
                    source_result=str(fi.resolve()),source_result_sha256=sha(fi),
                    modal_status='NUMERIC_AND_SEED_CONSISTENT',global_master_split='train')
        ind.append(addm)
        for k in addm:
            if k not in ifields:ifields.append(k)
    if new:
        dp=folder/'dataset.csv';ip=folder/'modal_index.csv'
        write(dp,ds,keys);write(ip,ind,ifields)
    else:dp=Path(source['dataset']);ip=Path(source['index'])
    config=load(source['config'])
    config['dataset_file']=str(dp.resolve());config['modal_reference_index']=str(ip.resolve())
    config['n_spectral_anchors']=len(ds);config['n_modal_anchors']=len(ds)
    config['use_spectral_supervision']=True;config['use_modal_supervision']=True
    config['split_policy']['train']=sorted({float(x['Mach']) for x in ds})
    config['split_policy']['validation']=[];config['split_policy']['test']=[]
    config['seed']=spec['seed'];config['experiment']='KH_SUP_MEGA_V1_'+name
    config['output_dir']=str((out/'runs'/name).resolve())
    cp=folder/'config.json';dump(cp,config)
    if new:
        # For all source families regression equivalence is checked in smoke.
        tr=folder/'trainer.py';tr.write_text(patched_trainer)
    else:tr=Path(source['trainer'])
    docs={'name':name,'class':spec['class'],'parent':spec['parent'],'variant':spec['variant'],
          'schedule':spec['schedule'],'seed':spec['seed'],'n_anchors':len(ds),
          'n_added_full':len(new), 'source':source,
          'plan_sha256':sha(out/'PLAN.json'),
          'inputs':{k:{'path':str(v),'sha256':sha(v)} for k,v in
                    {'dataset':dp,'index':ip,'config':cp,'trainer':tr}.items()},
          'full_triplets':[{'id':c['id'],'result_sha256':sha(out/'classical'/c['id']/'RESULT.json'),
                           'modal_sha256':d['mode_npz_sha256']} for c,d in new]}
    dump(folder/'TASK.json',docs)
    print('TASK_PREPARED',name,'ANCHORS',len(ds),'NEW_COMPLETE',len(new))


def check_task(out,name):
    p=check(out)
    f=out/'tasks'/name/'TASK.json'
    must(f.is_file(),'task not finalized '+name)
    d=load(f);must(d['plan_sha256']==sha(out/'PLAN.json'),'task frozen plan SHA mismatch')
    for x in d['inputs'].values():
        must(Path(x['path']).is_file() and sha(x['path'])==x['sha256'],
             'task source changed '+name+' '+x['path'])
    for x in d['full_triplets']:
        a=out/'classical'/x['id']
        must(sha(a/'RESULT.json')==x['result_sha256'] and
             sha(a/'mode_full.npz')==x['modal_sha256'],'task triplet hash drift '+name)
    cfg=load(d['inputs']['config']['path']);ds=active_dataset(Path(d['inputs']['dataset']['path']))
    must(len(ds)==d['n_anchors']==int(cfg['n_modal_anchors'])==int(cfg['n_spectral_anchors']),
         'not fully paired training anchors '+name)
    return d


def runtime(out,task):
    p=check(out);n=module('mega_n160_v5runtime',p['adapter']);hist=n.get_hist()
    source=task['source']
    pkg=hist.setup({'trainer':source['origin_trainer']})
    for v in (str(out/'code'),str(Path(p['n160'])/'code')):
        if v not in sys.path:sys.path.insert(0,v)
    return n,hist,pkg


def smoke(a):
    import torch
    names=[f.name for f in sorted((a.out/'tasks').iterdir()) if (f/'TASK.json').is_file()]
    must(names,'no finalized tasks; run finalize')
    ok=0
    for j,name in enumerate(names):
        t=check_task(a.out,name)
        mark=a.out/'tasks'/name/'SMOKE_PASS.json'
        if mark.exists():
            must(load(mark)['task_sha256']==sha(a.out/'tasks'/name/'TASK.json'),
                 'stale smoke '+name)
            print('SMOKE_ALREADY_VALID',name);ok+=1;continue
        try:
            n,hist,_=runtime(a.out,t)
            src=t['source'];oldmod=hist.get_module(src['trainer'],'mega_old_'+str(j))
            mod=hist.get_module(t['inputs']['trainer']['path'],'mega_new_'+str(j))
            config=load(t['inputs']['config']['path'])
            fr=mod.load_dataset(config)
            model=mod.build_model(config).cpu().eval()
            machs,_=mod.build_training_metadata(fr)
            spectra=mod.load_spectral_targets(fr,machs,model,torch.device('cpu'))
            modes=mod.load_all_modal_targets(config,fr,model,torch.device('cpu'))
            must(set(map(float,spectra))==set(map(float,modes)),'modal/spectral Mach mismatch')
            count=Counter()
            for mach,z in modes.items():
                for al in z['alpha'].reshape(-1).tolist():
                    count[(round(float(mach),6),round(float(al),6))]+=1
            expected={(round(float(z['Mach']),6),round(float(z['alpha']),6))
                      for z in active_dataset(Path(t['inputs']['dataset']['path']))}
            must(set(count)==expected and all(v==128 for v in count.values()),
                 'FULL spectral/modal anchor mismatch')
            # Source old/new modal equivalence on original base anchors, including
            # the previously fixed bug: comparison must pass *source* config, NOT new.
            if t['n_added_full']:
                oldcfg=load(src['config'])
                oldfr=oldmod.load_dataset(oldcfg)
                oldmodel=oldmod.build_model(oldcfg).cpu().eval()
                prev=oldmod.load_all_modal_targets(oldcfg,oldfr,oldmodel,torch.device('cpu'))
                curr=mod.load_all_modal_targets(oldcfg,oldfr,oldmodel,torch.device('cpu'))
                must(set(prev)==set(curr),'legacy modal Mach keys changed')
                for mach,z in prev.items():
                    for k,v in z.items():
                        u=curr[mach][k]
                        if isinstance(v,torch.Tensor):must(torch.equal(v,u),'legacy modal changed '+k)
                        else:must(v==u,'non-tensor modal changed '+k)
            dump(mark,{'task_sha256':sha(a.out/'tasks'/name/'TASK.json'),
                       'n_anchors':t['n_anchors'],'modal_samples':sum(count.values())})
            ok+=1;print('MEGA_SMOKE_PASS',name,'FULL_TRIPLETS',len(expected))
        except Exception as exc:
            print('MEGA_SMOKE_BLOCKED',name,repr(exc),file=sys.stderr)
    print('MEGA_SMOKE_SUMMARY',ok,'/',len(names))


def completed(out,task,phase):
    f=out/('pilot_runs' if phase=='pilot' else 'runs')/task/'COMPLETE_MEGA.json'
    if not f.is_file():return False
    d=load(f);return (d.get('task')==task and d.get('phase')==phase and
                      d.get('task_sha256')==sha(out/'tasks'/task/'TASK.json') and
                      Path(d['checkpoint']).is_file() and sha(d['checkpoint'])==d['checkpoint_sha256'])


def gpu_list(a):
    check(a.out)
    names=check(a.out)['task_index_order']
    idx=[]
    for j,name in enumerate(names):
        if not (a.out/'tasks'/name/'TASK.json').is_file():continue
        t=check_task(a.out,name)
        mark=a.out/'tasks'/name/'SMOKE_PASS.json'
        if not mark.is_file() or load(mark)['task_sha256']!=sha(a.out/'tasks'/name/'TASK.json'):continue
        dest=a.out/('pilot_runs' if a.phase=='pilot' else 'runs')/name
        if dest.exists():continue
        if a.phase=='train' and not completed(a.out,name,'pilot'):continue
        if a.cohort=='learning' and t['class']!='LEARNING':continue
        if a.cohort=='density' and t['class']!='DENSITY':continue
        idx.append(j)
    # Frozen list is useful for manually passing --array, and never changes task identity.
    listing=','.join(str(j) for j in idx)
    print('GPU_ELIGIBLE',a.phase,a.cohort,'COUNT',len(idx),'ARRAY',listing)
    print('TASK_INDEX_ORDER',','.join(names))
    if a.listfile:Path(a.listfile).write_text(listing+'%3\n' if listing else '\n')


def gpu(a):
    must(os.environ.get('SLURM_JOB_ID'),'GPU training must run in Slurm')
    import torch
    must(torch.cuda.is_available(),'CUDA GPU not available')
    names=check(a.out)['task_index_order']
    must(a.index is not None and 0<=a.index<len(names),'invalid GPU task index')
    name=names[a.index];t=check_task(a.out,name)
    mark=a.out/'tasks'/name/'SMOKE_PASS.json'
    must(mark.is_file() and load(mark)['task_sha256']==sha(a.out/'tasks'/name/'TASK.json'),
         'CPU smoke missing or stale '+name)
    if a.phase=='train':must(completed(a.out,name,'pilot'),'pilot incomplete or SHA bad '+name)
    dest=a.out/('pilot_runs' if a.phase=='pilot' else 'runs')/name
    must(not dest.exists(),'refuse overwrite '+str(dest))
    n,hist,pkg=runtime(a.out,t)
    steps=PILOT if a.phase=='pilot' else FULL
    sr,mr,js,jm=SCHEDULES[t['schedule']]
    cmd=[sys.executable,'-B',t['inputs']['trainer']['path'],
         '--config',t['inputs']['config']['path'],'--output-dir',str(dest),
         '--device','cuda','--prefit-steps',str(steps[0]),'--modal-steps',str(steps[1]),
         '--joint-steps',str(steps[2]),'--spectral-lr',sr,'--modal-lr',mr,
         '--joint-spectral-lr',js,'--joint-modal-lr',jm,
         '--n-interior','1024','--n-boundary','96','--print-every',
         '1' if a.phase=='pilot' else '500']
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='10',MKL_NUM_THREADS='10',
             OPENBLAS_NUM_THREADS='1')
    env['PYTHONPATH']=str(a.out/'code')+os.pathsep+str(Path(load(a.out/'PLAN.json')['n160'])/'code')+os.pathsep+env.get('PYTHONPATH','')
    print('GPU_EXEC',name,a.phase,' '.join(cmd),flush=True)
    z=subprocess.run(cmd,cwd=pkg,env=env)
    must(z.returncode==0,'GPU trainer failed '+name+' code '+str(z.returncode))
    best=dest/'best_joint_checkpoint.pt';last=dest/'final_checkpoint.pt'
    must(best.is_file() and last.is_file(),'missing joint checkpoint '+name)
    ck=torch.load(best,map_location='cpu',weights_only=False)
    must(ck.get('stage')=='joint','selected checkpoint not joint stage '+name)
    mod=hist.get_module(t['inputs']['trainer']['path'],'mega_ck_'+name)
    model=mod.build_model(load(t['inputs']['config']['path']))
    model.load_state_dict(ck['model_state_dict'],strict=True)
    dump(dest/'COMPLETE_MEGA.json',{'task':name,'phase':a.phase,
                                  'task_sha256':sha(a.out/'tasks'/name/'TASK.json'),
                                  'checkpoint':str(best),'checkpoint_sha256':sha(best),
                                  'last_checkpoint_sha256':sha(last),'steps':list(steps),
                                  'n_full_anchors':t['n_anchors']})
    print('MEGA_GPU_TRAIN_PASS',name,a.phase,'SHA_PASS',flush=True)


def status(a):
    p=check(a.out);cs=read(a.out/'CANDIDATES.csv')
    by=defaultdict(Counter)
    for c in cs:
        dest=a.out/'classical'/c['id'];r=dest/'RESULT.json'
        stat='COMPLETE' if r.is_file() else 'BLOCKED' if dest.is_dir() else 'UNSTARTED'
        by[c['parent']][stat]+=1
    print('MEGA_STATUS',a.out,'PRIMARY',p['primary'],'RESERVE',p['reserves'])
    for x,n in p['quotas'].items():
        count=by[x];print('CLASSICAL',x,'QUOTA',n,dict(count),'ENOUGH',count['COMPLETE']>=n)
    for f in sorted((a.out/'tasks').iterdir()):
        if not (f/'TASK.json').exists():continue
        t=check_task(a.out,f.name)
        mark=f/'SMOKE_PASS.json';smoke='PASS' if mark.exists() else 'MISSING'
        print('TASK',f.name,t['class'],'ANCHORS',t['n_anchors'],'SMOKE',smoke,
              'PILOT',completed(a.out,f.name,'pilot'),'TRAIN',completed(a.out,f.name,'train'))


def selftest():
    from scipy.spatial import cKDTree
    assert sum(QUOTAS.values())==100 and len(LEARNING)==10
    assert halton(1,2)==.5 and halton(1,3)==1/3
    assert ck((1.12500000001,.099999999))==(1.125,.099999999)
    tree=cKDTree([(1.,.1),(1.2,.2)])
    assert bool(tree.query_ball_point((1.00000001,.10000001),r=REF_TOL,p=float('inf')))
    print('MEGA_SELFTEST_PASS QUOTAS_100 LEARNING_10')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',required=True,choices=['selftest','prepare','classical','rescue-list',
                        'finalize','smoke','gpu-list','gpu','status'])
    parser.add_argument('--n160',type=Path)
    parser.add_argument('--h2',type=Path)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--index',type=int)
    parser.add_argument('--phase',choices=['pilot','train'],default='pilot')
    parser.add_argument('--cohort',choices=['all','learning','density'],default='all')
    parser.add_argument('--listfile')
    a=parser.parse_args()
    if a.stage=='selftest':selftest();return
    must(a.out is not None,'missing --out');a.out=a.out.expanduser().resolve()
    if a.stage=='prepare':
        must(a.n160 is not None and a.h2 is not None,'prepare needs --n160 and --h2')
        a.n160=a.n160.expanduser().resolve();a.h2=a.h2.expanduser().resolve()
        prepare(a)
    elif a.stage=='classical':classical(a)
    elif a.stage=='rescue-list':rescue_list(a)
    elif a.stage=='finalize':finalize(a)
    elif a.stage=='smoke':smoke(a)
    elif a.stage=='gpu-list':gpu_list(a)
    elif a.stage=='gpu':gpu(a)
    else:status(a)

if __name__=='__main__':
    try:main()
    except Exception as e:
        print(type(e).__name__+': '+str(e),file=sys.stderr,flush=True)
        sys.exit(2)

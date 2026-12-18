#!/usr/bin/env python3
"""Generate P2 geometry-only independent coordinate candidates. No training/inference/solve.
Read the two previously audited review archives. Freeze 1000 primary + 200 optional
reserve coordinates per regime. Reserve is NOT an authorized substitution for failures.
"""
import argparse, csv, hashlib, io, json, math, re, tarfile
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np
import scipy
from scipy.spatial import cKDTree
from scipy.stats import qmc

PIN_TRAIN='f4d4e779e9431347f155dd606fce1eca25def1baae30e2d9d10648e98629a6ff'
PIN_TEST='97af18291c93408737d47278815bd81bad9f22e5b746d9919ac5f649d7e2f9f3'
N_PRIMARY=1000; N_RESERVE=200; SEPARATION=1e-3
SEEDS={'subsonic':2026121501,'supersonic':2026121502}

def need(ok,msg):
    if not ok: raise RuntimeError(msg)
def sha(b):return hashlib.sha256(b).hexdigest()
def read_archive(p,h):
    need(sha(p.read_bytes())==h,f'Outer SHA mismatch: {p}')
    with tarfile.open(p) as t:
        d={}
        for m in t:
            if not m.isfile():continue
            k=m.name.split('/',1)[1];need(k not in d,'Duplicate member');d[k]=t.extractfile(m).read()
    ls={}
    for l in d['SHA256SUMS'].decode().splitlines():
        h,k=l.split(maxsplit=1);k=k.lstrip('*').removeprefix('./');need(k not in ls and k in d and sha(d[k])==h,'Bad internal SHA '+k);ls[k]=h
    extras=set(d)-set(ls)-{'SHA256SUMS'};need(all(Path(k).name.startswith('._') for k in extras),'Unexpected extra files')
    return d

def rows(b):return list(csv.DictReader(io.StringIO(b.decode('utf-8-sig'))))
def get(m,suffix):
    hits=[k for k in m if k.endswith(suffix) and not Path(k).name.startswith('._')];need(hits and len({sha(m[k]) for k in hits})==1,'Missing or ambiguous '+suffix);return m[hits[0]]
def write_csv(p,rr):
    need(bool(rr),'Empty '+str(p))
    with p.open('x',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
def dump(p,j):p.write_text(json.dumps(j,indent=2,sort_keys=True,allow_nan=False)+'\n')
def box_sub(r):return tuple(float(r[k]) for k in ('mach_min','mach_max','eta_min','eta_max'))
def box_sup(r):return tuple(float(r[k]) for k in ('mach_min','mach_max','alpha_min','alpha_max'))
def contains(p,b):return b[0]<=p[0]<=b[1] and b[2]<=p[1]<=b[3]
def fmt(v):return format(float(v),'.17g')
def points(rr,key):
    ans={(float(r['Mach']),float(r[key])) for r in rr};need(all(math.isfinite(x) and math.isfinite(y) for x,y in ans),'Nonfinite coordinate');return ans

def main(a):
    tr=read_archive(a.train,PIN_TRAIN);te=read_archive(a.test,PIN_TEST)
    models=[]; atlas={}; src=[]; subtrain=set(); suptrain=set()
    # Exclude every available accepted subsonic anchor snapshot, including ablations,
    # and coordinate-only lists; not only the 9 frozen model configurations.
    for k,b in sorted(tr.items()):
        if k.startswith('source_evidence/subsonic/') and (k.endswith('/ACCEPTED_TRAIN_SNAPSHOT.csv') or re.search(r'/ANCHORS_\d+_SPECTRAL_MODAL_COORDINATES\.csv$',k)):
            rr=rows(b);p=points(rr,'eta');need(len(p)==len(rr),'Duplicate within anchor file '+k)
            subtrain.update(p);src.append(dict(regime='subsonic',kind='TRAIN_COORDINATES',member=k,sha256=sha(b),n_rows=len(rr)))
        if k.startswith('source_evidence/subsonic/') and k.endswith('/ATLAS.json'):
            j=json.loads(b); c=j['campaign'];g={r['chart']:box_sub(r) for r in j['models']};need(len(g)==50,'Unexpected atlas count')
            sig=tuple(sorted((r['chart'],r['sha256'],r['config_sha256']) for r in j['models']))
            if c in atlas:need(atlas[c][0]==g and atlas[c][1]==sig,'Inconsistent copies of '+c)
            else:atlas[c]=(g,sig,k,sha(b))
    cmap={f'N{b}_seed{s}':(base if s==1234 else f'C50_N{b}_SEED{s}_REPRO_V1') for b,base in [(680,'C50_N680_ANCHOR_THRESHOLD_V2'),(720,'C50_N720_SPECTRAL_MODAL_FULL_01'),(800,'C50_N800_ANCHOR_BUDGET_V1')] for s in (1234,2345,3456)}
    need(len(cmap)==9 and all(c in atlas for c in cmap.values()),'Missing canonical campaign')
    subgeoms=[atlas[c][0] for c in cmap.values()];need(all(g==subgeoms[0] for g in subgeoms),'Frozen atlas geometry differs')
    for cfg,c in sorted(cmap.items()):
        g,sig,k,h=atlas[c]
        for chart,ck,ch in sig:models.append(dict(regime='subsonic',configuration=cfg,chart=chart,checkpoint_sha256=ck,config_sha256=ch,registry_member=k,registry_sha256=h))
    for k,b in sorted(tr.items()):
        if k.startswith('supersonic_train_only/') and k.endswith('.csv'):
            rr=rows(b);need(all(r['mach_split']=='train' and r['usable_as_training_anchor'].lower() in {'true','1','yes'} for r in rr),'Not TRAIN '+k);suptrain.update(points(rr,'alpha'));src.append(dict(regime='supersonic',kind='TRAIN_COORDINATES',member=k,sha256=sha(b),n_rows=len(rr)))
    need(sum(r['regime']=='supersonic' for r in src)==51,'Wrong sup TRAIN packet count')
    coord_b=get(tr,'/NEAREST_ANCHOR_RELEASE_V1/ANCHOR_COORDINATES.csv');suptrain.update(points(rows(coord_b),'alpha'))
    src.append(dict(regime='supersonic',kind='TRAIN_COORDINATES_ROUNDED_REGISTRY',member='NEAREST_ANCHOR_RELEASE_V1/ANCHOR_COORDINATES.csv',sha256=sha(coord_b),n_rows=len(rows(coord_b))))
    rb=get(tr,'/NEAREST_ANCHOR_RELEASE_V1/MODEL_REGISTRY.csv');registry=rows(rb);need(len(registry)==51,'Sup registry count')
    supgeom={};
    for r in registry:supgeom.setdefault(r['atlas'],{})[r['parent']]=box_sup(r)
    need(set(supgeom)=={'REFERENCE','SEED_2345','SEED_3456'} and all(g==supgeom['REFERENCE'] for g in supgeom.values()) and len(supgeom['REFERENCE'])==17,'Sup atlas geometry differs')
    # Sup registry includes checkpoint hashes; config hash reconciliation is in P1 receipts, not duplicated here.
    for r in registry:models.append(dict(regime='supersonic',configuration=r['atlas'],chart=r['parent'],checkpoint_sha256=r['checkpoint_sha256'],config_sha256='',registry_member='NEAREST_ANCHOR_RELEASE_V1/MODEL_REGISTRY.csv',registry_sha256=sha(rb)))
    need(len(models)==501,'Frozen models count')
    test={}
    for reg,key in [('subsonic','eta'),('supersonic','alpha')]:
        name='P1_'+reg+'_query_geometry.csv';rr=rows(te[name]);groups=defaultdict(set)
        for r in rr:groups[r['configuration']].add((float(r['Mach']),float(r[key])))
        expected=set(cmap) if reg=='subsonic' else set(supgeom)
        need(set(groups)==expected and all(len(p)==2000 for p in groups.values()),'Old TEST group mismatch')
        test[reg]=set.union(*groups.values());need(len(test[reg])==2000,'Old TEST not common')
        src.append(dict(regime=reg,kind='HISTORICAL_TEST_GEOMETRY',member=name,sha256=sha(te[name]),n_rows=len(rr)))
    # Supersonic support: geometry-only interpolation of dense historical Mach slices.
    # It is a design envelope, not a physical neutral curve or a claim of instability.
    dense=defaultdict(list)
    for m,al in test['supersonic']:dense[m].append(al)
    slices=sorted((m,min(v),max(v),len(v)) for m,v in dense.items() if len(v)>=20)
    need(len(slices)==41 and slices[0][0]==1 and slices[-1][0]==2,'Unexpected dense slice geometry')
    envelope=np.asarray([s[:3] for s in slices]);need(np.all(envelope[:,2]>envelope[:,1]),'Bad envelope')
    a.out.mkdir(parents=True,exist_ok=False)
    write_csv(a.out/'P2_SUPERSONIC_SAMPLING_ENVELOPE.csv',[dict(Mach=fmt(m),alpha_min=fmt(l),alpha_max=fmt(u),n_old_geometry_points=n) for m,l,u,n in slices])
    write_csv(a.out/'P2_FROZEN_MODEL_REGISTRY.csv',models);write_csv(a.out/'P2_EXCLUSION_SOURCES.csv',src)
    stats={};exclusions=[];coords={}
    for reg,train,geom,lo,span in [('subsonic',subtrain,subgeoms[0],np.array([.02,.02]),np.array([.96,.96])),('supersonic',suptrain,supgeom['REFERENCE'],np.array([1.,.04695]),np.array([1.,.31305]))]:
        train_arr=np.asarray(sorted(train));test_arr=np.asarray(sorted(test[reg]));ttr=cKDTree((train_arr-lo)/span);tte=cKDTree((test_arr-lo)/span)
        # Rounded and exact sup coordinates are retained to be conservative. Their
        # count is not interpreted as the number of physical anchors.
        for kind,arr in [('TRAIN',train_arr),('OLD_TEST',test_arr)]:
            for m,z in arr:exclusions.append(dict(regime=reg,kind=kind,Mach=fmt(m),coordinate2=fmt(z),coordinate2_name='eta' if reg=='subsonic' else 'alpha'))
        sampler=qmc.Sobol(d=2,scramble=True,seed=SEEDS[reg]);u=sampler.random_base2(15);p=lo+u*span;dt=ttr.query(u)[0];de=tte.query(u)[0]
        keep=[];reasons=Counter();seen=set()
        for i,(m,z) in enumerate(p):
            if reg=='supersonic':
                low=np.interp(m,envelope[:,0],envelope[:,1]);high=np.interp(m,envelope[:,0],envelope[:,2]);
                if not low<=z<=high:reasons['outside_historical_geometry_envelope']+=1;continue
            cs=[k for k,b in geom.items() if contains((m,z),b)]
            if not cs:reasons['outside_frozen_chart_coverage']+=1;continue
            if dt[i]<=SEPARATION or de[i]<=SEPARATION:reasons['near_known_train_or_test']+=1;continue
            key=(fmt(m),fmt(z));need(key not in seen,'New duplicate');seen.add(key)
            al=z*math.sqrt(1-m*m) if reg=='subsonic' else z;eta=z if reg=='subsonic' else None;n=len(keep)+1
            keep.append(dict(target_id=f'P2_{"SUB" if reg=="subsonic" else "SUP"}_{n:04d}',role='PRIMARY' if n<=N_PRIMARY else 'RESERVE_NOT_AUTHORIZED',sobol_index=i,Mach=fmt(m),alpha=fmt(al),eta=fmt(eta) if eta is not None else '',nearest_known_train_distance_normalized=fmt(dt[i]),nearest_old_test_distance_normalized=fmt(de[i]),n_eligible_charts=len(cs)))
            if n==N_PRIMARY+N_RESERVE:break
        need(len(keep)==N_PRIMARY+N_RESERVE,'Insufficient accepted samples');primary=keep[:N_PRIMARY];reserve=keep[N_PRIMARY:];coords[reg]=primary
        write_csv(a.out/f'P2_{reg.upper()}_PRIMARY_1000.csv',primary);write_csv(a.out/f'P2_{reg.upper()}_RESERVE_200.csv',reserve)
        xy=np.array([(float(r['Mach']),float(r['eta'] if reg=='subsonic' else r['alpha'])) for r in keep]);xu=(xy-lo)/span
        need(np.all(ttr.query(xu)[0]>SEPARATION) and np.all(tte.query(xu)[0]>SEPARATION),'Postserialization separation fail')
        md=cKDTree(xu).query(xu,k=2)[0][:,1].min();need(md>0,'Duplicate new points')
        pr=xy[:N_PRIMARY];covered={k for k,b in geom.items() if any(contains(v,b) for v in pr)}
        stats[reg]=dict(primary=N_PRIMARY,reserve_not_authorized=N_RESERVE,known_train_coordinate_tuples=len(train),old_test_coordinates=len(test[reg]),min_primary_train_distance_normalized=min(float(r['nearest_known_train_distance_normalized']) for r in primary),min_primary_old_test_distance_normalized=min(float(r['nearest_old_test_distance_normalized']) for r in primary),min_primary_reserve_pairwise_normalized=float(md),charts_geometrically_sampled=len(covered),total_charts=len(geom),rejections_before_filling=reasons,domain_min=lo.tolist(),domain_scales=span.tolist(),coordinate_names=['Mach','eta' if reg=='subsonic' else 'alpha'])
    write_csv(a.out/'P2_KNOWN_EXCLUSION_COORDINATES.csv',exclusions)
    dump(a.out/'P2_COORDINATE_FREEZE.json',dict(status='COORDINATES_FROZEN_PENDING_FULL_DEVELOPMENT_EXCLUSION_AND_REFERENCE_PROTOCOL',n_primary_total=2000,n_reserve_total=400,reserve_authorized=False,model_count=501,source_archives={'train':PIN_TRAIN,'old_test':PIN_TEST},sobol_seeds=SEEDS,scipy=scipy.__version__,numpy=np.__version__,minimum_normalized_distance_to_known_train_and_old_test=SEPARATION,design='Scrambled Sobol, uniform in native parameter plane conditional on geometric support and exclusion; supersonic support is piecewise-linear envelope of 41 dense historical TEST coordinate slices intersected with frozen chart boxes. No eigenvalue labels or success rates used in sampling.',limitations=['Historical development data outside the supplied TRAIN snapshots and TEST geometry have not yet been exhaustively checked. Verify validation/development/labelled preliminary coordinates before authorizing any reference solve.','Unlabelled physics collocations are not classical supervised TRAIN anchors; independence claim concerns new labelled evaluation coordinates and no adaptive model development.','The supersonic envelope does not prove instability or branch identity. Every reference failure must be retained and reported; reserve is optional and separately identified, not a silent replacement.','No PINN predictions or EVAL labels used to construct the coordinate set. Reference generation must use classical continuation/branch tracking independent of neural predictions.'],scientific_solver_calls=0,neural_inferences=0,slurm_jobs=0,reference_generation_authorized=False,stats=stats))
    print(json.dumps(stats,indent=2))
    with (a.out/'SHA256SUMS').open('x') as f:
        for p in sorted(a.out.iterdir()):
            if p.name!='SHA256SUMS':f.write(f'{sha(p.read_bytes())}  {p.name}\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--train',type=Path,required=True);p.add_argument('--test',type=Path,required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())

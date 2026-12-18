#!/usr/bin/env python3
"""Read-only P1 candidate analysis from the two review archives. No shooting or model execution."""
import argparse, csv, hashlib, io, json, math, statistics, tarfile
from collections import defaultdict, Counter
from pathlib import Path

def require(c, msg):
    if not c: raise RuntimeError(msg)
def sha(b): return hashlib.sha256(b).hexdigest()
def load(p, expected):
    require(sha(p.read_bytes())==expected, 'Archive SHA mismatch: '+str(p))
    with tarfile.open(p) as t:
        members={}
        for m in t:
            if not m.isfile(): continue
            k=m.name.split('/',1)[1]
            require(k not in members,'Duplicate archive member '+k)
            members[k]=t.extractfile(m).read()
    listed={}
    for l in members['SHA256SUMS'].decode().splitlines():
        h,k=l.split(maxsplit=1); k=k.lstrip('*').removeprefix('./')
        require(k not in listed and k in members and sha(members[k])==h,'Bad manifest: '+k);listed[k]=h
    extras=set(members)-set(listed)-{'SHA256SUMS'}
    require(all(Path(k).name.startswith('._') for k in extras),'Unexpected unlisted files: '+str(extras))
    return members,len(listed),sorted(extras)
def rows(b): return list(csv.DictReader(io.StringIO(b.decode('utf-8-sig'))))
def write(p,rr):
    require(bool(rr),'Empty output '+str(p))
    with p.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
def jwrite(p,x): p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def get(m,s):
    hits=[k for k in m if k.endswith(s) and not Path(k).name.startswith('._')]
    require(hits,'Missing '+s)
    require(len({sha(m[k]) for k in hits})==1,'Ambiguous '+s)
    return m[hits[0]]
def truth(x):return str(x).lower() in {'true','1','yes'}
def d2(x,y,s): return sum(((a-b)/c)**2 for a,b,c in zip(x,y,s))
def eligible(x,b):return all(b[2*i]-5e-10<=x[i]<=b[2*i+1]+5e-10 for i in range(2))
def center(x,b):return sum(((x[i]-(b[2*i]+b[2*i+1])/2)/(b[2*i+1]-b[2*i]))**2 for i in range(2))
def area(b):return (b[1]-b[0])*(b[3]-b[2])
def interp(x,pts,s):
    dd=sorted((d2(x,(a[1],a[2]),s),a[0],a) for a in pts)
    nearest=dd[0][2]; cr,ci=nearest[3:5]
    if dd[0][0]<1e-20: return nearest[0],cr,ci,cr,ci
    ww=[max(d,1e-18)**-2 for d,_,_ in dd]; z=math.fsum(ww)
    return nearest[0],cr,ci,math.fsum(w*a[3] for w,(_,_,a) in zip(ww,dd))/z,math.fsum(w*a[4] for w,(_,_,a) in zip(ww,dd))/z

def main(a):
    m,n,extra=load(a.train,'f4d4e779e9431347f155dd606fce1eca25def1baae30e2d9d10648e98629a6ff')
    # Pin both exact review archives.
    old_hash='97af18291c93408737d47278815bd81bad9f22e5b746d9919ac5f649d7e2f9f3'; q,n0,extra0=load(a.review,old_hash)
    require(json.loads(q['STATUS.json'])['subsonic_canonical']==json.loads(q['STATUS.json'])['supersonic_canonical']=='PASS','Prior canonical audit not PASS')
    out=a.out;out.mkdir(parents=False,exist_ok=False)
    cm=rows(m['SUBSONIC_CONFIG_LINKS.csv']); ac={}; scales={}; geoms={}
    for l in cm:
        require(l['status']=='EXACT_SHA_FOUND','Config link not exact')
        b=m['source_evidence/'+l['matched_path']];require(sha(b)==l['config_sha256'],'Config SHA mismatch')
        aa=json.loads(m['source_evidence/'+l['atlas']]); campaign=aa['campaign']; item=aa['models'][int(l['entry'])]; require(item['chart']==l['chart'] and item['config_sha256']==l['config_sha256'],'Atlas link mismatch')
        cfg=json.loads(b);p=cfg['primary'];chart=l['chart']; s=(float(p['ci_idw_mach_scale']),float(p['ci_idw_eta_scale']));require(min(s)>0 and float(p['ci_idw_power'])==4,'Unexpected IDW settings')
        box=tuple(float(item[k]) for k in ('mach_min','mach_max','eta_min','eta_max'))
        for tab,val in [(ac,l['config_sha256']),(scales,s),(geoms,box)]:
            prev=tab.setdefault(campaign,{}).setdefault(chart,val);require(prev==val,'Conflicting atlas copies')
    basenames={680:'C50_N680_ANCHOR_THRESHOLD_V2',720:'C50_N720_SPECTRAL_MODAL_FULL_01',800:'C50_N800_ANCHOR_BUDGET_V1'}
    snapshots={}; sub_anchors={}; sub_audit=[]
    for budget in (680,720,800):
        camps=[basenames[budget],f'C50_N{budget}_SEED2345_REPRO_V1',f'C50_N{budget}_SEED3456_REPRO_V1']
        for camp in camps:
            if camp==basenames[720]:continue
            b=get(m,'/runs/'+camp+'/ACCEPTED_TRAIN_SNAPSHOT.csv');rr=rows(b)
            require(len(rr)==budget and len({r['anchor_id'] for r in rr})==budget,'Bad snapshot count')
            sig=sorted(tuple(r[k] for k in ('anchor_id','Mach','eta','alpha','ci','json_sha256','npz_sha256','eligible_charts')) for r in rr)
            snapshots[camp]=(sig,rr,sha(b))
        c=camps[1]; sig,rr,_=snapshots[c]
        require(all(snapshots[x][0]==sig for x in camps if x in snapshots),'TRAIN snapshots differ within budget')
        require(all(geoms[x]==geoms[c] and scales[x]==scales[c] for x in camps),'Chart geometry or IDW scales differ within budget')
        local=defaultdict(list)
        for r in rr:
            M,eta,alpha,ci=map(float,(r['Mach'],r['eta'],r['alpha'],r['ci']))
            require(all(map(math.isfinite,(M,eta,alpha,ci))) and ci>0 and abs(alpha-eta*math.sqrt(1-M*M))<1e-10,'Invalid sub TRAIN value')
            cs=r['eligible_charts'].split(';');require(set(cs)=={k for k,v in geoms[c].items() if eligible((M,eta),v)},'Sub chart membership mismatch')
            for k in cs:local[k].append((r['anchor_id'],M,eta,0.,ci))
        require(len(local)==50,'Missing chart anchors')
        if budget==720:
            ref={(r['anchor_id'],k):float(r['ci']) for r in rr for k in r['eligible_charts'].split(';')}
            met=[r for k,b in m.items() if '/runs/C50_N720_SPECTRAL_MODAL_FULL_01/' in k and k.endswith('/TRAIN_METRICS.csv') for r in rows(b)]
            require(len(met)==len(ref)==864 and {(r['anchor_id'],r['chart']):float(r['ci_ref']) for r in met}==ref,'Canonical N720 TRAIN metrics differ')
            coords=get(m,'/N720/seed_3456/data/ANCHORS_720_SPECTRAL_MODAL_COORDINATES.csv')
            require(sha(coords)=='f457bbceba8f908a4676d365423db3e82aee89d18c9cad93efd4ff742b32b787','Canonical coordinate SHA differs')
            require({r['anchor_id']:(r['Mach'],r['eta'],r['alpha'],r['eligible_charts']) for r in rows(coords)}=={r['anchor_id']:(r['Mach'],r['eta'],r['alpha'],r['eligible_charts']) for r in rr},'N720 coordinate snapshot mismatch')
        sub_anchors[budget]=(local,geoms[c],scales[c],[(float(r['Mach']),float(r['eta'])) for r in rr])
        sub_audit.append(dict(budget=budget,unique_anchors=len(rr),local_assignments=sum(map(len,local.values())),same_spectral_snapshot_across_realizations=True,canonical_train_metrics_crosscheck=864 if budget==720 else 0))
    sr=rows(get(m,'/NEAREST_ANCHOR_RELEASE_V1/PROVENANCE/ANCHOR_SOURCES.csv')); reg=rows(get(m,'/NEAREST_ANCHOR_RELEASE_V1/MODEL_REGISTRY.csv')); coords=rows(get(m,'/NEAREST_ANCHOR_RELEASE_V1/ANCHOR_COORDINATES.csv')); rel=json.loads(get(m,'/NEAREST_ANCHOR_RELEASE_V1/RELEASE_MANIFEST.json'))
    require(sha(get(m,'/NEAREST_ANCHOR_RELEASE_V1/PROVENANCE/ANCHOR_SOURCES.csv'))==rel['outputs']['PROVENANCE/ANCHOR_SOURCES.csv'],'Sup registry hash differs')
    require(sha(get(m,'/NEAREST_ANCHOR_RELEASE_V1/MODEL_REGISTRY.csv'))==rel['registry_sha256'],'Sup model registry hash differs')
    require(sha(get(m,'/NEAREST_ANCHOR_RELEASE_V1/ANCHOR_COORDINATES.csv'))==rel['outputs']['ANCHOR_COORDINATES.csv'],'Sup coordinate hash differs')
    ss=tuple(rel['distance_scales']); crds=defaultdict(list)
    for r in coords: crds[r['parent']].append((float(r['Mach']),float(r['alpha'])))
    srmap={(r['atlas'],r['parent']):r for r in sr}; regmap={(r['atlas'],r['parent']):r for r in reg}; links={(r['atlas'],r['parent']):r for r in rows(m['SUPERSONIC_TRAIN_LINKS.csv'])}; require(len(srmap)==len(regmap)==len(links)==51 and srmap.keys()==regmap.keys()==links.keys(),'Sup registry keys differ')
    sup={}; boxes={}; maxdelta=0.; negatives=0
    for k,r in srmap.items():
        aa,chart=k;ll=links[k];rr=rows(m[f'supersonic_train_only/{aa}/{chart}.csv']);require(ll['expected_sha256']==r['dataset_sha256'] and len(rr)==int(r['n_anchors'])==int(regmap[k]['n_spectral_anchors'])==int(regmap[k]['n_modal_anchors']),'Sup count or source SHA differs')
        pts=[]; seen=set()
        for v in rr:
            require(v['mach_split']=='train' and truth(v['usable_as_training_anchor']),'Non-TRAIN row')
            M,al,cr,ci=map(float,(v['Mach'],v['alpha'],v['cr'],v['ci']));require(all(map(math.isfinite,(M,al,cr,ci))) and ci>0,'Invalid sup label')
            ds=[max(abs(M-x),abs(al-y)) for x,y in crds[chart]];i=min(range(len(ds)),key=ds.__getitem__);require(ds[i]<=5e-10+1e-15 and i not in seen,'Sup coordinate matching mismatch');seen.add(i);maxdelta=max(maxdelta,ds[i]);negatives+=cr<0
            pts.append((f'{M:.17g}/{al:.17g}',M,al,cr,ci))
        require(len(seen)==len(crds[chart]),'Nonbijective sup coords')
        sup[k]=sorted(pts);boxes[k]=tuple(float(regmap[k][k0]) for k0 in ('mach_min','mach_max','alpha_min','alpha_max'))
    charts=sorted(crds); require(all(sup['REFERENCE',k]==sup[a,k] and boxes['REFERENCE',k]==boxes[a,k] for a in ('SEED_2345','SEED_3456') for k in charts),'Sup TRAIN spectral tuples differ')
    # Freeze raw candidate initializations before loading/scoring evaluation labels.
    allplans=[]; counts={}; routes=0; minsep={}
    for regime in ('subsonic','supersonic'):
        qr=rows(q[f'P1_{regime}_query_geometry.csv']); g=defaultdict(list)
        for r in qr:g[r['configuration']].append(r)
        require(len(g)==(9 if regime=='subsonic' else 3) and all(len(v)==2000 for v in g.values()),'Query populations differ')
        for config,rr in sorted(g.items()):
            budget=int(config.split('_')[0][1:]) if regime=='subsonic' else 0
            if regime=='subsonic':loc,geom,scale,traincoords=sub_anchors[budget]
            else:loc={k:sup[config,k] for k in charts};geom={k:boxes[config,k] for k in charts};scale={k:ss for k in charts};traincoords=list({(p[1],p[2]) for v in loc.values() for p in v})
            # Comparison with TRAIN coordinates uses only query geometry, not evaluation labels.
            sep=min(min(math.hypot(float(r['Mach'])-x,float(r['eta'] if regime=='subsonic' else r['alpha'])-y) for x,y in traincoords) for r in rr)
            require(sep>5e-10,'TRAIN/EVAL coordinate overlap');minsep[config]=sep
            for r in rr:
                x=(float(r['Mach']),float(r['eta'] if regime=='subsonic' else r['alpha'])); c=r['chart']; el=[k for k,b in geom.items() if eligible(x,b)]
                require(el,'Uncovered query')
                if regime=='subsonic':chosen=min(el,key=lambda k:(area(geom[k]),center(x,geom[k]),k))
                else:chosen=min(el,key=lambda k:(min(d2(x,p,ss) for p in crds[k]),center(x,geom[k]),k))
                require(chosen==c,f'Router mismatch {regime}/{config}/{r["test_id"]}: {chosen} != {c}');routes+=1
                aid,ncr,nci,icr,ici=interp(x,loc[c],scale[c]);require(ici>0 and nci>0,'Invalid candidate growth rate')
                for method,cr,ci in [('nearest_anchor',ncr,nci),('idw',icr,ici)]:
                    allplans.append(dict(regime=regime,configuration=config,test_id=r['test_id'],chart=c,Mach=r['Mach'],alpha=r['alpha'],eta=r['eta'],method=method,nearest_anchor_id=aid,cr_init=format(cr,'.17g'),ci_init=format(ci,'.17g')))
    write(out/'P1_CANDIDATE_RAW_INITIALIZATIONS.csv',allplans); planhash=sha((out/'P1_CANDIDATE_RAW_INITIALIZATIONS.csv').read_bytes())
    # Dedup only raw inputs; solver settings/projection have not been independently reconciled.
    for regime in ('subsonic','supersonic'):
        p=[r for r in allplans if r['regime']==regime];counts[regime]={'logical_rows':len(p),'unique_raw_inputs':len({tuple(r[k] for k in ('Mach','alpha','cr_init','ci_init')) for r in p}),'unique_raw_inputs_by_method':{m:len({tuple(r[k] for k in ('Mach','alpha','cr_init','ci_init')) for r in p if r['method']==m}) for m in ('nearest_anchor','idw')}}
    status=dict(status='CANDIDATE_ONLY_NOT_AUTHORIZED_FOR_SHOOTING',review_archive_sha256=old_hash,train_archive_sha256=sha(a.train.read_bytes()),verified_internal_files=[n0,n],unlisted_appledouble=extra0+extra,subsonic=sub_audit,supersonic=dict(n_packets=51,local_assignments_per_atlas=358,identical_train_spectral_tuples=True,max_coordinate_rounding_delta=maxdelta,negative_cr_train_rows_all_realizations=negatives),routes_reproduced=routes,min_train_eval_distance=minsep,plan_sha256=planhash,counts=counts,solver_calls=0,slurm_jobs=0,notes=['Raw candidates only, no projection onto solver bounds.', 'Distance tie broken by anchor ID in subsonic and exact coordinate key in supersonic; no EVAL labels used to construct initializations.','Subsonic IDW scales from exact atlas-linked configs; supersonic scales from frozen router manifest.','Supersonic original dataset content hashes were checked by Mac evidence collector; archive contains extracted TRAIN rows only.','102 pipeline/configuration lookup issues unresolved; production replay requires further verification.'])
    jwrite(out/'P1_CANDIDATE_FREEZE.json',status)
    # Only now read EVAL labels for spectral-only diagnostic.
    metrics={}
    for regime in ('subsonic','supersonic'):
        for r in rows(q[f'{regime}_normalized_metrics.csv']):
            if r['method']=='direct':metrics[regime,r['configuration'],r['test_id']]=r
    summaries=[]; groups=defaultdict(list)
    def errors(regime,r,cr,ci):
        e=abs(ci-float(r['ci_ref']));er=e/max(abs(float(r['ci_ref'])),.05);w=e*float(r['alpha']);ec=abs(cr-float(r['cr_ref'])) if regime=='supersonic' else 0.;erc=ec/max(abs(float(r['cr_ref'])),.05) if regime=='supersonic' else 0.
        return e,er,w,ec,erc,e<=.01 and er<=.10 and w<=.002 and ec<=.01 and erc<=.10
    for p in allplans:
        k=(p['regime'],p['configuration'],p['test_id']);r=metrics[k]
        require(all(p[f]==r[f] for f in ('chart','Mach','alpha','eta')),'Scoring coordinate mismatch')
        groups[p['regime'],p['configuration'],p['method']].append(errors(p['regime'],r,float(p['cr_init']),float(p['ci_init'])))
    for (regime,config,_),r in metrics.items():groups[regime,config,'direct_pinn'].append(errors(regime,r,float(r['cr_pred']) if regime=='supersonic' else 0.,float(r['ci_pred'])))
    for (regime,config,method),v in sorted(groups.items()):
        summaries.append(dict(regime=regime,configuration=config,method=method,n=len(v),spectral_pass=sum(x[5] for x in v),spectral_rate=100*sum(x[5] for x in v)/len(v),median_ci_abs=statistics.median(x[0] for x in v),median_cr_abs=statistics.median(x[3] for x in v) if regime=='supersonic' else ''))
    write(out/'P1_CANDIDATE_SPECTRAL_DIAGNOSTICS.csv',summaries)
    for regime in ('subsonic','supersonic'):
        for method in ('nearest_anchor','idw','direct_pinn'):
            v=[x for (reg,_,met),vv in groups.items() if reg==regime and met==method for x in vv];print(regime,method,len(v),sum(x[5] for x in v),100*sum(x[5] for x in v)/len(v),statistics.median(x[0] for x in v))
    print(json.dumps(status,indent=2))
    with (out/'SHA256SUMS').open('x') as f:
        for p in sorted(out.iterdir()):
            if p.name!='SHA256SUMS':f.write(f'{sha(p.read_bytes())}  {p.name}\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--train',type=Path,required=True);p.add_argument('--review',type=Path,required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())

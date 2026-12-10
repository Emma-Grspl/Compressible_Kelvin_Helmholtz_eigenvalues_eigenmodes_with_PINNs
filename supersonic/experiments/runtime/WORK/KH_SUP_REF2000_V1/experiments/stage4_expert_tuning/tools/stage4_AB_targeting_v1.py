#!/usr/bin/env python3
"""Read-only analysis for stage 4 supersonic KH spectral failures.

Inputs are SHA-frozen stage-3 atlas and the existing 114-point diagnostic.
Never selects a chart for an atlas prediction by using REF2000 errors.
Candidate anchors are *unqualified*, off-REF2000 proposals only.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from collections import defaultdict, Counter

EXPECTED_MANIFEST_SHA = '8c063b25f6f668b46dbffa0e93722e2f84c3f40d7dcf0e8ada6d978a2a8441e4'
CHARTS = ('C00','C01','C02','C10','C11','C12','C20','C21','C22','C30','C31','C32','C40','C41')

def require(c, m):
    if not c:
        raise RuntimeError('[STOP] ' + m)

def readj(p):
    with Path(p).open(encoding='utf-8') as f:return json.load(f)

def rows(p):
    with Path(p).open(newline='', encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20), b''):h.update(b)
    return h.hexdigest()

def key(m,a):return round(float(m),9),round(float(a),9)

def fmt(m,a):return (f'{m:.8f}',f'{a:.9f}')

def inside(m,a,b):
    return (float(b['mach_min'])-1e-9 <= m <= float(b['mach_max'])+1e-9 and
            float(b['alpha_min'])-1e-9 <= a <= float(b['alpha_max'])+1e-9)

def writecsv(p,data,cols):
    with p.open('x',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=cols,extrasaction='ignore');w.writeheader();w.writerows(data)

def dump(p,x):
    with p.open('x',encoding='utf-8') as f:json.dump(x,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')

def mag(x):return float(x['best_joint_pct'])

def branch_flag(r):
    s=str(r['source'])
    return 'V3' in s or 'UNCONFIRMED' in s or 'REVIEW' in s

def region(r):
    m=float(r['Mach'])
    return 'S4_A_LOW_M' if m<=1.15+1e-9 else ('S4_B_HIGH_M' if m>=1.85-1e-9 else 'MID_M')

def target_clusters(hard,reference):
    # REF2000 coordinate indices along each fixed Mach plane; contiguous failures share successive alpha indices.
    rank={}
    planes=defaultdict(list)
    for r in reference:planes[round(float(r['Mach']),9)].append(r)
    for m,rs in planes.items():
        rs.sort(key=lambda r:float(r['alpha']))
        for k,r in enumerate(rs):rank[int(r['target_id'])]=k
    groups=defaultdict(list)
    for r in hard:
        require(int(r['target_id']) in rank,'Missing target ID in REF2000')
        groups[round(float(r['Mach']),9)].append(r)
    clusters=[]
    for m,rs in sorted(groups.items()):
        rs.sort(key=lambda r:rank[int(r['target_id'])]);curr=[];last=-5
        for r in rs:
            ix=rank[int(r['target_id'])]
            if curr and ix!=last+1:
                clusters.append(make_cluster(curr))
                curr=[]
            curr.append(r);last=ix
        if curr:clusters.append(make_cluster(curr))
    clusters.sort(key=lambda c:(c['region'], -c['max_joint_pct'],float(c['Mach'])))
    return clusters

def make_cluster(rr):
    return {'region':region(rr[0]),'Mach':float(rr[0]['Mach']),
            'alpha_min':min(float(x['alpha']) for x in rr),
            'alpha_max':max(float(x['alpha']) for x in rr),
            'n_targets':len(rr),'target_ids':';'.join(x['target_id'] for x in rr),
            'max_joint_pct':max(mag(x) for x in rr),
            'max_cr_pct':max(float(x['best_cr_pct']) for x in rr),
            'max_ci_pct':max(float(x['best_ci_pct']) for x in rr),
            'n_branch_review':sum(branch_flag(x) for x in rr),
            'experts':';'.join(sorted({c for x in rr for c in x['available_experts'].split(';') if c}))}

def pick_cores(eligible,quota):
    require(len(eligible)>=quota,'Insufficient eligible candidates for pilot quota')
    # Deterministic weighted coverage of hard-point locations in scaled (Mach,alpha).
    # The target errors choose *where to investigate*, never provide labels for training.
    mach=[float(r['Mach']) for r in eligible]
    alpha=[float(r['alpha']) for r in eligible]
    dm=max(.07,max(mach)-min(mach))
    da=max(.04,max(alpha)-min(alpha))
    coords=[(float(r['Mach'])/dm,float(r['alpha'])/da) for r in eligible]
    def d2(i,j):return (coords[i][0]-coords[j][0])**2+(coords[i][1]-coords[j][1])**2
    chosen=[]
    for _ in range(quota):
        best=None;bestscore=-1.0
        for i,r in enumerate(eligible):
            if i in chosen:continue
            # Prefer failure-dense neighborhoods, penalizing neighborhoods already represented.
            benefit=0.
            for j,t in enumerate(eligible):
                local=math.exp(-d2(i,j)/(2*.18*.18))
                existing=max((math.exp(-d2(k,j)/(2*.18*.18)) for k in chosen),default=0.)
                benefit+=max(0.,local-existing)
            benefit*=1.0+min(float(r['best_joint_pct']),45.)/450.
            if benefit>bestscore+1e-12 or (abs(benefit-bestscore)<1e-12 and (best is None or int(r['target_id'])<int(eligible[best]['target_id']))):
                best=i;bestscore=benefit
        chosen.append(best)
    return [eligible[k] for k in chosen]

def shifted(r,geometry,occupied,selected_keys):
    m0=float(r['Mach']);a0=float(r['alpha'])
    charts=[c for c in r['available_experts'].split(';') if c in geometry]
    require(charts,'No available experts')
    sign_m=1 if m0<1.98 else -1
    offsets_m=(.00625,-.00625,.004375,-.004375)
    offsets_a=(.00071,-.00071,.00117,-.00117,.00031)
    for dm in offsets_m:
        for da in offsets_a:
            m=round(m0+dm*sign_m,8);a=round(a0+da,9)
            k=key(m,a)
            if k in occupied or k in selected_keys:continue
            fits=[c for c in charts if inside(m,a,geometry[c])]
            if not fits:continue
            return m,a,';'.join(fits)
    raise RuntimeError('[STOP] Cannot place safe off-grid proposal near '+str(r['target_id']))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--frozen',type=Path,required=True)
    p.add_argument('--failure-map',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--low-quota',type=int,default=8)
    p.add_argument('--high-quota',type=int,default=6)
    args=p.parse_args()
    frozen=args.frozen.resolve();failure=args.failure_map.resolve();out=args.out.resolve()
    require(args.low_quota>0 and args.high_quota>0,'Positive quotas required')
    require(out.parent.is_dir(),'Create stage4 output parent first')
    require(not out.exists(),'Output exists: '+str(out))
    require(frozen not in out.parents and out!=frozen,'Refusing to write into frozen source')
    marker=readj(frozen/'FROZEN_OK.json')
    require(marker.get('complete') is True,'Frozen stage3 marker incomplete')
    require(marker.get('manifest_sha256')==EXPECTED_MANIFEST_SHA,'Unexpected stage3 manifest identity')
    require(sha(frozen/'FILE_MANIFEST.json')==EXPECTED_MANIFEST_SHA,'Stage3 manifest SHA mismatch')
    fail_summary=readj(failure/'00_SUMMARY.json')
    require(fail_summary['n_no_expert_passes']==114 and fail_summary['n_all_pass']==1731 and fail_summary['n_routing_sensitive']==144,'Failure audit counts do not match stage3')
    hard=rows(failure/'01_NO_EXPERT_PASSES.csv');routing=rows(failure/'02_ROUTING_SENSITIVE.csv')
    refpath=frozen/'upstream_frozen_B/reference/01_ALL_2000_NUMERIC_CANDIDATES.csv'
    reference=rows(refpath);require(len(reference)==2000,'REF2000 count invalid')
    refbyid={int(r['target_id']):r for r in reference}
    require(len(refbyid)==2000,'REF2000 IDs duplicated')
    idx=rows(frozen/'experiment/payload/assets/MODAL_REFERENCE_INDEX_85.csv')
    require(len(idx)==85,'Stage3 anchors not 85')
    occupied={key(r['Mach'],r['alpha']) for r in reference}|{key(r['Mach'],r['alpha']) for r in idx}
    geometry={c:readj(frozen/f'experiment/payload/configs/{c}.json') for c in CHARTS}
    require(len(hard)==114 and len(routing)==144,'Hard/routing file row counts mismatch')
    require(len({int(r['target_id']) for r in hard})==114,'Duplicate hard targets')
    for r in hard:
        t=refbyid.get(int(r['target_id']))
        require(t is not None,'Hard point missing from REF2000')
        require(abs(float(t['Mach'])-float(r['Mach']))<1e-8 and abs(float(t['alpha'])-float(r['alpha']))<1e-8,'Hard point coordinate differs from REF2000')
        require(abs(float(r['best_joint_pct'])-max(float(r['best_cr_pct']),float(r['best_ci_pct'])))<1e-6,'Joint score inconsistent')
    counts=Counter(region(r) for r in hard)
    require(counts=={'S4_A_LOW_M':81,'S4_B_HIGH_M':33},'Failure regions changed: '+repr(counts))
    review=[r for r in hard if branch_flag(r)]
    require(len(review)==9 and all(region(r)=='S4_A_LOW_M' for r in review),'Unexpected branch flags')
    verified=[r for r in hard if not branch_flag(r)]
    cl=target_clusters(hard,reference)
    byplane=[]
    for m in sorted({round(float(r['Mach']),9) for r in hard}):
        group=[r for r in hard if abs(float(r['Mach'])-m)<1e-9]
        byplane.append({'region':region(group[0]),'Mach':m,'n_hard':len(group),
            'n_unconfirmed':sum(branch_flag(r) for r in group),
            'max_cr_pct':max(float(r['best_cr_pct']) for r in group),
            'max_ci_pct':max(float(r['best_ci_pct']) for r in group),
            'alpha_min':min(float(r['alpha']) for r in group),
            'alpha_max':max(float(r['alpha']) for r in group),
            'n_clusters':sum(abs(float(z['Mach'])-m)<1e-9 for z in cl)})
    proposals=[];chosen_keys=set()
    for reg,q in (('S4_A_LOW_M',args.low_quota),('S4_B_HIGH_M',args.high_quota)):
        elig=[r for r in verified if region(r)==reg]
        elig.sort(key=lambda r:int(r['target_id']))
        cores=pick_cores(elig,q)
        for r in cores:
            m,a,charts=shifted(r,geometry,occupied,chosen_keys)
            chosen_keys.add(key(m,a))
            proposals.append({'proposal_id':f'{reg}_P{sum(x["region"]==reg for x in proposals)+1:02d}',
                'region':reg,'Mach':fmt(m,a)[0],'alpha':fmt(m,a)[1],
                'near_failure_target_id':r['target_id'],
                'near_failure_Mach':r['Mach'],'near_failure_alpha':r['alpha'],
                'near_failure_joint_pct':r['best_joint_pct'],
                'eligible_charts':charts,'source_of_nearby_failure':r['source'],
                'classification':'PROPOSED_UNQUALIFIED_NO_TRAINING',
                'provenance':'off_REF2000, chosen from spatial distribution of V2 diagnostic errors; NEVER reference spectral/modal labels'})
    require(len(proposals)==args.low_quota+args.high_quota,'Proposal count mismatch')
    expertcounts=defaultdict(lambda:{'hard_available':0,'hard_only':0,'review_hard_available':0})
    for r in hard:
        chartlist=r['available_experts'].split(';')
        for c in chartlist:
            expertcounts[c]['hard_available']+=1
            if len(chartlist)==1:expertcounts[c]['hard_only']+=1
            if branch_flag(r):expertcounts[c]['review_hard_available']+=1
    experts=[{'chart':c,**expertcounts[c]} for c in CHARTS]
    record={'experiment':'stage4_expert_tuning','stage':'S4-A/B pretraining targeting','source_stage3_manifest_sha256':EXPECTED_MANIFEST_SHA,
        'source_ref2000_sha256':sha(refpath),'source_failure_summary_sha256':sha(failure/'00_SUMMARY.json'),
        'n_hard':114,'n_low':81,'n_high':33,'n_mid':0,'n_branch_unconfirmed':9,'n_other_hard':105,
        'n_off_grid_proposals':len(proposals),'n_low_proposals':args.low_quota,'n_high_proposals':args.high_quota,
        'n_off_grid_proposals_qualified':0,'n_new_numerical_eigenpairs':0,
        'important':'Proposal positions are diagnostic-guided but labels are never copied from REF2000. Classical independent eigenpair+modal verification and branch examination mandatory prior to training. This output is NOT a trained campaign.',
        'acceptance':'Final atlas global normalized mean<2% and max<5% componentwise, modally validated off-anchor, deterministic routing and full geometry coverage. No acceptance based on oracle selection.'}
    tmp=Path(tempfile.mkdtemp(prefix='.'+out.name+'_',dir=out.parent))
    try:
        dump(tmp/'00_SUMMARY.json',record)
        writecsv(tmp/'01_HARD_BY_MACH.csv',byplane,['region','Mach','n_hard','n_unconfirmed','max_cr_pct','max_ci_pct','alpha_min','alpha_max','n_clusters'])
        writecsv(tmp/'02_CONTIGUOUS_FAILURE_CLUSTERS.csv',cl,['region','Mach','alpha_min','alpha_max','n_targets','target_ids','max_joint_pct','max_cr_pct','max_ci_pct','n_branch_review','experts'])
        writecsv(tmp/'03_OFF_GRID_ANCHOR_PROPOSALS_UNQUALIFIED.csv',proposals,['proposal_id','region','Mach','alpha','near_failure_target_id','near_failure_Mach','near_failure_alpha','near_failure_joint_pct','eligible_charts','source_of_nearby_failure','classification','provenance'])
        writecsv(tmp/'04_BRANCH_REVIEW_REQUIRED.csv',review,list(review[0].keys()))
        writecsv(tmp/'05_EXPERT_HARD_COUNTS.csv',experts,['chart','hard_available','hard_only','review_hard_available'])
        os.rename(tmp,out)
    except Exception:
        print('[INCOMPLETE] Temporary directory:',tmp,flush=True)
        raise
    print('[STAGE4 PREP PASS] 114 hard: 81 low (9 branch-uncertain), 0 mid, 33 high',flush=True)
    print('[CLUSTERS]',len(cl),'contiguous alpha-groups on fixed Mach planes',flush=True)
    print('[NEW OFF-GRID PROPOSALS]',len(proposals),'UNQUALIFIED; 0 new training labels',flush=True)
    for r in byplane:
        print('[MACH]',r['region'],f"M={r['Mach']:.3f}",f"n={r['n_hard']}",f"V3={r['n_unconfirmed']}",f"clusters={r['n_clusters']}")
    print('[OUTPUT]',out,flush=True)

if __name__=='__main__':main()

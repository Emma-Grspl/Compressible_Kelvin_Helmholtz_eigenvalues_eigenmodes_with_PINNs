#!/usr/bin/env python3
"""Stage 3 geometry/anchor proposal from FROZEN B+modal and immutable REF2000.
No use of REF2000 eigenvalues as training labels or classical seeds.
Only writes a new plan directory; never alters old experiments.
"""
from __future__ import annotations
import argparse,csv,hashlib,json,math,os,tempfile
from collections import Counter
from pathlib import Path

CHARTS=('C00','C01','C02','C10','C11','C12','C20','C21','C22','C30','C31','C32')
MACH_NEW=(1.935,1.965,1.995)
Q_NEW=(.18,.50,.82)

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def loadj(path):return json.loads(Path(path).read_text())
def csvrows(path):
    with Path(path).open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def key(m,a):return (round(float(m),9),round(float(a),9))
def check(c,s):
    if not c:raise RuntimeError('[STOP] '+s)
def in_box(r,b):return float(b['mach_min'])-1e-10<=float(r['Mach'])<=float(b['mach_max'])+1e-10 and float(b['alpha_min'])-1e-10<=float(r['alpha'])<=float(b['alpha_max'])+1e-10
def dump(x):return (json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+'\n').encode()
def write_x(p,data):
    with p.open('xb') as f:f.write(data)
def writecsv(p,rs):
    with p.open('x',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
def quantile(v,q):
    v=sorted(float(x) for x in v);check(bool(v),'Empty quantile');t=(len(v)-1)*q;j=math.floor(t);k=math.ceil(t)
    return v[j]*(k-t)+v[k]*(t-j) if j!=k else v[j]

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--frozen',required=True,type=Path);ap.add_argument('--baseline',required=True,type=Path);ap.add_argument('--out',required=True,type=Path)
    a=ap.parse_args();frozen=a.frozen.resolve();baseline=a.baseline.resolve();out=a.out.resolve()
    for forbidden in (frozen,baseline):
        check(out!=forbidden and forbidden not in out.parents and out not in forbidden.parents,'Output overlaps a frozen source')
    check(not out.exists(),'Output already exists: '+str(out));check(out.parent.is_dir(),'Missing output parent')
    status=loadj(frozen/'FROZEN_OK.json');check(status.get('complete') is True,'Plus-modale freeze invalid')
    mani=loadj(frozen/'FILE_MANIFEST.json');check(len(mani['files'])==status['n_files'],'Frozen manifest count mismatch')
    recorded={r['path']:r['sha256'] for r in mani['files']}
    def source(rel):
        check(rel in recorded,'Missing frozen manifest entry '+rel)
        p=frozen/rel;check(p.is_file() and sha(p)==recorded[rel],'Frozen SHA mismatch '+rel)
        return p
    refpath=source('frozen_baseline/reference/01_ALL_2000_NUMERIC_CANDIDATES.csv')
    ref=csvrows(refpath);check(len(ref)==2000 and len({int(r['target_id']) for r in ref})==2000,'REF2000 not exactly 2000 unique IDs')
    oldindex=csvrows(source('experiment/payload/assets/MODAL_REFERENCE_INDEX_76.csv'))
    check(len(oldindex)==76 and len({key(r['Mach'],r['alpha']) for r in oldindex})==76,'N76 index invalid')
    configs={c:loadj(source(f'experiment/payload/configs/{c}.json')) for c in CHARTS}
    for c,v in configs.items():
        check(all(x in v for x in ('mach_min','mach_max','alpha_min','alpha_max')),'Missing bounds '+c)
    oldkeys={key(r['Mach'],r['alpha']) for r in oldindex}
    overlaps=[r for r in ref if key(r['Mach'],r['alpha']) in oldkeys]
    uncovered=[r for r in ref if not any(in_box(r,b) for b in configs.values())]
    # REF2000 was already diagnosed as exactly 195 points lacking a chart in upper Mach.
    check(len(overlaps)==11,'Expected 11 exact overlap N76/REF2000; got '+str(len(overlaps)))
    check(len(uncovered)==195,'Unexpected historical coverage: expected 195 uncovered, got '+str(len(uncovered)))
    mvals=sorted({round(float(r['Mach']),9) for r in uncovered})
    check(mvals==[1.925,1.95,1.975,2.0],'Uncovered points outside upper-M band: '+repr(mvals))
    amin=min(float(r['alpha']) for r in uncovered);amax=max(float(r['alpha']) for r in uncovered)
    width=amax-amin;check(width>0,'Invalid uncovered alpha span')
    # Two charts with a fixed 15%-of-range overlap on each side of median alpha;
    # cover only the missing upper Mach while anchoring through the old M=1.9 boundary.
    mid=quantile([float(r['alpha']) for r in uncovered],.5)
    overlap=.075*width;pad=max(0.002,.02*width)
    extra={
      'C40':{'mach_min':1.85,'mach_max':2.0,'alpha_min':max(0,amin-pad),'alpha_max':mid+overlap},
      'C41':{'mach_min':1.85,'mach_max':2.0,'alpha_min':mid-overlap,'alpha_max':amax+pad},
    }
    check(all(any(in_box(r,v) for v in extra.values()) for r in uncovered),'New boxes fail to cover old missing targets')
    total=[r for r in ref if any(in_box(r,b) for b in list(configs.values())+list(extra.values()))]
    check(len(total)==2000,'Total coverage not 2000 after extension')
    # Choose 3 Mach values NOT on REF2000, with 3 spatial interior quantiles each;
    # proposed coordinates are not automatically valid eigenpairs.
    new=[]
    for m in MACH_NEW:
        nearest=min(mvals,key=lambda z:abs(z-m))
        cloud=[float(r['alpha']) for r in uncovered if abs(float(r['Mach'])-nearest)<1e-9]
        check(len(cloud)>=20,'Insufficient local REF2000 coordinate geometry')
        for q in Q_NEW:
            alph=round(quantile(cloud,q),8)
            new.append({'new_anchor_id':f'A85_{len(new):02d}','Mach':f'{m:.6f}','alpha':f'{alph:.8f}',
              'proposal_source':'alpha_quantile_from_coordinate_geometry_only','nearest_ref2000_mach_geometry':nearest,
              'quantile':q,'classification':'PROPOSED_UNQUALIFIED'})
    assert len(new)==9
    trainkey={key(r['Mach'],r['alpha']) for r in new}
    refkeys={key(r['Mach'],r['alpha']) for r in ref}
    check(len(trainkey)==9,'Duplicated proposed anchors')
    check(not (trainkey & oldkeys),'New anchors collide with N76')
    check(not (trainkey & refkeys),'New anchors collide with REF2000')
    for r in new:check(any(in_box(r,b) for b in extra.values()),'Proposed anchor outside new chart boxes: '+str(r))
    # Bridge counts and chart training memberships, never inferred spectral labels.
    membership={ch:{'old_anchor_ids':[int(r['anchor_id']) for r in oldindex if in_box(r,box)],
                    'new_anchor_ids':[r['new_anchor_id'] for r in new if in_box(r,box)]}
                for ch,box in extra.items()}
    check(all(len(x['old_anchor_ids'])>=1 and len(x['new_anchor_ids'])>=2 for x in membership.values()),
          'Insufficient bridge/new anchors; geometry must be revised BEFORE classical work: '+str(membership))
    summary={'version':'KH_SUP_NEW_BASELINE_COMPLETE_GEOMETRY_V1','objective':'100% REF2000 coordinate coverage; no tuning in stage 3',
        'frozen_B_path':str(frozen),'frozen_B_marker_sha256':sha(frozen/'FROZEN_OK.json'),
        'reference_sha256':sha(refpath),'old_index_sha256':sha(source('experiment/payload/assets/MODAL_REFERENCE_INDEX_76.csv')),
        'n_original_charts':12,'n_new_charts':2,'n_total_charts':14,'n_original_unique_anchors':76,'n_new_candidate_anchors':9,'n_total_if_qualified':85,
        'original_uncovered':195,'new_uncovered':0,'covered_ref2000':len(total),'ref2000_count':len(ref),
        'preexisting_ref2000_anchor_overlaps':len(overlaps),
        'uncovered_by_Mach':dict(sorted(Counter(f"{float(r['Mach']):.3f}" for r in uncovered).items())),
        'new_chart_bounds':extra,'new_chart_anchor_membership':membership,
        'REF2000_usage':'Coordinates for geometry/coverage ONLY; no REF2000 spectral labels read for proposed anchors; not an independent sealed test',
        'scientific_gate':'No training until 9 new eigenpairs spectral+modal certified, no automatic relaxation of numerical tolerances',
        'old_12_policy':'Reuse SHA256-verified frozen 12 checkpoints; no fine tuning/retraining in stage 3',
        'provisional_only':True}
    staging=Path(tempfile.mkdtemp(prefix='.'+out.name+'_stage_',dir=out.parent))
    try:
        write_x(staging/'00_GEOMETRY_PLAN.json',dump(summary))
        writecsv(staging/'01_NEW_ANCHOR_PROPOSALS.csv',new)
        writecsv(staging/'02_PREVIOUSLY_UNCOVERED_REF2000_COORDINATES_ONLY.csv',[
            {'target_id':r['target_id'],'Mach':r['Mach'],'alpha':r['alpha']} for r in uncovered])
        write_x(staging/'03_INPUT_HASHES.json',dump({'frozen_marker':sha(frozen/'FROZEN_OK.json'),
           'ref2000':sha(refpath),'old_76_index':sha(source('experiment/payload/assets/MODAL_REFERENCE_INDEX_76.csv')),
           'original_chart_configs':{k:sha(source(f'experiment/payload/configs/{k}.json')) for k in CHARTS}}))
        os.rename(staging,out)
    except Exception:
        print('[INCOMPLETE] stage retained',staging);raise
    print('[GEOMETRY PASS] 12+2 experts => 2000/2000 REF2000 coordinates geometrically covered')
    print('[ANCHORS PROPOSED] 76 + 9 = 85 unique non-REF2000 coordinates (new 9 UNQUALIFIED)')
    print('[BRIDGES]',json.dumps(membership,sort_keys=True))
    print('[OUTPUT]',out)

if __name__=='__main__':main()

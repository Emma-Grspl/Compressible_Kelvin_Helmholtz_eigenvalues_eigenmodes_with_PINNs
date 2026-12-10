#!/usr/bin/env python3
"""Geometry-only 8-anchor proposal targeting C00 low-Mach gaps.

Uses only TEST2000 coordinates for exclusion, NEVER reference spectral/modal values.
Writes a new subdirectory; immutable baseline/index/TEST2000 untouched.
"""
import argparse, hashlib, json
from pathlib import Path
import pandas as pd

# Deliberately *not* exact TEST2000 coordinates. Values bracket gaps in old C00 grid.
NEW = [(1.000,0.0850), (1.075,0.0780), (1.075,0.0970),
       (1.100,0.0890), (1.100,0.0940), (1.100,0.1010),
       (1.125,0.0790), (1.125,0.0860)]

def key(m,a): return (round(float(m),9),round(float(a),9))
def keys(frame): return {key(r.Mach,r.alpha) for r in frame.itertuples(index=False)}
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser()
    for name in ('base','modal107','test','out'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    for name in ('base','modal107','test','out'):
        setattr(a,name,getattr(a,name).expanduser().resolve())
    frozen=a.base/'datasets/S4_A1_C00_anchors.csv'
    for f in (frozen,a.modal107,a.test):
        if not f.is_file():raise RuntimeError(f'Missing required file {f}')
    old=pd.read_csv(frozen)
    idx=pd.read_csv(a.modal107)
    tests=pd.read_csv(a.test,usecols=['Mach','alpha'])
    if len(old)!=15 or len(idx)!=107 or len(tests)!=2000:
        raise RuntimeError('Unexpected baseline/index/TEST counts; abort')
    oldkeys,idxkeys,testkeys=keys(old),keys(idx),keys(tests)
    newkeys={key(*x) for x in NEW}
    if any(len(q)!=n for q,n in ((oldkeys,15),(idxkeys,107),(testkeys,2000),(newkeys,8))):
        raise RuntimeError('Duplicate coordinates')
    if not oldkeys.issubset(idxkeys):raise RuntimeError('Historical anchors missing from modal index')
    if newkeys & (oldkeys | idxkeys | testkeys):
        raise RuntimeError('TARGET COORDINATE OVERLAPS TRAIN/MASTER/TEST2000; abort')
    if oldkeys & testkeys:raise RuntimeError('Original train/TEST overlap detected')
    cfg=json.loads((a.base/'configs/S4_A1_C00.json').read_text())
    if not all(cfg['mach_min'] <= m <= cfg['mach_max'] and
               cfg['alpha_min'] <= x <= cfg['alpha_max'] for m,x in NEW):
        raise RuntimeError('Candidate outside C00 chart domain')
    # New output strictly under Stage4 experiments; no overwrite and no symlinks.
    if a.out.exists() or a.out.parent != a.base.parents[1]:
        raise RuntimeError('Target output must be a new Stage4/experiments child')
    a.out.mkdir(parents=False,exist_ok=False)
    plan=pd.DataFrame([{'Mach':m,'alpha':x,'source':'NEW_CLASSICAL_AND_MODE_REQUIRED'} for m,x in NEW])
    plan.to_csv(a.out/'NEW_8_TO_CALCULATE.csv',index=False,float_format='%.15g')
    manifest={
       'version':'C00_TARGETED8_GEOMETRY_V1',
       'status':'GEOMETRY_ONLY_NOT_TRAINING_READY',
       'baseline_anchor_count':15, 'new_anchor_count':8,
       'master_modal_count':107, 'test_count':2000,
       'train_test_coordinate_overlap':0,
       'target_coordinates':NEW,
       'source_sha256':{str(f):sha(f) for f in (frozen,a.modal107,a.test)},
       'test_eigenvalues_read':False,
       'selection_uses_previously_diagnosed_failure_regions':True,
       'no_ref2000_modification':True, 'no_frozen_modification':True,
       'note':'TEST2000 already inspected for C00 diagnosis; later comparison is not independent final validation. These points require classical+modal certification before training.'
    }
    (a.out/'GEOMETRY_MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('C00_TARGETED8_GEOMETRY=PASS; 15 historical, 8 new; TEST2000 overlap=0')
    print(plan.to_string(index=False))
    print('OUT='+str(a.out))
    print('GEOMETRY ONLY: No classical solve, training, or reference mutation')

if __name__=='__main__':main()

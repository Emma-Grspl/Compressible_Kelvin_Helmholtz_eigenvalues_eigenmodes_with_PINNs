#!/usr/bin/env python3
"""VERSIONED adaptation for 130 NEW TRAIN anchors; original N720 source left unchanged.

This does not train; it never changes the coordinate freeze. It stores auditable
spectral values and raw modal trajectories. It does NOT certify modal numerical
convergence; inspect reports and independently audit before training/use as truth.

Examples:
python -B C50_N720_classical_reference_runner_v1.py --repo "$WORK/These_PINN_KH_RT" --freeze "$WORK/KH_C50_N720_COORDINATES_FROZEN_v1" --out "$WORK/KH_C50_N720_CLASSICAL_V1" check
python -B C50_N720_classical_reference_runner_v1.py ... compute --dataset TRAIN --start 0 --end 1
python -B C50_N720_classical_reference_runner_v1.py ... summarize --dataset TRAIN
"""
from __future__ import annotations
import argparse, csv, hashlib, json, math, os, sys, tempfile, time, traceback
from pathlib import Path

A='generated/ANCHORS_720_SPECTRAL_MODAL_COORDINATES.csv'
T='generated/TEST_2000_SEALED_COORDINATES.csv'
M='generated/MANIFEST.json'

def sha(b):return hashlib.sha256(b).hexdigest()
def sha_file(p):return sha(Path(p).read_bytes())
def read_rows(path):
    with path.open(newline='') as f:return list(csv.DictReader(f))
def atomic_json(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,prefix='.writing_',suffix='.json',mode='w',delete=False) as f:
        json.dump(data,f,indent=2,allow_nan=False);f.write('\n');tmp=Path(f.name)
    os.replace(tmp,path)

def finite_or_none(x):
    if x is None:return None
    try:
        x=float(x)
        return x if math.isfinite(x) else None
    except (TypeError,ValueError):return None

def get_inputs(freeze):
    # Adapted from N720: only NEW_130 TRAIN coordinates, with original TEST
    # coordinate file opened strictly to enforce exclusion. No TEST labels.
    freeze=Path(freeze).resolve()
    dataset=freeze.parent.parent
    report=json.loads((freeze/'DESIGN_REPORT.json').read_text())
    pA=freeze/'NEW_130_CLASSICAL_TODO.csv'
    pT=dataset/'TEST/TEST_2000_SEALED_COORDINATES.csv'
    pOld=dataset/'TRAIN/ANCHORS_720_SPECTRAL_MODAL_COORDINATES.csv'
    assert report['status']=='COORDINATES_VALIDATED_EXISTING_CLASSICAL_COPIED'
    assert sha_file(pA)==report['new_130_sha256']
    assert sha_file(pOld)==report['train720_sha256']=='f457bbceba8f908a4676d365423db3e82aee89d18c9cad93efd4ff742b32b787'
    assert sha_file(pT)==report['sealed_test2000_coordinates_sha256']=='2d9d334d9a166ba4bc4ca1d1320e054ee5d2123bf1350a8525969bddb347c2f5'
    rA,rT,rOld=read_rows(pA),read_rows(pT),read_rows(pOld)
    assert len(rA)==130 and len(rT)==2000 and len(rOld)==720
    assert [r['anchor_id'] for r in rA]==[f'A850_{i:04d}' for i in range(130)]
    for dec in range(6,13):
        k=lambda r:(round(float(r['Mach']),dec),round(float(r['eta']),dec))
        sA=[k(r) for r in rA]
        assert len(set(sA))==130
        assert set(sA).isdisjoint({k(r) for r in rT})
        assert set(sA).isdisjoint({k(r) for r in rOld})
    for r in rA:
        m,e,a=float(r['Mach']),float(r['eta']),float(r['alpha'])
        assert 0<m<1 and 0<e<1 and abs(a-e*math.sqrt(1-m*m))<1e-10
        assert min((m-float(t['Mach']))**2+(e-float(t['eta']))**2 for t in rT)>1e-6
        assert min((m-float(t['Mach']))**2+(e-float(t['eta']))**2 for t in rOld)>1e-6
    return {'TRAIN':rA}, {'train_anchor_sha256':sha_file(pA),
                         'sealed_test_coordinates_sha256':sha_file(pT)}


def import_classical(repo):
    repo=str(Path(repo).resolve())
    if repo not in sys.path:sys.path.insert(0,repo)
    from scripts.compare_kh_subsonic_fixed_mach_modal_candidates import load_classic_full_mode
    from classical_solver.subsonic.robust_subsonic_shooting import RobustSubsonicShootingSolver
    return load_classic_full_mode,RobustSubsonicShootingSolver

def solve_one(row,classic,Robust,ci_tolerance):
    import numpy as np
    mach=float(row['Mach']);eta=float(row['eta']);alpha=float(row['alpha'])
    assert abs(alpha-eta*math.sqrt(1-mach*mach))<1e-10
    t0=time.monotonic()
    fields,ci_mode=classic(alpha,mach)
    y=np.asarray(fields['y'],dtype=float)
    if len(y)<100 or not np.all(np.isfinite(y)):
        raise ValueError('Insufficient or nonfinite modal y trajectory')
    if not np.all(np.diff(y)>0):raise ValueError('Non-monotonic modal y trajectory')
    p=np.asarray(fields['p'],dtype=np.complex128)
    u=np.asarray(fields['u'],dtype=np.complex128)
    v=np.asarray(fields['v'],dtype=np.complex128)
    rho=np.asarray(fields['rho'],dtype=np.complex128)
    q=(-1j*alpha*(np.tanh(y)-1j*float(ci_mode))*v).astype(np.complex128)
    for name,arr in [('p',p),('q',q),('u',u),('v',v),('rho',rho)]:
        if len(arr)!=len(y) or not np.all(np.isfinite(arr)):
            raise ValueError(f'Nonfinite/shape-invalid mode {name}')
    if not math.isfinite(float(ci_mode)) or ci_mode<0:raise ValueError('Invalid ci returned by modal solver')
    ref=Robust(alpha=alpha,Mach=mach).solve(force_cross_check=True)
    ci_robust=float(ref.ci)
    robust_success=bool(ref.success)
    agreement=abs(ci_mode-ci_robust)
    if not math.isfinite(ci_robust):raise ValueError('Invalid robust solver ci')
    payload={
        'point_id':row.get('anchor_id',row.get('test_id')),
        'Mach':mach,'eta':eta,'alpha':alpha,
        'ci_modal_solver':float(ci_mode),'ci_robust_shooting':ci_robust,
        'ci_solver_difference':agreement,
        'omega_i_modal':float(alpha*ci_mode),
        'robust_shooting_success':robust_success,
        'robust_source':str(getattr(ref,'source','')),
        'robust_primary_success':bool(getattr(ref,'primary_success',False)),
        'robust_secondary_success':None if getattr(ref,'secondary_success',None) is None else bool(ref.secondary_success),
        'robust_primary_mismatch':finite_or_none(getattr(ref,'primary_mismatch',None)),
        'robust_ci_difference_tol':ci_tolerance,
        'mode_y_n':len(y),'mode_y_min':float(y[0]),'mode_y_max':float(y[-1]),
        'elapsed_seconds':round(time.monotonic()-t0,3),
    }
    ok=robust_success and agreement<=ci_tolerance
    payload['status']='PROVISIONAL_NUMERIC_AGREEMENT_MODAL_AUDIT_REQUIRED' if ok else 'REQUIRES_SPECTRAL_REVIEW'
    arrays=dict(y=y,p=p,q=q,rho=rho,u=u,v=v)
    return payload,arrays

def checkpoint_paths(out,dataset,idx,point_id):
    assert dataset=='TRAIN' and 0<=idx<130 and point_id==f'A850_{idx:04d}'
    d=out/'NEW_130'
    # 720 + idx matches each new row's index in TRAIN_750/800/850.
    stem=f'{720+idx:04d}_{point_id}'
    return d/f'{stem}.json', d/f'{stem}.npz'


def save_npz(path,arrays):
    import numpy as np
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,prefix='.writing_',suffix='.npz',delete=False) as f:
        tmp=Path(f.name)
    try:
        np.savez_compressed(tmp,**arrays)
        with np.load(tmp,allow_pickle=False) as check:
            for k,ar in arrays.items():assert np.array_equal(check[k],ar)
        os.replace(tmp,path)
    finally:
        if tmp.exists():tmp.unlink()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--repo',required=True,type=Path);p.add_argument('--freeze',required=True,type=Path);p.add_argument('--out',required=True,type=Path)
    sub=p.add_subparsers(dest='action',required=True)
    sub.add_parser('check')
    c=sub.add_parser('compute');c.add_argument('--dataset',choices=['TRAIN'],required=True);c.add_argument('--start',type=int,required=True);c.add_argument('--end',type=int,required=True)
    c.add_argument('--ci-tolerance',type=float,default=1e-5)
    s=sub.add_parser('summarize');s.add_argument('--dataset',choices=['TRAIN'],required=True)
    args=p.parse_args()
    rows,fs=get_inputs(args.freeze)
    if args.action=='check':
        import_classical(args.repo)
        print('[PASS] Frozen coordinates verified; classical solver modules importable')
        print('SHA TRAIN',fs['train_anchor_sha256'],'SHA TEST',fs['sealed_test_coordinates_sha256'])
        print('WARNING: modal convergence and correct branch not certified by import check')
        return
    out=args.out.resolve()
    if args.action=='compute':
        data=rows[args.dataset]
        if not (0<=args.start<args.end<=len(data)):raise SystemExit('[STOP] Invalid point range')
        if not (0<args.ci_tolerance<=1e-3):raise SystemExit('[STOP] Invalid ci tolerance')
        classic,Robust=import_classical(args.repo)
        for idx in range(args.start,args.end):
            row=data[idx];id_=row.get('anchor_id',row.get('test_id'))
            path_json,path_npz=checkpoint_paths(out,args.dataset,idx,id_)
            if path_json.exists() or path_npz.exists():
                # Idempotent: protect existing attempts/results; never overwrite
                print('[SKIP EXISTING]',args.dataset,idx,id_);continue
            try:
                meta,arr=solve_one(row,classic,Robust,args.ci_tolerance)
                save_npz(path_npz,arr)
                meta['mode_npz_sha256']=sha_file(path_npz)
                atomic_json(path_json,meta)
                print(args.dataset,idx,id_,meta['status'],'ci',meta['ci_modal_solver'],'ci diff',meta['ci_solver_difference'],flush=True)
            except Exception as e:
                meta={'point_id':id_,'Mach':float(row['Mach']),'eta':float(row['eta']),'status':'FAILED_NO_LABEL',
                      'error_type':type(e).__name__,'error':str(e),'traceback':traceback.format_exc()[-4000:]}
                atomic_json(path_json,meta)
                print('[FAILED]',args.dataset,idx,id_,str(e),flush=True)
        return
    d=out/'NEW_130'
    summaries=[];errors=[]
    for idx,row in enumerate(rows[args.dataset]):
        j,n=checkpoint_paths(out,args.dataset,idx,row.get('anchor_id',row.get('test_id')))
        if not j.exists():errors.append((idx,'MISSING'));continue
        meta=json.loads(j.read_text());stat=meta.get('status','')
        if stat=='PROVISIONAL_NUMERIC_AGREEMENT_MODAL_AUDIT_REQUIRED':
            if not n.exists() or sha_file(n)!=meta.get('mode_npz_sha256'):
                errors.append((idx,'MODAL_NPZ_MISSING_OR_SHA_MISMATCH'));continue
        else:errors.append((idx,stat))
        summaries.append((idx,stat,meta.get('ci_modal_solver'),meta.get('ci_solver_difference')))
    report={'dataset':args.dataset,'n_expected':len(rows[args.dataset]),'n_present_status':len(summaries)+len(errors),
            'n_provisional_spectral_agreement':len(summaries), 'n_unresolved':len(errors),
            'errors':errors[:100], 'source_frozen_coordinates_sha256':fs['train_anchor_sha256'] if args.dataset=='TRAIN' else fs['sealed_test_coordinates_sha256'],
            'WARNING':'Provisional classical trajectories; modal convergence, branch and labels must be independently verified; TEST is not available for tuning'}
    print(json.dumps(report,indent=2))
    # Audit summary is allowed outside freeze, but do not write test summary automatically for train consumers
    atomic_json(out/f'AUDIT_{args.dataset}.json',report)
if __name__=='__main__':main()

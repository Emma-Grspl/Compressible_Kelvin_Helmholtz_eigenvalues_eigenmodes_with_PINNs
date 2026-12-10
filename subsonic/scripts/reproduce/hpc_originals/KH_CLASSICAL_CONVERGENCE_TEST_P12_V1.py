#!/usr/bin/env python3
"""KH subsonic numerical convergence against frozen TEST + P1/P2 classical references.

No PINN evaluation, no mutation of frozen data. Historical classical producer:
  scripts.compare_kh_subsonic_fixed_mach_modal_candidates.load_classic_full_mode
  -> classical_solver.subsonic.mstab17_subsonic_solver.Mstab17SubsonicSolver

Refinement levels are *adaptive ODE integration tolerances*, not output mesh density:
  R0: frozen archived TEST modes, or historical default solver for P1/P2 modes;
  R1: rtol=1e-11, atol=1e-13;
  R2: rtol=1e-12, atol=1e-14.
Uses the original eigenvalue search and normalization code unchanged. The only change
is solver constructor tolerances (temporarily injected through the producer module).

For each pair: compare complex p,q,u,v,rho after physical-grid interpolation and
optimal common complex scaling determined by pressure (applied to all fields).
Convergence criterion: all three pairwise spectral |Δci| < 1e-4 and pressure
relative L2 < 1e-4. Additional fields reported separately; 'all fields' pass
is a stricter optional criterion, not silently substituted for pressure.
Maximum archived-reference deviations are empirical estimates, not rigorous bounds.

Usage:
  python -B this.py preflight --dest $SCRATCH/.../P0_P12_CLASSICAL_CONV_V1
  python -B this.py pilot --dest ...
  python -B this.py chunk --dest ... --index 0
  python -B this.py aggregate --dest ...
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import importlib
import json
import math
import os
import sys
import traceback
from pathlib import Path

import numpy as np

FIELDS = ('p', 'q', 'u', 'v', 'rho')
THRESHOLD = 1e-4
LEVELS = {
    'R1': (1e-11, 1e-13),
    'R2': (1e-12, 1e-14),
}
CHUNK_SIZE = 100
N_TEST = 2000
N_P12 = 12
N_CHUNKS_TEST = (N_TEST + CHUNK_SIZE - 1)//CHUNK_SIZE
INDEX_P12 = N_CHUNKS_TEST
EXPECTED_SHA_FILE = 'TEST/classical/SEALED_TEST_2000'  # exact producer directory


def file_sha(path: Path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def open_json(path):
    with path.open(encoding='utf-8') as f:
        return json.load(f)


def read_csv(path):
    with path.open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def write_csv_exclusive(path, rows):
    if not rows:
        raise RuntimeError('No results to write: ' + str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', newline='', encoding='utf-8') as f:
        fieldnames = list(dict.fromkeys(k for row in rows for k in row))
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def json_exclusive(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf-8') as f:
        json.dump(obj,f,indent=2,ensure_ascii=False,allow_nan=False)
        f.write('\n')


def paths():
    W=Path(os.environ['WORK'])
    repo=W/'These_PINN_KH_RT'
    dataset=W/'KH_C50_N720_DATASETS_v1'/EXPECTED_SHA_FILE
    p1=W/'These_PINN_KH_RT/Part_I/experiments/article_redesign/P1_single_point_physics_only/analysis/p1_eigenpair_audit_10k_all_seeds.csv'
    p2=W/'KH_SUBSONIC_P12_VALIDATION/V1/package/KH_SUBSONIC_PUBLICATION_V1/experiments/P2_fixed_M_alpha_sweep/frozen_campaign/analysis/P2_FINAL_spectral_points.csv'
    return repo,dataset,p1,p2


def import_historical_producer(repo):
    if not (repo/'scripts/compare_kh_subsonic_fixed_mach_modal_candidates.py').is_file():
        raise FileNotFoundError('Historical classical modal producer missing')
    if not (repo/'classical_solver/subsonic/mstab17_subsonic_solver.py').is_file():
        raise FileNotFoundError('Historical Mstab17 solver missing')
    if str(repo) not in sys.path:
        sys.path.insert(0,str(repo))
    classical = importlib.import_module('scripts.compare_kh_subsonic_fixed_mach_modal_candidates')
    mod = importlib.import_module('classical_solver.subsonic.mstab17_subsonic_solver')
    if classical.Mstab17SubsonicSolver is not mod.Mstab17SubsonicSolver:
        raise RuntimeError('Producer does not refer to expected solver class')
    return classical,mod


def refined_solve(producer, solver_module, alpha, mach, level):
    orig=solver_module.Mstab17SubsonicSolver
    if producer.Mstab17SubsonicSolver is not orig:
        raise RuntimeError('Unexpected solver monkeypatch state')
    if level=='R0':
        return producer.load_classic_full_mode(alpha,mach)
    rtol,atol=LEVELS[level]
    # Change ONLY adaptive integrator tolerances, not equations, matching,
    # eigenvalue optimizer, boundary conditions, or normalization.
    class TightenedSolver(orig):
        def __init__(self,*args,**kwargs):
            if 'rtol' in kwargs or 'atol' in kwargs:
                raise RuntimeError('Unexpected explicit tolerances from producer')
            kwargs['rtol']=rtol
            kwargs['atol']=atol
            super().__init__(*args,**kwargs)
    producer.Mstab17SubsonicSolver=TightenedSolver
    try:
        return producer.load_classic_full_mode(alpha,mach)
    finally:
        producer.Mstab17SubsonicSolver=orig


def as_profile(fields,ci,alpha):
    y=np.asarray(fields['y'],dtype=float)
    if y.ndim!=1 or len(y)<100 or not np.all(np.diff(y)>0) or not np.isfinite(y).all():
        raise RuntimeError('Invalid mode y grid')
    z={'y':y}
    for name in ('p','u','v','rho'):
        a=np.asarray(fields[name],dtype=np.complex128)
        if a.shape!=y.shape or not np.isfinite(a).all():
            raise RuntimeError(f'Invalid {name} mode')
        z[name]=a
    # The historical TEST producer derives q by this exact relation.
    z['q']=(-1j*float(alpha)*(np.tanh(y)-1j*float(ci))*z['v']).astype(np.complex128)
    if not np.isfinite(z['q']).all():
        raise RuntimeError('Invalid q mode')
    return z


def original_test_file(dataset,index):
    js=dataset/f'{index:04d}_T2000_{index:04d}.json'
    npz=js.with_suffix('.npz')
    if not js.is_file() or not npz.is_file():
        raise FileNotFoundError(f'Frozen TEST pair missing at index {index}')
    meta=open_json(js)
    if meta['point_id']!=f'T2000_{index:04d}':
        raise RuntimeError(f'TEST ID mismatch index {index}')
    if meta.get('mode_npz_sha256') != file_sha(npz):
        raise RuntimeError(f'Frozen modal NPZ SHA mismatch {index}')
    with np.load(npz,allow_pickle=False) as zz:
        if set(zz.files)!= {'y','p','q','rho','u','v'}:
            raise RuntimeError(f'Frozen mode array schema unexpected {index}: {zz.files}')
        profile={k:zz[k].copy() for k in zz.files}
    profile['y']=np.asarray(profile['y'],dtype=float)
    for k in FIELDS:
        profile[k]=np.asarray(profile[k],dtype=np.complex128)
    if not np.all(np.diff(profile['y'])>0):
        raise RuntimeError('Original TEST y not sorted')
    return meta,profile


def p12_cases(p1_file,p2_file):
    p1=read_csv(p1_file)
    vals=[float(r['ci_ref']) for r in p1]
    if len(vals)!=5 or max(vals)-min(vals)>1e-10:
        raise RuntimeError('P1 frozen ci_ref inconsistent across seeds')
    spec=read_csv(p2_file)
    cases=[{'kind':'P1','id':'P1_A0p5','mach':0.5,'alpha':0.5,'ci_frozen':vals[0]}]
    for a in np.linspace(0.1,0.8,11):
        al=float(a)
        cs=[float(r['ci_ref']) for r in spec if abs(float(r['alpha'])-al)<2e-6]
        if len(cs)!=10 or max(cs)-min(cs)>1e-9:
            raise RuntimeError(f'P2 frozen ci_ref missing/inconsistent for alpha={al}: {len(cs)}')
        cases.append({'kind':'P2','id':f'P2_{round(al,3):.3f}',
                      'mach':0.5,'alpha':al,'ci_frozen':cs[0]})
    assert len(cases)==12
    return cases


def overlap_grid(modes):
    # Evaluate all three profiles on the *same physical grid*, the frozen R0
    # y-grid restricted to the intersection. Avoid extrapolation of tails.
    low=max(float(m['y'][0]) for m in modes)
    high=min(float(m['y'][-1]) for m in modes)
    y0=modes[0]['y']
    grid=y0[(y0>=low)&(y0<=high)]
    frac=len(grid)/len(y0)
    if len(grid)<100 or frac<0.90 or not (grid[0]<0<grid[-1]):
        raise RuntimeError(f'Insufficient common domain: {len(grid)}/{len(y0)}, {low}..{high}')
    return grid,float(frac)


def interp(z,yold,y):
    return np.interp(y,yold,np.real(z))+1j*np.interp(y,yold,np.imag(z))


def interpolated(modes,y):
    return [{k:interp(m[k],m['y'],y) for k in FIELDS} for m in modes]


def trap(z,y):
    return np.trapz(z,y)  # numpy 1.x compatible (JEAN-ZAY)


def compare(reference,moving,y):
    # Match the pressure's overall complex amplitude/phase; same factor for
    # all vector fields, so cross-field physical relations are preserved.
    a=moving['p']; b=reference['p']
    den=trap(np.abs(a)**2,y)
    if den <= 0 or not np.isfinite(den):
        raise FloatingPointError('Invalid reference pressure gauge')
    factor=trap(np.conj(a)*b,y)/den
    result={}
    for field in FIELDS:
        ref=reference[field]
        obs=moving[field]*factor
        base=trap(np.abs(ref)**2,y)
        diff=trap(np.abs(ref-obs)**2,y)
        if base<=0 or not (np.isfinite(base) and np.isfinite(diff)):
            raise FloatingPointError(f'Invalid norm for {field}')
        result[field]=float(math.sqrt(max(0,float(diff/base))))
    return result


def process_point(kind,id_,mach,alpha,ci_frozen,reference,producer,solver_module,metadata=None):
    ref1,ci1=refined_solve(producer,solver_module,alpha,mach,'R1')
    ref2,ci2=refined_solve(producer,solver_module,alpha,mach,'R2')
    ci1=float(ci1);ci2=float(ci2)
    if not all(math.isfinite(c) and c>0 for c in (ci_frozen,ci1,ci2)):
        raise RuntimeError('Invalid classical eigenvalues')
    models=[reference,as_profile(ref1,ci1,alpha),as_profile(ref2,ci2,alpha)]
    grid,fraction=overlap_grid(models)
    m0,m1,m2=interpolated(models,grid)
    comparisons={'R0_R1': compare(m0,m1,grid),
                 'R0_R2': compare(m0,m2,grid),
                 'R1_R2': compare(m1,m2,grid)}
    delta={'R0_R1':abs(ci_frozen-ci1),'R0_R2':abs(ci_frozen-ci2),'R1_R2':abs(ci1-ci2)}
    row={'kind':kind,'point_id':id_,'Mach':mach,'eta':alpha/math.sqrt(1-mach*mach),
         'alpha':alpha,'ci_R0':ci_frozen,'ci_R1':ci1,'ci_R2':ci2,
         'y_common_min':float(grid[0]),'y_common_max':float(grid[-1]),
         'n_common':len(grid),'original_domain_fraction':fraction,
         'err_ci_reference_est':max(delta['R0_R1'],delta['R0_R2']),
         'err_ci_refinement_pair':delta['R1_R2'],
         'pass_ci_all_pairs':all(v<THRESHOLD for v in delta.values())}
    for label,v in delta.items():
        row[f'delta_ci_{label}']=v
    for field in FIELDS:
        for label in comparisons:
            row[f'err_{field}_{label}']=comparisons[label][field]
        row[f'err_{field}_reference_est']=max(comparisons['R0_R1'][field],comparisons['R0_R2'][field])
        row[f'pass_{field}_all_pairs']=all(comparisons[label][field]<THRESHOLD for label in comparisons)
    row['pass_ci_and_pressure']=row['pass_ci_all_pairs'] and row['pass_p_all_pairs']
    row['pass_ci_and_all_fields']=row['pass_ci_all_pairs'] and all(row[f'pass_{k}_all_pairs'] for k in FIELDS)
    if metadata:
        row.update(metadata)
    row['status']='COMPUTED'
    return row


def run_selected(kind,index,repo,dataset,p1,p2,producer,mod):
    if kind=='TEST':
        meta,profile=original_test_file(dataset,index)
        mach=float(meta['Mach']);alpha=float(meta['alpha']);eta=float(meta['eta'])
        if not (0<mach<1 and abs(alpha-eta*math.sqrt(1-mach*mach))<1e-9):
            raise RuntimeError('TEST coordinate inconsistency')
        return process_point('TEST',meta['point_id'],mach,alpha,float(meta['ci_modal_solver']),
                             profile,producer,mod,metadata={'original_status':meta['status'],
                              'ci_robust_archived':meta.get('ci_robust_shooting',''),
                              'archived_sha256':meta['mode_npz_sha256']})
    case=p12_cases(p1,p2)[index]
    mach=float(case['mach']);alpha=float(case['alpha']);ci_frozen=float(case['ci_frozen'])
    r0,ci0=refined_solve(producer,mod,alpha,mach,'R0')
    if abs(float(ci0)-ci_frozen)>1e-6:
        raise RuntimeError(f'Historical P1/P2 ci reference not reproducible for {case["id"]}: frozen={ci_frozen} regenerated={ci0}')
    return process_point(case['kind'],case['id'],mach,alpha,ci_frozen,
                         as_profile(r0,ci0,alpha),producer,mod,
                         metadata={'original_status':'REGENERATED_R0_HISTORICAL_SOLVER',
                                   'historical_ci_reproduction_delta':abs(float(ci0)-ci_frozen)})


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('action',choices=['preflight','pilot','chunk','aggregate'])
    ap.add_argument('--dest',type=Path,required=True)
    ap.add_argument('--index',type=int,default=None)
    args=ap.parse_args()
    dest=args.dest.resolve()
    if not dest.is_relative_to(Path(os.environ['SCRATCH']).resolve()):
        raise RuntimeError('STOP: --dest must lie on SCRATCH')
    repo,dataset,p1,p2=paths()
    for f in (dataset,p1,p2,repo):
        if not f.exists():raise FileNotFoundError(f)
    if args.action=='preflight':
        assert len(list(dataset.glob('*.json')))==N_TEST
        assert len(list(dataset.glob('*.npz')))==N_TEST
        cases=p12_cases(p1,p2)
        producer,mod=import_historical_producer(repo)
        import inspect
        sig=inspect.signature(mod.Mstab17SubsonicSolver)
        if not {'rtol','atol'}.issubset(sig.parameters):
            raise RuntimeError('Historical solver missing integration tolerance controls')
        defaults=(sig.parameters['rtol'].default,sig.parameters['atol'].default)
        if defaults != (1e-10,1e-12):
            raise RuntimeError(f'Unexpected original RK45 tolerances {defaults}; check the producer before refining')
        assert callable(producer.load_classic_full_mode)
        print('PREFLIGHT_PASS TEST=2000 P12=12 levels=R1,R2',flush=True)
        print('THRESHOLD',THRESHOLD,'ORIGINAL_SOLVER',sig,flush=True)
        print('MODE_FIELDS',FIELDS,flush=True)
        print('PRODUCER_SHA256',file_sha(Path(producer.__file__)),flush=True)
        print('SOLVER_SHA256',file_sha(Path(mod.__file__)),flush=True)
        print('WARNING: original TEST R0 preserved; P1/P2 R0 modes regenerated with original default solver',flush=True)
        return
    if args.action=='aggregate':
        chunks=dest/'CHUNKS'
        files=[chunks/f'TEST_{i:02d}.csv' for i in range(N_CHUNKS_TEST)]+[chunks/'P12.csv']
        if not all(f.is_file() for f in files):
            raise RuntimeError('Incomplete chunk files: '+str([str(f) for f in files if not f.is_file()]))
        rows=[r for file in files for r in read_csv(file)]
        if len(rows)!=N_TEST+N_P12 or len({r['point_id'] for r in rows})!=N_TEST+N_P12:
            raise RuntimeError('Wrong row cardinality or duplicate IDs')
        failures=[r for r in rows if r['status']!='COMPUTED']
        completed=[r for r in rows if r['status']=='COMPUTED']
        # final outputs create-once; do not write into any historical dataset.
        final=dest/'FINAL'
        final.mkdir(parents=True,exist_ok=True)
        write_csv_exclusive(final/'CLASSICAL_REFINEMENT_ALL_2012.csv',rows)
        summary={
            'total':len(rows),'computed':len(completed),'failed':len(failures),
            'n_test':sum(r['kind']=='TEST' for r in rows),
            'n_p1':sum(r['kind']=='P1' for r in rows),
            'n_p2':sum(r['kind']=='P2' for r in rows),
            'criterion':'max pairwise |Δci| < 1e-4 and p relative L2 < 1e-4; other fields independently reported',
            'error_reference':'max(R0-R1, R0-R2) for each quantity',
            'levels':LEVELS,
            'test_converged_ci_and_p':sum(r['kind']=='TEST' and r['status']=='COMPUTED' and r['pass_ci_and_pressure']=='True' for r in rows),
            'test_converged_ci_and_all_fields':sum(r['kind']=='TEST' and r['status']=='COMPUTED' and r['pass_ci_and_all_fields']=='True' for r in rows),
            'fail_examples':failures[:12],
            'script_sha256':file_sha(Path(__file__)),
            'producer_sha256':file_sha(repo/'scripts/compare_kh_subsonic_fixed_mach_modal_candidates.py'),
            'solver_sha256':file_sha(repo/'classical_solver/subsonic/mstab17_subsonic_solver.py'),
            'source_chunks_sha256':{p.name:file_sha(p) for p in files},
        }
        json_exclusive(final/'CLASSICAL_REFINEMENT_STATUS.json',summary)
        print(json.dumps({k:v for k,v in summary.items() if k not in ('fail_examples','source_chunks_sha256')},indent=2),flush=True)
        return
    producer,mod=import_historical_producer(repo)
    if args.action=='pilot':
        target=dest/'PILOT'
        if target.exists():raise FileExistsError(target)
        cases=[('TEST',0),('TEST',1500),('P12',0),('P12',1)]
        rows=[]
        for kind,i in cases:
            try:
                r=run_selected(kind,i,repo,dataset,p1,p2,producer,mod)
                print('PILOT',kind,i,r['point_id'],'ci_error',r['err_ci_reference_est'],
                      'p_error',r['err_p_reference_est'],'pass',r['pass_ci_and_pressure'],flush=True)
                rows.append(r)
            except Exception as exc:
                print('PILOT_FAIL',kind,i,type(exc).__name__,str(exc),flush=True)
                raise
        target.mkdir(parents=True,exist_ok=False)
        write_csv_exclusive(target/'PILOT_RESULTS.csv',rows)
        json_exclusive(target/'PILOT_STATUS.json',{'status':'PILOT_FINISHED',
                       'n':len(rows),'computed':len(rows),
                       'threshold':THRESHOLD,'r1':LEVELS['R1'],'r2':LEVELS['R2'],
                       'producer_sha256':file_sha(Path(producer.__file__)),
                       'solver_sha256':file_sha(Path(mod.__file__))})
        return
    if args.action=='chunk':
        if args.index is None or not (0<=args.index<=INDEX_P12):
            raise ValueError(f'--index must be within 0..{INDEX_P12}')
        if not (dest/'PILOT/PILOT_STATUS.json').is_file():
            raise RuntimeError('STOP: first run and inspect pilot')
        if args.index==INDEX_P12:
            indices=[('P12',i) for i in range(N_P12)]
            target=dest/'CHUNKS/P12.csv'
        else:
            lo=args.index*CHUNK_SIZE
            hi=min(N_TEST,lo+CHUNK_SIZE)
            indices=[('TEST',i) for i in range(lo,hi)]
            target=dest/'CHUNKS'/f'TEST_{args.index:02d}.csv'
        if target.exists():raise FileExistsError(target)
        rows=[]
        for kind,i in indices:
            try:
                row=run_selected(kind,i,repo,dataset,p1,p2,producer,mod)
                print('OK',row['point_id'],'ci',row['err_ci_reference_est'],
                      'p',row['err_p_reference_est'],'pass',row['pass_ci_and_pressure'],flush=True)
            except Exception as e:
                row={'kind':kind,'point_id':f'T2000_{i:04d}' if kind=='TEST' else p12_cases(p1,p2)[i]['id'],
                     'status':'ERROR','error_type':type(e).__name__,'error':str(e)}
                print('ERROR',row['point_id'],str(e),flush=True)
            rows.append(row)
        write_csv_exclusive(target,rows)
        print('CHUNK_DONE',args.index,'rows',len(rows),'errors',sum(r['status']!='COMPUTED' for r in rows),flush=True)

if __name__=='__main__':
    main()

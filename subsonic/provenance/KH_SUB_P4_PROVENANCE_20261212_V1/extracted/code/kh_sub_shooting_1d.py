#!/usr/bin/env python3
"""Subsonic P4 spectral shooting using the SHA-pinned supersonic Riccati solver.

The only mathematical modification is constraining cr==0 *during* every
objective evaluation and solving least squares in the single variable ci.
The original DOP853 residual, boundary conditions, TRF settings, parameterization
and five fallback configurations are reused from the frozen supersonic sources.

NO EVALUATION REFERENCE IS LOADED. Scientific acceptance is a separate stage.
The original root plan is read from the bundled, unmodified ROOT_PLAN_V1.json.
The subsonic adaptation ci_upper=1.0 is a **provisional** physical-domain choice
from the historical subsonic P4 interval; its suitability requires a pilot.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
import time
from functools import lru_cache
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p1_riccati_physical_v1 as sup

# Byte-identical to frozen manifest ROOT_PLAN_V1.json > sources and boundary_helper.
SOURCE_SHA = {
    'p1_riccati_physical_v1.py':
        '655695d1fe44b2fd6094292cc587371674a7fc9029751d94943135d93fcad8cf',
    'scripts/evaluation/test_kappa_q_modulus_reconstruction.py':
        '8f73f6377f6b7ae52316345f358f7446a0dd657ce540caad35295ee477af89ed',
}
# Frozen supersonic root settings (ROOT_PLAN_V1, nearest-anchor ROOT_PLAN).
REQUIRED_SUP_CFG = {
    'ci_factor': 100.0, 'ci_floor': 1e-12, 'ci_upper': .2,
    'cr_half_width': .2, 'direct_ci_scale_floor': 1e-4,
    'direct_ci_switch': .001, 'linear_ci_diff_step': .001,
    'log_ci_diff_step': .0001, 'max_nfev': 100,
    'method': 'DOP853', 'optimizer_ftol': 1e-11,
    'optimizer_gtol': 1e-11, 'optimizer_xtol': 1e-11,
    'root_tolerance': 1e-8,
}
EXPECTED_FALLBACKS = [
    ('nominal', 20.0, 1.0, .50, 1e-9, 1e-11),
    ('strict_L30', 30.0, 1.0, .25, 1e-10, 1e-12),
    ('strict_L40', 40.0, 1.0, .20, 1e-11, 1e-13),
    ('strict_L30_y0p5', 30.0, .5, .20, 1e-11, 1e-13),
    ('strict_L30_y1p5', 30.0, 1.5, .20, 1e-11, 1e-13),
]


def sha256(p: Path) -> str:
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''):
            h.update(b)
    return h.hexdigest()


@lru_cache(maxsize=1)
def assert_provenance() -> dict[str, Any]:
    for name,expected in SOURCE_SHA.items():
        path = HERE/name
        assert path.is_file(), f'Missing upstream source: {name}'
        assert sha256(path)==expected, f'Upstream source hash mismatch: {name}'
    plan=HERE/'ROOT_PLAN_V1.json'
    assert plan.is_file(), 'Missing frozen ROOT_PLAN_V1.json'
    assert sha256(plan)=='468cd0bd2154ec363090db33f60f9533fb542bd2e3af09a5507d9e239b4c250f', 'Frozen ROOT_PLAN_V1 SHA mismatch'
    data=json.loads(plan.read_text())
    cfg=data['root_config']
    assert cfg==REQUIRED_SUP_CFG, f'Frozen supersonic root config changed: {cfg}'
    fallbacks=[tuple(asdict(x).values()) for x in sup.fallback_settings(cfg)]
    assert fallbacks==EXPECTED_FALLBACKS, f'Frozen fallback mismatch: {fallbacks}'
    return {'root_plan_sha256':sha256(plan), 'original_config':cfg,
            'source_sha256':SOURCE_SHA.copy(), 'fallbacks':EXPECTED_FALLBACKS}


def sub_config() -> dict[str, Any]:
    d=assert_provenance()['original_config'].copy()
    # Only physics-specific bound changed. cr constraint is enforced by objective.
    d['ci_upper']=1.0
    return d


def validate_point(Mach: float, alpha: float, seed_ci: float, ci_floor: float, ci_max: float):
    if not all(map(math.isfinite, (Mach,alpha,seed_ci))):
        raise ValueError('Nonfinite coordinate or spectral start')
    if not (0 <= Mach < 1 and alpha > 0):
        raise ValueError('Expected stationary subsonic 0<=Mach<1 and alpha>0')
    if not (seed_ci > 0):
        raise ValueError('The spectral initial guess must be strictly positive')
    if not (ci_floor>0 and ci_max>ci_floor):
        raise ValueError('Unphysical global ci bounds')


def root_once(*, Mach:float, alpha:float, seed_ci:float,
              settings:sup.SolverSettings, parameterization:str,
              cfg:dict[str,Any]) -> dict[str,Any]:
    """One 1D TRF optimization, using exactly the upstream 2-component mismatch."""
    ci_floor=float(cfg['ci_floor']); ci_max=float(cfg['ci_upper'])
    ci_factor=float(cfg['ci_factor'])
    if parameterization=='log_ci':
        lo=max(ci_floor,seed_ci/ci_factor)
        hi=min(ci_max,max(seed_ci*ci_factor,seed_ci+0.001))
        if hi<=lo:
            hi=min(ci_max,lo*10.0)
        if hi<=lo:
            raise ValueError('Degenerate ci bounds in log_ci')
        # Same upstream x0 clipping; SciPy moves exact endpoints into bounds.
        z0=math.log(float(np.clip(seed_ci,lo,hi)))
        lower,upper=math.log(lo),math.log(hi)
        scale=1.0; diff_step=float(cfg['log_ci_diff_step'])
    elif parameterization=='linear_ci':
        scale=max(seed_ci,float(cfg['direct_ci_scale_floor']))
        lo=ci_floor
        hi=min(ci_max,max(seed_ci*ci_factor,float(cfg['direct_ci_switch'])*5.0))
        if hi<=lo:
            raise ValueError('Degenerate ci bounds in linear_ci')
        lower,upper=lo/scale,hi/scale
        z0=float(np.clip(seed_ci/scale,lower,upper))
        diff_step=float(cfg['linear_ci_diff_step'])
    else:
        raise ValueError(f'Unsupported parameterization {parameterization}')

    objective=sup.RootObjective(Mach=Mach,alpha=alpha,settings=settings,
       method=cfg['method'],parameterization=parameterization,
       direct_ci_scale=scale)

    def residual(z):
        # HARD CONSTRAINT: no free cr parameter and never a posteriori projection.
        return objective(np.asarray([0.0,float(z[0])],dtype=float))

    x=least_squares(residual, x0=np.asarray([z0],float),
        bounds=(np.asarray([lower]),np.asarray([upper])),
        method='trf',jac='3-point',diff_step=diff_step,x_scale=1.0,
        xtol=float(cfg['optimizer_xtol']),ftol=float(cfg['optimizer_ftol']),
        gtol=float(cfg['optimizer_gtol']),max_nfev=int(cfg['max_nfev']),
        verbose=0)
    # Certification uses a fresh residual evaluation at the obtained root.
    mism=residual(x.x)
    cr,ci=objective.unpack(np.asarray([0.0,float(x.x[0])]))
    norm=float(np.linalg.norm(mism))
    active_lower=(float(x.x[0])-lower) <= 1e-7*max(1.0,abs(lower))
    active_upper=(upper-float(x.x[0])) <= 1e-7*max(1.0,abs(upper))
    certified=bool(math.isfinite(norm) and norm<=float(cfg['root_tolerance'])
          and ci>ci_floor and ci<=ci_max and not active_lower and not active_upper
          and cr==0.0)
    return {'Mach':Mach,'alpha':alpha,'cr':cr,'ci':ci,'omega_i':alpha*ci,
        'delta_kappa':float(mism[0]),'delta_q':float(mism[1]),
        'residual_norm':norm,'numerically_certified':certified,
        'parameterization':parameterization,'settings_name':settings.name,
        'extent':settings.extent,'matching_y':settings.matching_y,
        'max_step':settings.max_step,'rtol':settings.rtol,'atol':settings.atol,
        'optimizer_success':bool(x.success),'optimizer_status':int(x.status),
        'optimizer_message':str(x.message),'optimizer_nfev':int(x.nfev),
        'objective_calls':int(objective.count),
        'integration_failures':int(objective.integration_failures),
        'active_lower_ci':bool(active_lower),'active_upper_ci':bool(active_upper),
        'ci_lower':lo,'ci_upper':hi,'seed_cr':0.0,'seed_ci':seed_ci,
        'cost':float(x.cost)}


def solve(*,Mach:float,alpha:float,seed_ci:float,
          max_fallbacks:int|None=None) -> dict[str,Any]:
    cfg=sub_config(); floor=cfg['ci_floor']; ceiling=cfg['ci_upper']
    validate_point(Mach,alpha,seed_ci,floor,ceiling)
    # Clamp the seed only when outside the admissible physical interval.
    eps=max(1e-10,2.0e-8*ceiling)
    effective_ci=float(np.clip(seed_ci,floor+eps,ceiling-eps))
    preferred=sup.solver_parameterization(effective_ci,cfg)
    parameterizations=[preferred]
    if preferred=='log_ci' and effective_ci<=5*cfg['direct_ci_switch']:
        parameterizations.append('linear_ci')
    fallbacks=sup.fallback_settings(cfg)
    if max_fallbacks is not None:
        if max_fallbacks<1 or max_fallbacks>len(fallbacks):
            raise ValueError('max_fallbacks outside 1..5')
        fallbacks=fallbacks[:max_fallbacks]
    t0=time.perf_counter(); attempts=[]; selected=None
    for setting in fallbacks:
        for parameterization in parameterizations:
            try:
                rec=root_once(Mach=Mach,alpha=alpha,seed_ci=effective_ci,
                     settings=setting,parameterization=parameterization,cfg=cfg)
                rec['exception']=None
            except (ValueError,RuntimeError,ArithmeticError,FloatingPointError) as exc:
                rec={'settings_name':setting.name,'parameterization':parameterization,
                     'numerically_certified':False,'exception':f'{type(exc).__name__}: {exc}',
                     'optimizer_nfev':None,'objective_calls':None,'integration_failures':None}
            attempts.append(rec)
            if rec['numerically_certified']:
                selected=rec;break
        if selected is not None:break
    elapsed=time.perf_counter()-t0
    return {'Mach':Mach,'alpha':alpha,'seed_ci_raw':seed_ci,
            'seed_ci_effective':effective_ci,
            'seed_projected':bool(effective_ci!=seed_ci),
            'cr_hard_fixed':0.0,
            'root_certified':selected is not None,
            'root':selected,'attempts':attempts,'n_fallback_optimizations':len(attempts),
            'objective_calls':sum((a.get('objective_calls') or 0) for a in attempts),
            'integration_failures':sum((a.get('integration_failures') or 0) for a in attempts),
            'solve_total_s':elapsed,
            'scientific_success':None,
            'modal_certified':None}


def read_input(path:Path) -> list[dict[str,Any]]:
    if not path.is_file() or path.is_symlink():
        raise ValueError('Input CSV missing or symlink')
    with path.open(newline='') as f:
        reader=csv.DictReader(f)
        required=['point_id','Mach','alpha','seed_ci']
        if reader.fieldnames!=required:
            raise ValueError(f'Require EXACT headers {required}; never pass reference columns')
        rows=list(reader)
    if not rows:
        raise ValueError('No rows')
    ids=[r['point_id'] for r in rows]
    if len(set(ids))!=len(ids) or any(not x for x in ids):
        raise ValueError('Missing or duplicated point IDs')
    for r in rows:
        r['Mach']=float(r['Mach']);r['alpha']=float(r['alpha']);r['seed_ci']=float(r['seed_ci'])
    return rows


def write_run(out:Path,rows:list[dict[str,Any]],kind:str, input_hash:str|None=None):
    if out.exists() or out.is_symlink():
        raise FileExistsError('Refusing to overwrite result folder '+str(out))
    # New versioned output only. No scientific source directory is touched.
    out.mkdir(parents=True,exist_ok=False)
    cfg=sub_config()
    meta={'kind':kind,'classification':'SPECTRAL_ONLY_C1',
          'source_checks':assert_provenance(),'adapted_config':cfg,
          'subsonic_changes':['cr=0 hard-fixed in objective',
             'only ci optimized with TRF','ci_upper=1 (pilot/provisional)',
             'one-dimensional x_scale=1.0; original two-dimensional cr scale removed'],
          'input_sha256':input_hash,'n_points':len(rows),
          'reference_used_for_root_selection':False,
          'modal_certification_performed':False,
          'scientific_scoring_performed':False}
    (out/'RUN_MANIFEST.json').write_text(json.dumps(meta,indent=2,sort_keys=True)+'\n')
    final=out/'SPECTRAL_RESULTS.jsonl';tmp=out/'SPECTRAL_RESULTS.jsonl.partial'
    try:
        n_ok=0
        with tmp.open('x') as f:
            for i,r in enumerate(rows):
                result=solve(Mach=r['Mach'],alpha=r['alpha'],seed_ci=r['seed_ci'])
                result['point_id']=r['point_id']
                n_ok+=int(result['root_certified'])
                f.write(json.dumps(result,allow_nan=False,sort_keys=True)+'\n')
                f.flush()
                if (i+1)%5==0 or i+1==len(rows):
                    print('PROGRESS',i+1,'/',len(rows),'CERTIFIED',n_ok,flush=True)
        tmp.replace(final)
        (out/'COMPLETE.json').write_text(json.dumps({
           'status':'SPECTRAL_SOLVER_COMPLETED',
           'n_points':len(rows),'n_certified':n_ok,
           'results_sha256':sha256(final)},indent=2)+'\n')
        print('SPECTRAL_C1_COMPLETE',n_ok,'/',len(rows))
    except BaseException:
        print('INCOMPLETE — original inputs untouched; inspect partial results in',out,file=sys.stderr)
        raise


def random_plan(points_csv:Path,out_csv:Path):
    if out_csv.exists() or out_csv.is_symlink():
        raise FileExistsError(out_csv)
    with points_csv.open(newline='') as f:
        reader=csv.DictReader(f)
        if reader.fieldnames!=['point_id','Mach','alpha']:
            raise ValueError('Expected coordinate CSV: point_id,Mach,alpha')
        points=list(reader)
    if len({r['point_id'] for r in points})!=len(points):
        raise ValueError('Duplicate point IDs')
    import hashlib
    with out_csv.open('x',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['campaign_seed','point_id','Mach','alpha','seed_ci'])
        for seed in (11939,24471,39077):
            for row in points:
                payload=f'S4AB_4METHODS_V1|random_seeded|{seed}|{row["point_id"]}'.encode()
                value=int.from_bytes(hashlib.sha256(payload).digest()[:8],'little')
                rng=np.random.default_rng(value)
                rng.uniform(.02,.60) # advance exactly as frozen sup random initializer
                z=np.exp(rng.uniform(math.log(1e-4),math.log(.15)))/.2
                # normalized z∈[0.0005,0.75], adapted ci_upper=1.0
                writer.writerow([seed,row['point_id'],row['Mach'],row['alpha'],format(z,'.17g')])
    print('RANDOM_PLAN_PROPOSED — do not use for final benchmark before fixing distribution')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--mode',choices=['preflight','point','batch','random-plan'],required=True)
    ap.add_argument('--Mach',type=float)
    ap.add_argument('--alpha',type=float)
    ap.add_argument('--seed-ci',type=float)
    ap.add_argument('--input-csv',type=Path)
    ap.add_argument('--out',type=Path)
    ap.add_argument('--start',type=int,default=0)
    ap.add_argument('--limit',type=int)
    a=ap.parse_args()
    if a.mode=='preflight':
        meta=assert_provenance()
        print('PINN_TRAINING_UNTOUCHED')
        print('FROZEN_UPSTREAM_SHA_PASS')
        print('FALLBACKS_FIVE_PASS')
        print('SUP_ROOT_CFG',json.dumps(meta['original_config'],sort_keys=True))
        print('SUB_CI_MAX',sub_config()['ci_upper'])
        print('CR_HARD_FIXED_ZERO')
        print('PREFLIGHT_PASS')
    elif a.mode=='random-plan':
        if a.input_csv is None or a.out is None:ap.error('input-csv and out required')
        random_plan(a.input_csv,a.out)
    elif a.mode=='point':
        if None in (a.Mach,a.alpha,a.seed_ci) or a.out is None:
            ap.error('Mach alpha seed-ci out required')
        write_run(a.out,[{'point_id':'PILOT_0000','Mach':a.Mach,
                      'alpha':a.alpha,'seed_ci':a.seed_ci}],kind='pilot_point')
    else:
        if a.input_csv is None or a.out is None:ap.error('input-csv and out required')
        points=read_input(a.input_csv)
        if a.start<0 or a.start>=len(points):ap.error('invalid --start')
        subset=points[a.start:a.start+a.limit] if a.limit is not None else points[a.start:]
        if not subset: ap.error('empty selected range')
        write_run(a.out,subset,kind='batch',input_hash=sha256(a.input_csv))

if __name__=='__main__':
    main()

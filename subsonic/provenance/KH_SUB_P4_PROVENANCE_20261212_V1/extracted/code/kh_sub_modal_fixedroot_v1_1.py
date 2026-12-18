#!/usr/bin/env python3
"""Fixed-root nominal/strict subsonic mode reconstruction without TEST references.

V1_1: evaluate only the strictly increasing central numerical grid; the
unchanged upstream analytic tails may legitimately have zero length.

Uses the SHA-identical supersonic modal reconstruction source, with its gamma_rhs
provided by a minimal adapter to the SHA-identical p1_riccati_physical_v1.py.
The diagnostic thresholds reflect the harmonization brief, NOT a certification
that every aspect of the upstream v2 modal certifier is reproduced.
"""
import argparse
import hashlib
import json
from pathlib import Path
import math

import numpy as np
import pandas as pd

from kh_sub_shooting_1d import assert_provenance, sha256, HERE
from scripts.evaluation.solve_reconstruct_dense_supersonic_modes import reconstruct_mode

MODAL_SHA='ce5713e67e07e1284eccb2411407289f7a3871b9c55604b404d92afc3cb945c2'
MODAL_PLAN_SHA='232bb5e3969aae5e094c00ab8b6debeb7fca3bc695ee3420021ec2f31a0e2d58'


def modal_settings():
    assert_provenance()
    p=HERE/'scripts/evaluation/solve_reconstruct_dense_supersonic_modes.py'
    assert sha256(p)==MODAL_SHA, 'Frozen supersonic reconstruction source mismatch'
    p=HERE/'MODAL_PLAN_V1.json'
    assert sha256(p)==MODAL_PLAN_SHA, 'Frozen modal plan mismatch'
    plan=json.loads(p.read_text())
    settings=plan['runtime']['modal_settings']
    assert [s['id'] for s in settings]==['modal_nominal','modal_strict']
    return settings


def interp(grid,y,z):
    return np.interp(grid,y,z.real)+1j*np.interp(grid,y,z.imag)


def fields(arr):
    # The upstream supersonic reconstructor appends analytic tails. If the
    # pressure is already below the tail tolerance at +/-extent, a tail has
    # zero length and its 300 coordinates are repeated. These coordinates
    # must not enter interpolation on the central evaluation window.
    # This change does not modify the upstream reconstruction or modal data.
    y_all=np.asarray(arr['y'],float)
    region=np.asarray(arr['region'])
    p_all=np.asarray(arr['p_real'],float)+1j*np.asarray(arr['p_imag'],float)
    gamma_all=np.asarray(arr['kappa'],float)+1j*np.asarray(arr['q'],float)
    if not (y_all.ndim==region.ndim==p_all.ndim==gamma_all.ndim==1
            and len(y_all)==len(region)==len(p_all)==len(gamma_all)):
        raise ValueError('Inconsistent native modal arrays')
    interior=(region==0)  # Only the numerical region, never analytic tails.
    y=y_all[interior]
    p=p_all[interior]
    gamma=gamma_all[interior]
    dp=gamma*p
    if len(y)<2 or not np.all(np.isfinite(y)) or not np.all(np.diff(y)>0):
        raise ValueError('Invalid central numerical modal grid')
    if y[0]>-12 or y[-1]<12:
        raise ValueError('Numerical modal support does not cover [-12,12]')
    if not all(np.isfinite(v).all() for v in (p.real,p.imag,dp.real,dp.imag)):
        raise ValueError('Nonfinite central numerical modal data')
    grid=np.linspace(-12,12,241)
    return grid,interp(grid,y,p),interp(grid,y,dp)


def reconstruct_one(root):
    if not root.get('numerically_certified'):
        raise ValueError('Modal reconstruction requires a certified spectral root')
    if root.get('cr')!=0.0:
        raise ValueError('Subsonic root has nonzero cr')
    M=float(root['Mach']); alpha=float(root['alpha']);ci=float(root['ci'])
    if not (0<=M<1 and alpha>0 and ci>0):
        raise ValueError('Invalid subsonic root physical domain')
    settings=modal_settings()
    row=pd.Series({'alpha':alpha,'cr':0.0,'ci':ci,'matching_y':float(root['matching_y'])})
    outputs={}
    for setting in settings:
        cfg=dict(setting,id=setting['id'],method='DOP853',tail_tolerance=1e-6,
                 analytic_tail_points=300)
        arr,meta=reconstruct_mode(row=row,Mach=M,config=cfg)
        grid,p,dp=fields(arr)
        outputs[setting['id']]=(grid,p,dp,meta)
    grid,pnom,dpnom,meta_nom=outputs['modal_nominal']
    _,pstrict,dpstrict,meta_strict=outputs['modal_strict']
    denom=np.vdot(pnom,pnom)
    if abs(denom)<=1e-30 or np.linalg.norm(pstrict)<=1e-14:
        raise ValueError('Degenerate pressure mode')
    scalar=np.vdot(pnom,pstrict)/denom
    rel=float(np.linalg.norm(scalar*pnom-pstrict)/np.linalg.norm(pstrict))
    # Subsonic C1 numerical certification: no reference-mode comparisons.
    # The full historical S8-v2 certifier must still be reconciled before P4 production.
    checks={
        'fixed_cr_zero':root['cr']==0.0,
        'spectral_norm_le_1e-8':float(root['residual_norm'])<=1e-8,
        'modal_nominal_gamma_mismatch_le_1e-6':float(meta_nom['gamma_mismatch_at_match'])<=1e-6,
        'modal_strict_gamma_mismatch_le_1e-6':float(meta_strict['gamma_mismatch_at_match'])<=1e-6,
        'modal_nominal_strict_pressure_rel_l2_le_1e-3':rel<=1e-3,
        'decay_exponents_positive':min(meta_nom['mu_left'],meta_nom['mu_right'],
              meta_strict['mu_left'],meta_strict['mu_right'])>0,
        'farfield_amplitude_nominal_le_1e-5':max(meta_nom['left_far_amplitude'],
              meta_nom['right_far_amplitude'])<=1e-5,
        'farfield_amplitude_strict_le_1e-5':max(meta_strict['left_far_amplitude'],
              meta_strict['right_far_amplitude'])<=1e-5,
    }
    diagnostics={'Mach':M,'alpha':alpha,'cr':0.0,'ci':ci,'checks':checks,
       'provisional_modal_pass':all(checks.values()),
       'nominal_strict_rel_l2':rel,'nominal_mismatch':meta_nom['gamma_mismatch_at_match'],
       'strict_mismatch':meta_strict['gamma_mismatch_at_match'],
       'reference_used_for_reconstruction':False,
       'v2_full_historical_certification':None,
       'scientific_success':None}
    arrays={'y':grid,'p_real':pstrict.real,'p_imag':pstrict.imag,
            'dp_real':dpstrict.real,'dp_imag':dpstrict.imag}
    return diagnostics,arrays


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root-results',required=True,type=Path,
             help='SPECTRAL_RESULTS.jsonl from kh_sub_shooting_1d.py')
    ap.add_argument('--out',required=True,type=Path)
    a=ap.parse_args()
    if a.out.exists():
        ap.error('Refusing to overwrite an existing output directory')
    cfg=modal_settings()
    lines=a.root_results.read_text().splitlines()
    if not lines:
        ap.error('Root-results file is empty')
    rows=[json.loads(line) for line in lines]
    a.out.mkdir(parents=True,exist_ok=False)
    (a.out/'modes').mkdir()
    records=[]
    for i,r in enumerate(rows):
        rec={'point_id':r['point_id'],'root_certified':bool(r['root_certified'])}
        if r['root_certified']:
            try:
                diag,arr=reconstruct_one(r['root'])
                file=a.out/'modes'/f'fixedroot_{i:05d}.npz'
                np.savez_compressed(file,**arr)
                rec.update({'status':'MODAL_DIAGNOSTIC_COMPUTED',
                            'diagnostics':diag,'mode_file':str(file.name),
                            'mode_sha256':sha256(file)})
            except Exception as e:
                rec.update({'status':'MODAL_DIAGNOSTIC_FAILED',
                            'exception':f'{type(e).__name__}: {e}'})
        else:
            rec['status']='NO_CERTIFIED_SPECTRAL_ROOT'
        records.append(rec)
        print('MODE',i+1,len(rows),rec['status'],flush=True)
    path=a.out/'MODAL_DIAGNOSTICS.json'
    path.write_text(json.dumps(records,indent=2,allow_nan=False))
    (a.out/'COMPLETE.json').write_text(json.dumps({
       'status':'MODAL_DIAGNOSTICS_COMPLETED_NOT_FINAL_CERTIFIED',
       'n_rows':len(rows),'n_success':sum(r['status']=='MODAL_DIAGNOSTIC_COMPUTED' for r in records),
       'sha256':sha256(path),'modal_plan_settings':cfg},indent=2))
    print('MODAL_DIAGNOSTICS_COMPLETE (NOT SCIENTIFIC CERTIFICATION)')

if __name__=='__main__':main()

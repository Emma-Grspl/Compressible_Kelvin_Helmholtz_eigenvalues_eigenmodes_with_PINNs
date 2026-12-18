#!/usr/bin/env python3
"""Independent fixed-root numerical witness for selected subsonic modes.
Uses original, hash-pinned modal source. NEVER selects/refines spectral roots.
Reconstruction-only; comparison reads no TEST reference labels.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, math, sys, time
from pathlib import Path
import numpy as np
import pandas as pd


def need(ok,why):
    if not ok: raise RuntimeError('STOP: '+str(why))

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(2*1024*1024),b''):h.update(b)
    return h.hexdigest()

def getjson(p):
    with Path(p).open() as f:return json.load(f)

def dump(p,data):
    with Path(p).open('x') as f:json.dump(data,f,indent=2,allow_nan=False);f.write('\n')

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--base',required=True,type=Path)
    ap.add_argument('--out',required=True,type=Path)
    ap.add_argument('--count-per-config',type=int,default=5)
    a=ap.parse_args()
    base=a.base.resolve();out=a.out.resolve()
    need(a.count_per_config>0,'Need positive count')
    need(out.is_relative_to(base),'Output must remain inside subsonic directory')
    need(not out.exists(),'Refusing to overwrite witness output')
    solver=base/'02_P4/KH_SUB_P4_HARMONIZED_SHOOTING_C1_V1'
    need((solver/'kh_sub_modal_fixedroot_v1_1.py').is_file(),'Missing corrected fixed-root solver')
    sys.path.insert(0,str(solver))
    from kh_sub_modal_fixedroot_v1_1 import modal_settings, fields, reconstruct_mode
    settings=modal_settings()
    cfgs={x['id']:dict(x,id=x['id'],method='DOP853',tail_tolerance=1e-6,analytic_tail_points=300) for x in settings}
    need(set(cfgs)=={'modal_nominal','modal_strict'},'Unexpected modes')
    rootp=base/'02_P4/KH_SUB_P4_PINN_TRF_MODAL_V1_20261210'
    runs=[(f'N{b}_seed{s}',rootp/'SPECTRAL',rootp/'MODAL') for b in (680,720,800) for s in (1234,2345,3456)]
    runs += [(str(s),base/'02_P4/KH_SUB_P4_RANDOM_LOG_TRF_V1_20261210',base/'02_P4/KH_SUB_P4_RANDOM_LOG_MODAL_V1_1_20261210') for s in (11939,24471,39077)]
    samples=[]
    for config,sroot,mroot in runs:
        certified=[]
        for chunk in range(20):
            spec=sroot/'chunks'/config/f'chunk_{chunk:02d}'/'SPECTRAL_RESULTS.jsonl'
            with spec.open() as f:
                for j,line in enumerate(f):
                    if not line.strip():continue
                    rec=json.loads(line)
                    if rec['root_certified']:
                        certified.append((chunk*100+j,rec['root']))
        need(certified,f'No certified root for {config}')
        # Index-based deterministic sampling across the full TEST domain,
        # including failure-adjacent and near-boundary values when available.
        positions=sorted(set(round(i*(len(certified)-1)/max(1,a.count_per_config-1)) for i in range(a.count_per_config)))
        for ix in positions:
            index,root=certified[ix]
            samples.append((config,sroot,mroot,index,root))
    out.mkdir(parents=True,exist_ok=False)
    report=[];discrepancies=[]
    for idx,(config,sroot,mroot,i,root) in enumerate(samples):
        chunk=i//100;offset=i%100;tid=f'T2000_{i:04d}'
        p=mroot/'chunks'/config/f'chunk_{chunk:02d}'/'MODAL_DIAGNOSTICS.json'
        d=getjson(p)[offset]
        need(d['point_id']==tid and d['status']=='MODAL_DIAGNOSTIC_COMPUTED',f'Unexpected original modal row {config} {tid}')
        old=d['diagnostics'];need(old.get('reference_used_for_reconstruction') is False,'Reference contamination')
        row=pd.Series({'alpha':float(root['alpha']),'cr':0.0,'ci':float(root['ci']),
          'matching_y':float(root['matching_y'])})
        M=float(root['Mach']);t0=time.perf_counter()
        arrays={};metas={}
        for key in ('modal_nominal','modal_strict'):
            arr,meta=reconstruct_mode(row=row,Mach=M,config=cfgs[key])
            y,pv,qv=fields(arr)
            arrays[key]=(y,pv,qv);metas[key]=meta
        elapsed=time.perf_counter()-t0
        yn,pn,qn=arrays['modal_nominal'];ys,ps,qs=arrays['modal_strict']
        need(np.array_equal(yn,ys),'Nominal and strict grids differ')
        z=np.vdot(pn,ps)/np.vdot(pn,pn)
        rel=float(np.linalg.norm(z*pn-ps)/np.linalg.norm(ps))
        nom=metas['modal_nominal'];strict=metas['modal_strict']
        checks={
          'fixed_cr_zero':float(root['cr'])==0.0,
          'spectral_norm_le_1e-8':float(root['residual_norm'])<=1e-8,
          'modal_nominal_gamma_mismatch_le_1e-6':float(nom['gamma_mismatch_at_match'])<=1e-6,
          'modal_strict_gamma_mismatch_le_1e-6':float(strict['gamma_mismatch_at_match'])<=1e-6,
          'modal_nominal_strict_pressure_rel_l2_le_1e-3':rel<=1e-3,
          'decay_exponents_positive':min(nom['mu_left'],nom['mu_right'],strict['mu_left'],strict['mu_right'])>0,
          'farfield_amplitude_nominal_le_1e-5':max(nom['left_far_amplitude'],nom['right_far_amplitude'])<=1e-5,
          'farfield_amplitude_strict_le_1e-5':max(strict['left_far_amplitude'],strict['right_far_amplitude'])<=1e-5
        }
        need(set(checks)==set(old['checks']),'Source C1 numeric schema changed')
        matches=all(checks[k] is old['checks'][k] for k in checks)
        r={'config':config,'test_id':tid,'elapsed_s_two_reconstructions_sample':elapsed,
          'computed_checks_match_frozen':matches,
          'nominal_mismatch_raw':float(nom['gamma_mismatch_at_match']),
          'strict_mismatch_raw':float(strict['gamma_mismatch_at_match']),
          'nominal_strict_pressure_rel_l2':rel,
          'mu_left_nominal':float(nom['mu_left']),'mu_right_nominal':float(nom['mu_right']),
          'mu_left_strict':float(strict['mu_left']),'mu_right_strict':float(strict['mu_right']),
          'far_left_nominal':float(nom['left_far_amplitude']),
          'far_right_nominal':float(nom['right_far_amplitude']),
          'far_left_strict':float(strict['left_far_amplitude']),
          'far_right_strict':float(strict['right_far_amplitude'])}
        for k,v in checks.items():r[k]=v
        if not matches:discrepancies.append({'config':config,'test_id':tid,'stored':old['checks'],'recomputed':checks})
        report.append(r)
        print('FIXED_ROOT_WITNESS',idx+1,'/',len(samples),config,tid,'NUMERIC_FLAGS_MATCH',matches,flush=True)
    with (out/'RAW_NUMERIC_WITNESSES.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(report[0]));w.writeheader();w.writerows(report)
    dump(out/'DISCREPANCIES.json',discrepancies)
    conclusion={'status':'SAMPLE_PASS' if not discrepancies else 'SAMPLE_FAIL','n_samples':len(report),
      'n_flag_discrepancies':len(discrepancies),'median_two_mode_elapsed_s':float(np.median([r['elapsed_s_two_reconstructions_sample'] for r in report])),
      'strictness':'Deterministic sampled re-integrations at FROZEN eigenvalues, no shooting, no TEST reference labels',
      'limit':'Sample validates numeric checks only on sampled modes; does not establish all 22581 raw checks nor the historical full certifier equivalence; timing is sampling only.'}
    dump(out/'REPORT.json',conclusion)
    dump(out/'OUTPUT_SHA256.json',{x.name:sha(x) for x in out.iterdir() if x.is_file() and x.name!='OUTPUT_SHA256.json'})
    print('SAMPLE_WITNESS_COMPLETE',conclusion,flush=True)

if __name__=='__main__':main()

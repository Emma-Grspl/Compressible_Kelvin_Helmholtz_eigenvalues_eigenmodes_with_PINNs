#!/usr/bin/env python3
"""T2 subsonic fixed-root timing: prepare (no science), smoke, or pilot.
No historical writes, no shooting, no TEST reference-mode loading.
"""
import argparse
import copy
import csv
import hashlib
import importlib
import json
import math
import os
import platform
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

SOURCES = {
    'kh_sub_shooting_1d.py': 'd4e51272fa5eb70e4cd828c2b959e72c7f687435a3978474174ebed03bc1bad0',
    'kh_sub_modal_fixedroot_v1_1.py': 'b7345620b58ed9a14c3bf07a7238897e5bf6afaf06539b4f804638bbc48e2118',
    'p1_riccati_physical_v1.py': '655695d1fe44b2fd6094292cc587371674a7fc9029751d94943135d93fcad8cf',
    'scripts/evaluation/solve_reconstruct_dense_supersonic_modes.py': 'ce5713e67e07e1284eccb2411407289f7a3871b9c55604b404d92afc3cb945c2',
    'MODAL_PLAN_V1.json': '232bb5e3969aae5e094c00ab8b6debeb7fca3bc695ee3420021ec2f31a0e2d58',
}
TABLES = {
    'PINN_SEEDED': ('PINN_SEEDED_SHOOTING_BY_POINT.csv', 'e7fc9f68dc42b50667dea956c3b2f9679d9a05a9865eb7c8040ce06b325c4e6c'),
    'RANDOM': ('RANDOM_SEEDED_SHOOTING_BY_POINT.csv', '555e596e0e9bd8a9b1cd65f48cdd103ee492621a6eafd0e485345713702d460f'),
}
CHECKS = {'fixed_cr_zero','spectral_norm_le_1e-8','modal_nominal_gamma_mismatch_le_1e-6','modal_strict_gamma_mismatch_le_1e-6','modal_nominal_strict_pressure_rel_l2_le_1e-3','decay_exponents_positive','farfield_amplitude_nominal_le_1e-5','farfield_amplitude_strict_le_1e-5'}
FIELD_RTOL = 1e-7  # proposed replay gate, not a physical acceptance criterion
DIAG_ATOL = 1e-9


def require(condition, msg):
    if not condition:
        raise RuntimeError(msg)


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def locked(p, expected):
    require(Path(p).is_file(), f'missing: {p}')
    got = sha(p)
    require(got == expected, f'SHA mismatch: {p}: {got} != {expected}')
    return got


def jsonwrite(p, obj):
    with Path(p).open('x') as f:
        json.dump(obj, f, indent=2, allow_nan=False, sort_keys=True)
        f.write('\n')


def getbase():
    return Path(os.environ['WORK']) / 'KH_SUBSONIC/02_P4'


def source_root():
    return getbase() / 'KH_SUB_P4_HARMONIZED_SHOOTING_C1_V1'


def source_check(src):
    for rel, digest in SOURCES.items():
        locked(src / rel, digest)
    return SOURCES.copy()


def groups(base):
    hybrid = base / 'KH_SUB_P4_PINN_TRF_MODAL_V1_20261210'
    for n in (680,720,800):
        for s in (1234,2345,3456):
            yield 'PINN_SEEDED', f'N{n}_seed{s}', hybrid/'SPECTRAL', hybrid/'MODAL', 2000
    for s, n in [(11939,1535),(24471,1548),(39077,1498)]:
        yield 'RANDOM', str(s), base/'KH_SUB_P4_RANDOM_LOG_TRF_V1_20261210', base/'KH_SUB_P4_RANDOM_LOG_MODAL_V1_1_20261210', n


def evenly(rows, n):
    if n <= 0 or not rows:
        return []
    if n >= len(rows):
        return rows
    if n == 1:
        return [rows[len(rows)//2]]
    return [rows[round(i*(len(rows)-1)/(n-1))] for i in range(n)]


def select(rows, n=64):
    """Deterministic pilot coverage, NOT a probability sample for final population means."""
    require(len(rows) >= n, 'insufficient roots')
    picked = {}
    def add(r, reason):
        if r['point_id'] not in picked and len(picked) < n:
            picked[r['point_id']] = dict(r, selection_reason=reason)
    # Cover accepted settings/parameterizations, including rare categories.
    bins = defaultdict(list)
    for r in rows:
        bins[(r['root']['settings_name'],r['root']['parameterization'])].append(r)
    require(len(bins) <= n, 'too many fallback categories')
    for key in sorted(bins):
        a = sorted(bins[key], key=lambda r:(r['objective_calls'], r['point_id']))
        add(a[len(a)//2], 'accepted_settings_parameterization')
    # Include the most difficult archived root searches; no new timing used.
    ranked = sorted(rows, key=lambda r:(r['objective_calls'],r['n_fallback_optimizations'],r['point_id']))
    for r in ranked[-8:]: add(r, 'historical_objective_calls_upper_tail')
    for r in evenly(ranked, 16): add(r, 'historical_objective_calls_quantile')
    # Four Mach strata, ordered within by eta, cover the parameter plane.
    spatial = sorted(rows, key=lambda r:(r['root']['Mach'],r['point_id']))
    for i in range(4):
        block = spatial[i*len(spatial)//4:(i+1)*len(spatial)//4]
        block.sort(key=lambda r:(r['root']['alpha']/math.sqrt(1-r['root']['Mach']**2),r['point_id']))
        for r in evenly(block,4): add(r, 'Mach_eta_stratified')
    rest = sorted((r for r in rows if r['point_id'] not in picked), key=lambda r:r['point_id'])
    for r in evenly(rest,n-len(picked)): add(r, 'point_id_coverage')
    require(len(picked)==n, f'selection size {len(picked)} != {n}')
    require(set((r['root']['settings_name'],r['root']['parameterization']) for r in picked.values()) == set(bins), 'fallback coverage failure')
    return sorted(picked.values(), key=lambda r:r['point_id'])


def prepare(out):
    base, src = getbase(), source_root()
    source_check(src)
    by_table = {}
    for method, (name,digest) in TABLES.items():
        p = base/'P4_SCIENTIFIC_SCORING_C1_V1_20261210'/name
        locked(p,digest)
        with p.open(newline='') as f: rows = list(csv.DictReader(f))
        index = {(r['config'], r['test_id']):r for r in rows}
        require(len(index)==len(rows)==(18000 if method=='PINN_SEEDED' else 6000), f'table cardinality: {method}')
        by_table[method] = index
    selected, inventory, counts = [], [], []
    for method, config, sb, mb, expected in groups(base):
        roots, seen = [], set()
        for chunk in range(20):
            rel = Path('chunks')/config/f'chunk_{chunk:02d}'
            sp = sb/rel/'SPECTRAL_RESULTS.jsonl'; mp = mb/rel/'MODAL_DIAGNOSTICS.json'; cp = mp.parent/'COMPLETE.json'
            spec = [json.loads(l) for l in sp.read_text().splitlines() if l.strip()]
            modal = json.loads(mp.read_text()); receipt = json.loads(cp.read_text())
            sh, mh, ch = sha(sp), sha(mp), sha(cp)
            require(len(spec)==len(modal)==receipt.get('n_rows')==100 and receipt.get('sha256')==mh, f'packet receipt {mp}')
            md = {str(r['point_id']):r for r in modal}
            require(len(md)==100 and set(md)=={str(r['point_id']) for r in spec}, f'packet IDs {sp}')
            inventory.append({'spectral':str(sp),'spectral_sha256':sh,'modal':str(mp),'modal_sha256':mh,'complete':str(cp),'complete_sha256':ch})
            for r in spec:
                pid = str(r['point_id']); require(pid not in seen, f'duplicate {config}/{pid}'); seen.add(pid)
                t = by_table[method].pop((config,pid)); m = md[pid]; flag = r['root_certified']
                require(type(flag) is bool and flag is m['root_certified'] and flag==(t['root_certified'].lower()=='true'), f'root flag {config}/{pid}')
                if not flag:
                    require(m['status']=='NO_CERTIFIED_SPECTRAL_ROOT', f'no-root modal status {config}/{pid}'); continue
                root = r['root']; d = m['diagnostics']
                for k in ('Mach','alpha','cr','ci','matching_y','extent','rtol','atol','max_step','residual_norm','delta_kappa','delta_q'):
                    require(math.isfinite(float(root[k])), f'root field {config}/{pid}/{k}')
                require(root['numerically_certified'] is True and root['cr']==0 and 0<=root['Mach']<1 and root['alpha']>0 and root['ci']>0 and 0<=root['residual_norm']<=1e-8, f'root domain {config}/{pid}')
                require(math.isclose(math.hypot(root['delta_kappa'],root['delta_q']),root['residual_norm'],rel_tol=1e-10,abs_tol=1e-16), f'root residual {config}/{pid}')
                require(root['ci']==float(t['ci_pred']) and all(float(root[k])==float(d[k]) for k in ('Mach','alpha','ci','cr')), f'frozen root mismatch {config}/{pid}')
                require(m['status']=='MODAL_DIAGNOSTIC_COMPUTED' and set(d['checks'])==CHECKS and all(v is True for v in d['checks'].values()) and d['provisional_modal_pass'] is True and d['reference_used_for_reconstruction'] is False, f'C1 {config}/{pid}')
                mode = m['mode_file']; require(Path(mode).name==mode, f'invalid mode path {mode}')
                roots.append({'method':method,'config':config,'point_id':pid,'root':root,'objective_calls':r['objective_calls'],'n_fallback_optimizations':r['n_fallback_optimizations'],'historical_solve_s':r['solve_total_s'],'historical_joint_success':t['joint_success'].lower()=='true','spectral_path':str(sp),'spectral_sha256':sh,'modal_path':str(mp),'modal_sha256':mh,'complete_path':str(cp),'complete_sha256':ch,'mode_path':str(mp.parent/'modes'/mode),'mode_sha256':m['mode_sha256'],'diagnostics':d})
        require(len(seen)==2000 and len(roots)==expected, f'population {config} {len(seen)}/{len(roots)}')
        chosen=select(roots)
        for r in chosen: locked(r['mode_path'],r['mode_sha256'])
        selected.extend(chosen)
        counts.append({'method':method,'config':config,'certified':len(roots),'selected':len(chosen),'selected_fallbacks':dict(Counter(r['root']['settings_name']+'/'+r['root']['parameterization'] for r in chosen))})
        print('SELECTION_PASS', method, config, len(roots), len(chosen), flush=True)
    require(all(not x for x in by_table.values()), 'unmatched frozen rows')
    require(len(selected)==768 and len(inventory)==240,'pilot population')
    out.mkdir(parents=True,exist_ok=False)
    jsonwrite(out/'PILOT_MANIFEST.json', {'schema':'KH_T2_PILOT_V1','scope':'subsonic only','selection':'deterministic coverage, not population representative','source_root':str(src),'sources':SOURCES,'script_sha256':sha(__file__),'field_relative_replay_tol':FIELD_RTOL,'diagnostic_abs_replay_tol':DIAG_ATOL,'counts':counts,'inventory':inventory,'selected':selected})
    digest=sha(out/'PILOT_MANIFEST.json'); (out/'SHA256SUMS').write_text(f'{digest}  PILOT_MANIFEST.json\n')
    print('T2_SELECTION_PASS 768/768 MODE_SHA_PASS 768/768')
    print('MANIFEST_SHA256',digest); print('PILOT_DIR',out)
    print('NEW_SCIENTIFIC_COMPUTATIONS: 0\nSLURM_JOBS_SUBMITTED: 0')


def read_manifest(path):
    receipt=path.parent/'SHA256SUMS'; line=receipt.read_text().strip().split()
    require(len(line)==2 and line[1]==path.name, 'manifest receipt')
    digest=locked(path,line[0]); m=json.loads(path.read_text())
    require(m['schema']=='KH_T2_PILOT_V1' and m['sources']==SOURCES and m['script_sha256']==sha(__file__), 'manifest/script version')
    require(len(m['selected'])==768 and len({(r['method'],r['config'],r['point_id']) for r in m['selected']})==768,'manifest size')
    require(m['field_relative_replay_tol']==FIELD_RTOL and m['diagnostic_abs_replay_tol']==DIAG_ATOL,'replay tolerance mismatch')
    return m,digest


def compare(np, r, diag, arr, ref):
    require(set(diag['checks'])==CHECKS and diag['checks']==r['diagnostics']['checks'] and diag['provisional_modal_pass'] is True and diag['reference_used_for_reconstruction'] is False,'C1 mismatch')
    for k in ('Mach','alpha','cr','ci'):
        require(diag[k]==r['root'][k], f'root changed {k}')
    for k in ('nominal_strict_rel_l2','nominal_mismatch','strict_mismatch'):
        require(math.isclose(diag[k],r['diagnostics'][k],rel_tol=FIELD_RTOL,abs_tol=DIAG_ATOL), f'diagnostic replay drift {k}')
    require(set(arr)==set(ref)=={'y','p_real','p_imag','dp_real','dp_imag'}, 'mode schema')
    require(np.array_equal(arr['y'],ref['y']) and np.array_equal(arr['y'],np.linspace(-12,12,241)), 'grid mismatch')
    errors={}
    for field in ('p','dp'):
        a=np.asarray(arr[field+'_real'])+1j*np.asarray(arr[field+'_imag']); b=np.asarray(ref[field+'_real'])+1j*np.asarray(ref[field+'_imag'])
        require(a.shape==b.shape==(241,) and np.isfinite(a).all() and np.isfinite(b).all(),'mode shape/finite')
        # Same historical normalization; no alignment to hide replay discrepancies.
        norm=float(np.linalg.norm(b)); require(norm>0, 'zero historic field')
        err=float(np.linalg.norm(a-b)/norm); require(err<=FIELD_RTOL, f'{field} replay drift {err}')
        errors[field+'_relative_l2']=err
    return errors


def run(phase, manifest, out, index):
    require(os.environ.get('SLURM_JOB_ID') and os.environ.get('SLURM_CPUS_PER_TASK')=='1', 'run only in a one-CPU Slurm allocation')
    initial=sorted(os.sched_getaffinity(0)); require(initial,'empty affinity')
    # Bind to one CPU inside the allocation; record both sets.
    os.sched_setaffinity(0,{initial[0]}); affinity=sorted(os.sched_getaffinity(0)); require(len(affinity)==1,'affinity')
    for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        require(os.environ.get(name)=='1',f'{name} must be 1 before imports')
    m,digest=read_manifest(manifest); src=source_root(); require(str(src)==m['source_root'],'source path mismatch')
    source_check(src)
    # Imports are outside the timer; exact canonical module and dependency hashes checked.
    sys.path.insert(0,str(src)); import numpy as np; import scipy; import pandas; import torch
    mod=importlib.import_module('kh_sub_modal_fixedroot_v1_1')
    require(Path(mod.__file__).resolve()==(src/'kh_sub_modal_fixedroot_v1_1.py').resolve(),'wrong modal module')
    require(Path(mod.reconstruct_mode.__code__.co_filename).resolve()==(src/'scripts/evaluation/solve_reconstruct_dense_supersonic_modes.py').resolve(),'wrong reconstruction module')
    settings=mod.modal_settings()  # canonical full provenance checks once, before timing
    original_settings=mod.modal_settings; original_reconstruct=mod.reconstruct_mode; original_fields=mod.fields
    grouped=defaultdict(list)
    for r in m['selected']: grouped[(r['method'],r['config'])].append(r)
    strata=list(grouped.values()); require(len(strata)==12 and all(len(a)==64 for a in strata),'strata')
    if phase=='smoke':
        rows=[sorted(a,key=lambda r:(r['objective_calls'],r['point_id']))[32] for a in strata]
    else:
        require(index is not None and 0<=index<12, 'pilot array index required')
        rows=strata[index]
    # Check inputs outside the timer, including the exact selected packets.
    files={}
    for r in rows:
        for k in ('spectral','modal','complete','mode'):
            p=r[k+'_path']; h=r[k+'_sha256']; require(p not in files or files[p]==h,'conflicting hash'); files[p]=h
    for p,h in files.items(): locked(p,h)
    out.mkdir(parents=True,exist_ok=False)
    cpu=next((x.split(':',1)[1].strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name')), 'UNKNOWN')
    require(cpu!='UNKNOWN','CPU model unavailable')
    jsonwrite(out/'RUNTIME.json',{'phase':phase,'manifest_sha256':digest,'source_sha256':SOURCES,'node':platform.node(),'cpu':cpu,'initial_affinity':initial,'affinity':affinity,'python':sys.version,'numpy':np.__version__,'scipy':scipy.__version__,'pandas':pandas.__version__,'torch':torch.__version__,'job_id':os.environ['SLURM_JOB_ID'],'threads':{k:os.environ[k] for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS')}})
    # Cached settings adapter: only replace repeated documentary read/hash operations.
    # Deep copy preserves the fresh configuration object contract of the canonical function.
    def cached_settings(): return copy.deepcopy(settings)
    timings={}
    def timed_reconstruct(*args,**kwargs):
        name=kwargs['config']['id']; t=time.perf_counter_ns(); res=original_reconstruct(*args,**kwargs); timings[name]+=time.perf_counter_ns()-t; return res
    def timed_fields(*args,**kwargs):
        t=time.perf_counter_ns(); res=original_fields(*args,**kwargs); timings['fields']+=time.perf_counter_ns()-t; return res
    def invoke(r, cached):
        root=copy.deepcopy(r['root'])
        timings.update(modal_nominal=0,modal_strict=0,fields=0)
        mod.modal_settings=cached_settings if cached else original_settings
        mod.reconstruct_mode=timed_reconstruct; mod.fields=timed_fields
        try:
            t=time.perf_counter_ns(); diag,arr=mod.reconstruct_one(root); elapsed=time.perf_counter_ns()-t
        finally:
            mod.modal_settings=original_settings; mod.reconstruct_mode=original_reconstruct; mod.fields=original_fields
        require(root==r['root'],'root mutated')
        require(elapsed>=sum(timings.values()), 'negative timing remainder')
        return diag,arr,{'total_s':elapsed/1e9,'nominal_s':timings['modal_nominal']/1e9,'strict_s':timings['modal_strict']/1e9,'fields_s':timings['fields']/1e9,'remaining_s':(elapsed-sum(timings.values()))/1e9}
    records=[]
    with (out/'TIMINGS.jsonl').open('x') as f:
        for i,r in enumerate(rows):
            with np.load(r['mode_path'],allow_pickle=False) as z: ref={k:z[k] for k in z.files}
            # Warm the code path and compare both variants for the first root per process.
            if i==0 or phase=='smoke':
                d,a,t=invoke(r,False); e=compare(np,r,d,a,ref)
                d2,a2,t2=invoke(r,True); e2=compare(np,r,d2,a2,ref)
                # Explicit same-call adapter parity in addition to comparison with archive.
                require(all(np.array_equal(a[k],a2[k]) for k in a),'cached adapter arrays differ')
                require(d==d2,'cached adapter diagnostics differ')
                item={'method':r['method'],'config':r['config'],'point_id':r['point_id'],'kind':'adapter_validation_not_primary','wrapper':t,'cached':t2,'wrapper_errors':e,'cached_errors':e2}
                f.write(json.dumps(item,allow_nan=False)+'\n'); f.flush()
            if phase=='smoke':
                print('SMOKE_PASS',r['config'],r['point_id'],f"cached_s={t2['total_s']:.6f}",flush=True); records.append(t2['total_s']); continue
            for rep in range(7):
                d,a,t=invoke(r,True); e=compare(np,r,d,a,ref)
                item={'method':r['method'],'config':r['config'],'point_id':r['point_id'],'kind':'primary','rep':rep,**t,**e}
                f.write(json.dumps(item,allow_nan=False)+'\n'); f.flush(); records.append(t['total_s'])
            print('POINT_PASS',i+1,len(rows),r['config'],r['point_id'],flush=True)
    jsonwrite(out/'COMPLETE.json',{'phase':phase,'status':'PASS','n_points':len(rows),'n_primary_repeats':0 if phase=='smoke' else len(records),'median_cached_s':statistics.median(records),'sum_cached_s':sum(records),'timings_sha256':sha(out/'TIMINGS.jsonl'),'manifest_sha256':digest,'new_spectral_searches':0})
    print('T2_'+phase.upper()+'_PASS',len(rows),'median_cached_s',statistics.median(records),'sum_cached_s',sum(records),flush=True)


def selftest():
    rows=[{'point_id':str(i),'root':{'Mach':0.02+0.9*i/199,'alpha':0.1,'settings_name':'rare' if i==0 else 'nominal','parameterization':'log_ci'},'objective_calls':i,'n_fallback_optimizations':1} for i in range(200)]
    a=select(rows); b=select(list(reversed(rows)))
    require(a==b and len(a)==64 and any(r['root']['settings_name']=='rare' for r in a),'selection selftest')
    require(len(evenly(rows,16))==16,'quantile selftest')
    try: select(rows[:32]); raise AssertionError('missing failure')
    except RuntimeError: pass
    print('SELFTEST_PASS synthetic selection only')


def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='phase',required=True)
    sub.add_parser('selftest'); a=sub.add_parser('prepare'); a.add_argument('--out',type=Path,required=True)
    for phase in ('smoke','pilot'):
        a=sub.add_parser(phase); a.add_argument('--manifest',type=Path,required=True); a.add_argument('--out',type=Path,required=True); a.add_argument('--index',type=int)
    args=p.parse_args()
    if args.phase=='selftest': selftest()
    elif args.phase=='prepare': prepare(args.out)
    else: run(args.phase,args.manifest,args.out,args.index)

if __name__=='__main__': main()

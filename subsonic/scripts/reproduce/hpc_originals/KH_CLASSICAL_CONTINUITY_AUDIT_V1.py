#!/usr/bin/env python3
"""Read-only continuity screening for frozen KH subsonic TEST and P1/P2 classical labels.

TEST: unstructured 2D (Mach, eta). Inspect local spectral smoothness and
complex phase/scale-invariant pressure-mode overlaps on a sparse kNN graph.
P1/P2: ordered 1D alpha chain at Mach=0.5. Regenerate the 12 historical
pressure profiles ONLY because the P1/P2 R0 modes were not stored in the
convergence aggregate. Verify their ci against the frozen historical ci.

No model training, modification of reference labels, new tolerance refinements,
or automatic relabeling. This is a screening audit, NOT a mathematical proof
of branch continuity across unsampled parameter regions.

Commands:
  python -B KH_CLASSICAL_CONTINUITY_AUDIT_V1.py preflight --out "$OUT"
  python -B KH_CLASSICAL_CONTINUITY_AUDIT_V1.py audit --out "$OUT"
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

N_TEST=2000
N_P12=12
K_LOCAL=20
K_MODAL=6
N_COMPARE=2001


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):
            h.update(block)
    return h.hexdigest()


def csvread(path):
    with Path(path).open(newline='',encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def readjson(path):
    with Path(path).open(encoding='utf-8') as f:
        return json.load(f)


def unique_csv(path,rows):
    if not rows: raise ValueError('empty CSV '+str(path))
    with path.open('x',newline='',encoding='utf-8') as f:
        cols=list(dict.fromkeys(k for row in rows for k in row))
        w=csv.DictWriter(f,fieldnames=cols)
        w.writeheader();w.writerows(rows)


def unique_json(path,obj):
    with path.open('x',encoding='utf-8') as f:
        json.dump(obj,f,indent=2,ensure_ascii=False,allow_nan=False)
        f.write('\n')


def require(condition,message):
    if not condition: raise RuntimeError('STOP: '+message)


def paths():
    W=Path(os.environ['WORK'])
    S=Path(os.environ['SCRATCH'])
    root=S/'KH_SUB_FINAL_V1_wBqD1X9g'
    classical=W/'KH_C50_N720_DATASETS_v1/TEST/classical/SEALED_TEST_2000'
    convergence=root/'CLASSICAL_CONVERGENCE_TEST_P12_V1/FINAL'
    previous=Path(os.environ.get('KH_CLASSICAL_CONVERGENCE_SCRIPT',str(Path.home()/'KH_CLASSICAL_CONVERGENCE_TEST_P12_V1.py')))
    return W,S,root,classical,convergence,previous


def validate_convergence(rows):
    require(len(rows)==N_TEST+N_P12,'convergence cardinality 2012')
    ids=[r['point_id'] for r in rows]
    require(len(set(ids))==N_TEST+N_P12,'duplicate point ids')
    test=[r for r in rows if r['kind']=='TEST']
    p12=[r for r in rows if r['kind'] in ('P1','P2')]
    require(len(test)==N_TEST and len(p12)==N_P12,'wrong convergence group counts')
    require(all(r['status']=='COMPUTED' for r in rows),'incomplete convergence')
    require(all(r['pass_ci_and_all_fields']=='True' for r in test),'TEST not fully converged')
    for r in rows:
        for k in ('ci_R0','err_ci_reference_est','err_p_reference_est'):
            require(math.isfinite(float(r[k])),f'nonfinite {r["point_id"]}:{k}')
    return test,p12


def load_test(test_convergence,classical):
    # Read frozen TEST labels and modal pressure profiles with SHA-256
    # verification; no assumptions about ordering beyond explicit IDs.
    records=[]
    for i in range(N_TEST):
        pid=f'T2000_{i:04d}'
        js=classical/f'{i:04d}_{pid}.json'
        zf=js.with_suffix('.npz')
        meta=readjson(js)
        require(meta['point_id']==pid, f'TEST filename/id mismatch {pid}')
        require(sha(zf)==meta['mode_npz_sha256'],f'corrupt frozen mode {pid}')
        with np.load(zf,allow_pickle=False) as z:
            y=np.asarray(z['y'],dtype=np.float64)
            p=np.asarray(z['p'],dtype=np.complex128)
        require(y.ndim==1 and len(y)>=100 and p.shape==y.shape,f'bad mode {pid}')
        require(np.all(np.diff(y)>0) and np.isfinite(p).all(),f'nonfinite/bad grid {pid}')
        r=test_convergence[pid]
        require(abs(float(meta['ci_modal_solver'])-float(r['ci_R0']))<1e-12,f'R0 ci mismatch {pid}')
        mach=float(meta['Mach']);eta=float(meta['eta']);alpha=float(meta['alpha'])
        require(0<mach<1 and math.isclose(alpha,eta*math.sqrt(1-mach*mach),abs_tol=1e-9),f'bad alpha eta {pid}')
        records.append(dict(id=pid,mach=mach,eta=eta,alpha=alpha,ci=float(meta['ci_modal_solver']),
                            y=y,p=p,err_ci=float(r['err_ci_reference_est']),
                            err_p=float(r['err_p_reference_est']),
                            status=meta['status']))
    return records


def overlap(a,b,n=N_COMPARE):
    """Complex pressure shape overlap in [0,1], invariant to complex gauge.

    Restricts integration to the common physical domain. The normalized
    complex inner product is evaluated on the same grid for both profiles.
    """
    left=max(float(a['y'][0]),float(b['y'][0]))
    right=min(float(a['y'][-1]),float(b['y'][-1]))
    if not (left<-0.01 and right>0.01 and right-left>1.0):
        raise RuntimeError(f'No meaningful modal overlap: {a["id"]} and {b["id"]}')
    y=np.linspace(left,right,n)
    x=np.interp(y,a['y'],a['p'].real)+1j*np.interp(y,a['y'],a['p'].imag)
    z=np.interp(y,b['y'],b['p'].real)+1j*np.interp(y,b['y'],b['p'].imag)
    # trapz retained for compatible NumPy on Jean Zay
    xx=float(np.trapz(np.abs(x)**2,y));zz=float(np.trapz(np.abs(z)**2,y))
    require(xx>0 and zz>0 and np.isfinite(xx+zz),'invalid modal norms')
    corr=np.trapz(np.conj(x)*z,y)
    value=float(np.abs(corr)/math.sqrt(xx*zz))
    require(np.isfinite(value) and value<1+1e-7,'invalid modal correlation')
    return max(0.,min(1.,value)),left,right


def local_spectral_prediction(coords,ci,tree,k=K_LOCAL):
    """Leave-one-out local quadratic estimate (diagnostic, not branch proof)."""
    d, ix=tree.query(coords,k=k+1)
    pred=np.zeros(len(coords),dtype=float)
    local_radius=np.zeros(len(coords),dtype=float)
    for i in range(len(coords)):
        nbr=[int(j) for j in np.atleast_1d(ix[i]) if int(j)!=i][:k]
        require(len(nbr)>=10,f'not enough distinct neighbors {i}')
        dz=coords[nbr]-coords[i]
        radius=max(1e-12,float(np.linalg.norm(dz,axis=1).max()))
        local_radius[i]=radius
        u=dz/radius
        # 2D quadratic extrapolation to the central point
        X=np.column_stack((np.ones(len(nbr)),u[:,0],u[:,1],u[:,0]**2,u[:,0]*u[:,1],u[:,1]**2))
        r=np.linalg.norm(u,axis=1)
        weights=1/(0.1+r)**2
        # Small ridge on non-constant coefficients for boundary/degenerate geometry.
        A=X.T@(weights[:,None]*X)
        reg=np.diag([1e-10,1e-5,1e-5,1e-4,1e-4,1e-4])
        b=X.T@(weights*ci[nbr])
        coefficients=np.linalg.solve(A+reg,b)
        pred[i]=coefficients[0]
    return pred,local_radius


def test_audit(records):
    coords=np.array([[r['mach'],r['eta']] for r in records],dtype=float)
    low=coords.min(axis=0);high=coords.max(axis=0)
    require(np.all(high>low),'invalid physical parameter scales')
    scaled=(coords-low)/(high-low)
    tree=cKDTree(scaled)
    ci=np.array([r['ci'] for r in records])
    pred,radius=local_spectral_prediction(scaled,ci,tree)
    nnd,nnix=tree.query(scaled,k=K_MODAL+1)
    edges={}
    for i in range(len(records)):
        for j in nnix[i,1:]:
            j=int(j)
            if i==j:continue
            u,v=sorted((i,j))
            if (u,v) in edges:continue
            dist=float(np.linalg.norm(scaled[u]-scaled[v]))
            ov,l,h=overlap(records[u],records[v])
            edges[(u,v)]={'point_id_a':records[u]['id'],'point_id_b':records[v]['id'],
                          'normalized_parameter_distance':dist,
                          'delta_ci':abs(float(ci[u]-ci[v])),
                          'mode_pressure_overlap':ov,
                          'mode_pressure_shape_distance':math.sqrt(max(0.,1-ov*ov)),
                          'common_y_min':l,'common_y_max':h}
    ordered_edges=sorted(edges.values(),key=lambda e:(e['point_id_a'],e['point_id_b']))
    by_id={r['id']:[] for r in records}
    for e in ordered_edges:
        by_id[e['point_id_a']].append(e)
        by_id[e['point_id_b']].append(e)
    local=[]
    for i,r in enumerate(records):
        e=sorted(by_id[r['id']],key=lambda x:x['normalized_parameter_distance'])
        require(e,'isolated TEST point')
        nearest=e[0]
        modal_min=min(x['mode_pressure_overlap'] for x in e[:min(3,len(e))])
        row={'point_id':r['id'],'Mach':r['mach'],'eta':r['eta'],'alpha':r['alpha'],'ci':r['ci'],
             'ci_reference_error_est':r['err_ci'],'p_reference_error_est':r['err_p'],
             'local_quadratic_ci_pred':float(pred[i]),
             'local_ci_interpolation_residual':float(abs(ci[i]-pred[i])),
             'local_fit_radius':float(radius[i]),
             'nearest_neighbor_id':(nearest['point_id_b'] if nearest['point_id_a']==r['id'] else nearest['point_id_a']),
             'nearest_normalized_parameter_distance':nearest['normalized_parameter_distance'],
             'nearest_ci_gap':nearest['delta_ci'],
             'nearest_pressure_mode_overlap':nearest['mode_pressure_overlap'],
             'min_overlap_three_closest_edges':modal_min,
             'source_scientific_status':r['status']}
        local.append(row)
    return local,ordered_edges


def load_p12_profiles(convergence_script,p12_convergence):
    # P1/P2 pressure R0 modes were not archived in the convergence aggregate.
    # Regenerate only these 12 historical default-solver references, with
    # strict eigenvalue matching; never modify frozen checkpoints or labels.
    spec=importlib.util.spec_from_file_location('kh_ref_convergence_existing',convergence_script)
    require(spec and spec.loader,'convergence module unavailable')
    module=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=module
    spec.loader.exec_module(module)
    repo,dataset,p1_file,p2_file=module.paths()
    producer,solver_module=module.import_historical_producer(repo)
    cases=module.p12_cases(p1_file,p2_file)
    mapped={r['point_id']:r for r in p12_convergence}
    require(len(cases)==12,'P12 cardinality')
    out=[];repro=[]
    for case in cases:
        alpha=float(case['alpha']);mach=float(case['mach']);cid=case['id']
        require(cid in mapped,f'missing P12 convergence {cid}')
        fields,ci0=module.refined_solve(producer,solver_module,alpha,mach,'R0')
        ci0=float(ci0);ref_ci=float(case['ci_frozen'])
        delta=abs(ci0-ref_ci)
        require(delta<=1e-6,f'R0 historical ci mismatch {cid}: {delta}')
        mode=module.as_profile(fields,ci0,alpha)
        out.append({'id':cid,'mach':mach,'eta':alpha/math.sqrt(1-mach*mach),
                    'alpha':alpha,'ci':ref_ci,'y':mode['y'],'p':mode['p'],
                    'err_ci':float(mapped[cid]['err_ci_reference_est']),
                    'err_p':float(mapped[cid]['err_p_reference_est'])})
        repro.append({'point_id':cid,'ci_reference':ref_ci,'ci_regenerated_R0':ci0,
                      'ci_reproduction_delta':delta,
                      'convergence_ci_and_p':mapped[cid]['pass_ci_and_pressure'],
                      'convergence_all_fields':mapped[cid]['pass_ci_and_all_fields']})
    out.sort(key=lambda r:r['alpha'])
    return out,repro


def p12_chain(records):
    result=[]
    for i in range(len(records)-1):
        a,b=records[i:i+2]
        ov,l,h=overlap(a,b)
        result.append({'point_id_a':a['id'],'point_id_b':b['id'],'Mach':a['mach'],
                       'alpha_a':a['alpha'],'alpha_b':b['alpha'],'delta_alpha':b['alpha']-a['alpha'],
                       'ci_a':a['ci'],'ci_b':b['ci'],'delta_ci':abs(a['ci']-b['ci']),
                       'mode_pressure_overlap':ov,
                       'mode_pressure_shape_distance':math.sqrt(max(0.,1-ov*ov)),
                       'common_y_min':l,'common_y_max':h})
    return result


def review_ranking(local,edge_rows,top=25):
    # Screening only: ranks are deliberately separate from scientific acceptance.
    a=sorted(local,key=lambda r:float(r['local_ci_interpolation_residual']),reverse=True)[:top]
    b=sorted(local,key=lambda r:float(r['nearest_pressure_mode_overlap']))[:top]
    lookup={}
    for rank,r in enumerate(a,1):
        lookup.setdefault(r['point_id'],{'point_id':r['point_id'],'reason_spectral_rank':'','reason_modal_rank':''})['reason_spectral_rank']=rank
    for rank,r in enumerate(b,1):
        lookup.setdefault(r['point_id'],{'point_id':r['point_id'],'reason_spectral_rank':'','reason_modal_rank':''})['reason_modal_rank']=rank
    source={r['point_id']:r for r in local}
    return [dict(x,**{k:v for k,v in source[pid].items() if k!='point_id'}) for pid,x in sorted(lookup.items())]


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('action',choices=('preflight','audit','report'))
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    W,S,root,classical,convergence,previous=paths()
    out=args.out.resolve()
    require(out.is_relative_to(S.resolve()),'output must be on SCRATCH')
    statusfile=convergence/'CLASSICAL_REFINEMENT_STATUS.json'
    datafile=convergence/'CLASSICAL_REFINEMENT_ALL_2012.csv'
    require(statusfile.is_file() and datafile.is_file(),'convergence aggregate missing')
    status=readjson(statusfile)
    require(status.get('total')==2012 and status.get('computed')==2012 and status.get('failed')==0,'incomplete convergence aggregate')
    require(status.get('test_converged_ci_and_all_fields')==2000,'TEST convergence not 2000/2000')
    allrows=csvread(datafile)
    testrows,p12rows=validate_convergence(allrows)
    p12passing=sum(r['pass_ci_and_all_fields']=='True' for r in p12rows)
    require(classical.is_dir() and len(list(classical.glob('*.json')))==N_TEST,'missing TEST labels')
    require(previous.is_file(),'historical convergence code missing: '+str(previous))
    require(status['script_sha256']==sha(previous),'convergence script provenance mismatch')
    assert len({r['point_id'] for r in testrows})==N_TEST
    print('CONTINUITY_PREFLIGHT_PASS TEST=2000 P12=12 P12_CONVERGED_ALL_FIELDS='+str(p12passing),flush=True)
    print('FROZEN_CONVERGENCE_SHA256',sha(datafile),flush=True)
    if args.action=='preflight':
        print('No references were changed during this preflight.')
        return
    if args.action=='report':
        require((out/'FINAL_CONTINUITY_STATUS.json').is_file(),'continuity audit not finished')
        result=readjson(out/'FINAL_CONTINUITY_STATUS.json')
        local=csvread(out/'TEST_LOCAL_CONTINUITY_2000.csv')
        chain=csvread(out/'P12_CHAIN_CONTINUITY_11_EDGES.csv')
        repro=csvread(out/'P12_R0_REPRODUCTION_12.csv')
        require(len(local)==2000 and len(chain)==11 and len(repro)==12,'incomplete report tables')
        print('========== CONTINUITY STATUS ==========')
        for k in ('status','test_points','test_graph_edges','p12_points',
                  'p12_convergence_all_fields_pass',
                  'test_min_nearest_pressure_overlap',
                  'test_max_local_ci_interpolation_residual',
                  'p12_min_pressure_overlap'):
            print(k,'=',result[k])
        print('\n========== TEST QUANTILES ==========')
        for col in ('local_ci_interpolation_residual','nearest_pressure_mode_overlap','nearest_normalized_parameter_distance'):
            vals=np.array([float(r[col]) for r in local],dtype=float)
            print(col,'p00/p01/p50/p95/p99/p100=',
                  [float(x) for x in np.percentile(vals,[0,1,50,95,99,100])])
        print('\n========== TEST TOP10 SPECTRAL LOCAL RESIDUAL ==========')
        for r in sorted(local,key=lambda r:float(r['local_ci_interpolation_residual']),reverse=True)[:10]:
            print(r['point_id'],'M',r['Mach'],'eta',r['eta'],'residual',r['local_ci_interpolation_residual'],
                  'nearest_overlap',r['nearest_pressure_mode_overlap'])
        print('\n========== TEST TOP10 LOW NEAREST MODAL OVERLAP ==========')
        for r in sorted(local,key=lambda r:float(r['nearest_pressure_mode_overlap']))[:10]:
            print(r['point_id'],'M',r['Mach'],'eta',r['eta'],
                  'nearest_overlap',r['nearest_pressure_mode_overlap'],
                  'nearest_distance',r['nearest_normalized_parameter_distance'],
                  'local_ci_residual',r['local_ci_interpolation_residual'])
        print('\n========== P1/P2 ORDERED CHAIN ==========')
        for r in chain:
            print(r['point_id_a'],'=>',r['point_id_b'],
                  'dalpha',r['delta_alpha'],'dci',r['delta_ci'],
                  'p_overlap',r['mode_pressure_overlap'])
        print('CONTINUITY_REPORT_COMPLETE_REVIEW_BEFORE_FREEZE')
        return
    require(not out.exists(),'destination already exists: use a new V2 path if rerunning')
    out.mkdir(parents=True)
    print('LOADING_FROZEN_TEST_MODES...',flush=True)
    mapped={r['point_id']:r for r in testrows}
    records=load_test(mapped,classical)
    print('TEST_MODES_SHA_VERIFIED',len(records),flush=True)
    print('TEST_CONTINUITY_NEIGHBORS...',flush=True)
    local,edges=test_audit(records)
    print('TEST_GRAPH_EDGES',len(edges),flush=True)
    print('REGENERATING_12_P12_HISTORICAL_R0_MODES...',flush=True)
    p12,repro=load_p12_profiles(previous,p12rows)
    chain=p12_chain(p12)
    review=review_ranking(local,edges)
    unique_csv(out/'TEST_LOCAL_CONTINUITY_2000.csv',local)
    unique_csv(out/'TEST_NEIGHBOR_EDGES.csv',edges)
    unique_csv(out/'TEST_REVIEW_CANDIDATES.csv',review)
    unique_csv(out/'P12_CHAIN_CONTINUITY_11_EDGES.csv',chain)
    unique_csv(out/'P12_R0_REPRODUCTION_12.csv',repro)
    minimum_ov=min(float(r['nearest_pressure_mode_overlap']) for r in local)
    maximum_res=max(float(r['local_ci_interpolation_residual']) for r in local)
    stats={
        'status':'CONTINUITY_SCREENING_COMPLETE_REVIEW_REQUIRED',
        'scope':'frozen TEST 2000 scatter + P1/P2 12-point alpha chain',
        'interpretation':'local smoothness screening; NOT a proof of global branch continuity',
        'test_points':len(records), 'test_graph_edges':len(edges),
        'p12_points':len(p12),'p12_chain_edges':len(chain),
        'test_convergence_all_fields_pass':2000,
        'p12_convergence_all_fields_pass':p12passing,
        'test_min_nearest_pressure_overlap':minimum_ov,
        'test_max_local_ci_interpolation_residual':maximum_res,
        'p12_min_pressure_overlap':min(float(r['mode_pressure_overlap']) for r in chain),
        'test_review_candidate_count':len(review),
        'test_review_covers_top25_spectral_and_top25_modal':True,
        'test_coords_normalization':{'Mach_min':float(min(r['mach'] for r in records)),
                                     'Mach_max':float(max(r['mach'] for r in records)),
                                     'eta_min':float(min(r['eta'] for r in records)),
                                     'eta_max':float(max(r['eta'] for r in records))},
        'test_neighbor_count':K_MODAL,'local_quadratic_neighbors':K_LOCAL,
        'reference_sources_are_unchanged':True,
        'source_sha256':{
            'convergence_script':sha(previous),
            'convergence_result':sha(datafile),
            'convergence_status':sha(statusfile),
            'continuity_script':sha(Path(__file__))},
        'output_sha256':{p.name:sha(p) for p in out.glob('*.csv')}
    }
    unique_json(out/'FINAL_CONTINUITY_STATUS.json',stats)
    print('CONTINUITY_SCREENING_COMPLETE',json.dumps({k:v for k,v in stats.items() if k not in ('source_sha256','output_sha256','test_coords_normalization')},ensure_ascii=False),flush=True)
    print('NO_FROZEN_REFERENCES_MODIFIED',flush=True)

if __name__=='__main__':
    main()

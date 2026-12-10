#!/usr/bin/env python3
"""C00 TARGET8: independent local re-verification of the one unresolved anchor ID4.

V1 seven certified anchors, 107 old modes, TEST2000 and frozen baselines are read only.
The only newly solved coordinate is (Mach=1.100, alpha=0.094).
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd

IDX=4
NEIGHBORS=(3,5)
EIG_TOL=1e-5
MODAL_MIN=0.95


def need(ok,msg):
    if not ok:
        raise RuntimeError('STOP: '+str(msg))

def jsonload(path):
    return json.loads(Path(path).read_text())

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):
            h.update(block)
    return h.hexdigest()

def save_new(path,obj):
    with Path(path).open('x',encoding='utf8') as f:
        json.dump(obj,f,indent=2,sort_keys=True,allow_nan=False,ensure_ascii=False,default=str)
        f.write('\n')

def v1_module(a):
    f=a.original/'code/c00_targeted8_classical_modal_v1.py'
    need(f.is_file(),'original C00 TARGET8 V1 script not found')
    spec=importlib.util.spec_from_file_location('c00_original_target8_v1_readonly',f)
    need(spec is not None and spec.loader is not None, 'could not load V1 script')
    mod=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=mod
    spec.loader.exec_module(mod)
    return mod

def inventory(a,v1):
    # V1 checks hash commitments, validates Blumen trajectory and the geometry
    original_args=SimpleNamespace(work=a.work,base=a.base,geometry=a.geometry,modal107=a.modal107,out=a.original)
    v1.verify_manifest(original_args)
    s4,files,new,old,master,forward=v1.checks(original_args)
    need(len(new)==8 and len(old)==15 and len(master)==107, 'wrong inventories')
    need(master.anchor_id.tolist()==list(range(107)),'not the original 107 index')
    m=jsonload(a.original/'03_CLASSICAL8_SUMMARY.json')
    need(m['status']=='INCOMPLETE_DO_NOT_TRAIN' and m['n_qualified']==7 and m['n_unresolved']==1,
         'expected original C00 run with 7/8 qualification')
    require_coord=(1.1,0.094)
    need(abs(float(new.iloc[IDX]['Mach'])-require_coord[0])<1e-12 and
         abs(float(new.iloc[IDX]['alpha'])-require_coord[1])<1e-12, 'wrong target coordinate')
    records={}
    for i in range(8):
        f=a.original/'targets'/f'NEW_{i:02d}.json'
        need(f.is_file(),f'missing old result {i}')
        r=jsonload(f)
        need(int(r['index'])==i and int(r['anchor_id'])==107+i,
             f'invalid target metadata {i}')
        need(abs(float(r['Mach'])-float(new.iloc[i]['Mach']))<1e-12 and
             abs(float(r['alpha'])-float(new.iloc[i]['alpha']))<1e-12,
             f'coordinates differ for {i}')
        if i==IDX:
            need(r['status']=='MATCHED_BRANCH_WITH_UNRESOLVED_REVERSE_OR_INDEPENDENCE',
                 'original ID4 not the expected unresolved result')
        else:
            need(r['status']=='QUALIFIED_BLUMEN_ANCHOR_AND_MODAL',f'V1 target {i} not qualified')
            mode=Path(r['modal_npz'])
            need(mode.is_file() and sha(mode)==r['modal_npz_sha256'],
                 f'V1 original modal SHA failed {i}')
        records[i]=(f,r)
    return s4,files,master,forward,records

def man(a,records):
    return {
        'version':'C00_TARGET8_ID4_LOCAL_REVERIFY_V2',
        'work':str(a.work),'base':str(a.base),'geometry':str(a.geometry),
        'modal107':str(a.modal107),'original_v1':str(a.original),'output':str(a.out),
        'v1_script_sha256':sha(a.original/'code/c00_targeted8_classical_modal_v1.py'),
        'v1_manifest_sha256':sha(a.original/'00_MANIFEST.json'),
        'v1_report_sha256':sha(a.original/'03_CLASSICAL8_SUMMARY.json'),
        'v1_target_sha256':{str(i):sha(records[i][0]) for i in range(8)},
        'seven_modal_sha256':{str(i):records[i][1]['modal_npz_sha256'] for i in range(8) if i!=IDX},
        'modal107_sha256':sha(a.modal107),
        'v2_script_sha256':sha(Path(__file__).resolve()),
        'target':[1.1,0.094],
        'local_certified_neighbors':[3,5],
        'test_values_read':False,'frozen_files_modified':False,
        'seven_original_anchors_recomputed':False,'training':False,
    }

def verify(a,records):
    need(jsonload(a.out/'00_MANIFEST.json')==man(a,records),
         'V2 manifest, source or previous result was changed')

def seed(r):
    return {'M':float(r['Mach']),'alpha':float(r['alpha']),
            'cr':float(r['cr']),'ci':float(r['ci']),'residual':0.0}

def z(r):
    return complex(float(r['cr']),float(r['ci']))

def one_path(eng,t,src):
    eng._maxsteps=0
    steps=eng.leg(seed(src),float(t['Mach']),float(t['alpha']))
    need(bool(steps),'empty continuation path')
    end=steps[-1]
    gate=eng.endpoint_check(end)
    need(gate['spectral']['pass'] and gate['modal']['pass'],
         'strict spectral + modal endpoint check failed')
    overlap_min=min(float(x['overlap_prev']) for x in steps)
    jump_max=max(float(x['abs_delta_c']) for x in steps)
    result={
        'source_Mach':float(src['Mach']),'source_alpha':float(src['alpha']),
        'endpoint':{'Mach':float(t['Mach']),'alpha':float(t['alpha']),
                    'cr':float(end['cr']),'ci':float(end['ci'])},
        'n_steps':len(steps),'min_forward_modal_overlap':overlap_min,
        'max_forward_eigenvalue_jump':jump_max,
        'strict_endpoint_spectral_and_modal_pass':True,
    }
    try:
        eng._maxsteps=0
        ret=eng.reverse([seed(src)]+steps)
        cerr=float(ret.get('return_abs_complex_error',float('inf')))
        traj=float(ret.get('max_trajectory_eigenvalue_difference',float('inf')))
        min_ov=float(ret.get('min_modal_overlap',float('-inf')))
        accepted=(math.isfinite(cerr) and math.isfinite(traj) and math.isfinite(min_ov)
                  and cerr<=EIG_TOL and traj<=EIG_TOL and min_ov>=MODAL_MIN)
        result['reverse']={'pass':bool(accepted),**ret}
    except (KeyError,AttributeError,ImportError,TypeError,NameError):
        raise
    except Exception as ex:
        result['reverse']={'pass':False,'reason':repr(ex)[:1200]}
    return result,end

def solve(a,v1,records,s4,files,forward):
    output=a.out/'targets/NEW_04_LOCAL_V2.json'
    mode=a.out/'modes/new_c00_target_anchor_111.npz'
    need(not output.exists() and not mode.exists(),'output already exists, never overwrite')
    target=records[IDX][1]
    eng,_=v1.mkengine(a,s4,files,forward)
    result={
        'version':'C00_TARGET8_ID4_LOCAL_REVERIFY_V2',
        'index':4,'anchor_id':111,'Mach':1.1,'alpha':0.094,
        'status':'UNRESOLVED_LOCAL_VERIFICATION',
        'original_v1_status':target['status'],
        'original_v1_cross_route':target.get('cross_route'),
        'original_v1_reverse':target.get('reverse_M_first'),
        'original_v1_other_seed':target.get('other_v1_seed'),
        'routes':{},'comparison':{},'mode_generated':False,
        'test2000_values_read':False,'training':False,'frozen_modified':False,
    }
    endpoints={}
    for k in NEIGHBORS:
        try:
            details,last=one_path(eng,target,records[k][1])
            result['routes'][str(k)]=details
            endpoints[k]=last
        except (KeyError,AttributeError,ImportError,TypeError,NameError):
            raise
        except Exception as ex:
            result['routes'][str(k)]={'error':repr(ex)[:1800]}
    if len(endpoints)==2:
        delta=abs(z(endpoints[3])-z(endpoints[5]))
        ov=float(eng.overlap(endpoints[3],endpoints[5]))
        old_ends=[]
        for name in ('M_FIRST','ALPHA_FIRST'):
            oldroute=target.get('routes',{}).get(name,{})
            if isinstance(oldroute,dict) and 'end' in oldroute:
                old_ends.append(oldroute['end'])
        differences=[float(abs(z(endpoints[3])-z(e))) for e in old_ends]
        reverse_ok=any(result['routes'][str(k)].get('reverse',{}).get('pass',False) for k in NEIGHBORS)
        agrees=math.isfinite(delta) and math.isfinite(ov) and delta<=EIG_TOL and ov>=MODAL_MIN
        prior= len(old_ends)==2 and all(math.isfinite(d) and d<=EIG_TOL for d in differences)
        result['comparison']={
            'local_abs_delta_c':float(delta),
            'local_modal_overlap':float(ov),
            'historical_v1_endpoint_deltas':differences,
            'two_certified_neighbor_routes_agree':bool(agrees),
            'matches_original_blumen_v1_endpoints':bool(prior),
            'one_or_more_local_reverse_closes':bool(reverse_ok),
        }
        if agrees and prior and reverse_ok:
            nominal,metric=v1.validated_nominal_arrays(eng,endpoints[3])
            np.savez_compressed(mode,**nominal)
            with np.load(mode,allow_pickle=False) as f:
                need(all(key in f.files for key in nominal), 'invalid reconstructed modal NPZ')
            result.update({
                'status':'QUALIFIED_BLUMEN_ANCHOR_AND_MODAL_LOCAL_V2',
                'cr':float(endpoints[3]['cr']),'ci':float(endpoints[3]['ci']),
                'modal_npz':str(mode),'modal_npz_sha256':sha(mode),
                'nominal_metrics':metric,'mode_generated':True,
            })
        else:
            result['status']='LOCAL_SUPPORT_BUT_QUALIFICATION_INCOMPLETE'
    save_new(output,result)
    print('C00_ID4_V2_STATUS=',result['status'],flush=True)
    print('C00_ID4_V2_COMPARISON=',json.dumps(result['comparison']),flush=True)
    for k,r in result['routes'].items():
        print('ROUTE',k,json.dumps(r),flush=True)

def report(a,master,records):
    fn=a.out/'targets/NEW_04_LOCAL_V2.json'
    q=jsonload(fn) if fn.is_file() else {'status':'TARGET_JOB_FAILED_OR_MISSING'}
    summary={
        'version':'C00_TARGET8_ID4_LOCAL_REVERIFY_V2',
        'status':'INCOMPLETE_DO_NOT_TRAIN','n_expected':8,'n_qualified':7,
        'new_id4_status':q['status'],'baseline_modified':False,
        'ref2000_modified':False,'training':False,'modal115_index_ready':False,
        'versioned_modal_loader_required':True,
    }
    if q['status']=='QUALIFIED_BLUMEN_ANCHOR_AND_MODAL_LOCAL_V2':
        need(Path(q['modal_npz']).is_file() and sha(q['modal_npz'])==q['modal_npz_sha256'],
             'V2 ID4 modal NPZ hash mismatch')
        rows=[]
        for i in range(8):
            path,rec=(fn,q) if i==IDX else records[i]
            mode=Path(rec['modal_npz'])
            need(mode.is_file() and sha(mode)==rec['modal_npz_sha256'],
                 f'qualified mode {i} invalid')
            rows.append({
                'anchor_id':107+i,'Mach':float(rec['Mach']),'alpha':float(rec['alpha']),
                'cr':float(rec['cr']),'ci':float(rec['ci']),
                'global_master_split':'train',
                'mode_npz':str(mode),'mode_npz_sha256':rec['modal_npz_sha256'],
                'source_result':str(path),'source_result_sha256':sha(path),
                'modal_status':rec['status'],
            })
        new=pd.DataFrame(rows)
        need(new.anchor_id.tolist()==list(range(107,115)), 'new ids not 107..114')
        allmode=pd.concat([master,new],ignore_index=True)
        need(len(allmode)==115 and allmode.anchor_id.is_unique,'modal index must have 115 entries')
        need(len(allmode[['Mach','alpha']].drop_duplicates())==115,'duplicate modal anchor coordinates')
        # old 107 rows retain all original data and mode pointers
        need(allmode.iloc[:107].reset_index(drop=True).equals(master.reset_index(drop=True)),
             '107 original index rows changed in memory')
        new[['Mach','alpha','cr','ci']].to_csv(
            a.out/'02_NEW8_CLASSICAL_VERIFIED_V2.csv',index=False)
        allmode.to_csv(a.out/'04_MODAL_REFERENCE_INDEX_115_VERIFIED_V2.csv',index=False)
        summary.update({
            'status':'ALL8_QUALIFIED_REQUIRE_VERSIONED_MODAL_LOADER',
            'n_qualified':8,'modal115_index_ready':True,
            'modal115_path':str(a.out/'04_MODAL_REFERENCE_INDEX_115_VERIFIED_V2.csv'),
            'modal107_source_sha256':sha(a.modal107),
        })
    save_new(a.out/'03_CLASSICAL8_SUMMARY_V2.json',summary)
    print('C00_TARGET8_V2_REPORT',summary['status'],'qualified',summary['n_qualified'],'/8',flush=True)

def main():
    parser=argparse.ArgumentParser()
    for arg in ('work','base','geometry','modal107','original','out'):
        parser.add_argument('--'+arg,type=Path,required=True)
    parser.add_argument('--stage',required=True,choices=['prepare','smoke','one','report'])
    a=parser.parse_args()
    for k in ('work','base','geometry','modal107','original','out'):
        setattr(a,k,getattr(a,k).expanduser().resolve())
    expect=(a.work/'KH_SUP_REF2000_V1/experiments/stage4_expert_tuning/experiments').resolve()
    need(a.out.is_dir() and not a.out.is_symlink() and a.out.parent==expect,
         'V2 output must be a distinct Stage4 experiments directory')
    need(a.out != a.original and a.out != a.geometry, 'output cannot overwrite V1/geometry')
    v1=v1_module(a)
    s4,files,master,forward,records=inventory(a,v1)
    if a.stage=='prepare':
        need(not (a.out/'00_MANIFEST.json').exists(),'V2 run already prepared')
        save_new(a.out/'00_MANIFEST.json',man(a,records))
        print('C00_ID4_V2_PREFLIGHT=PASS; V1 7/8 verified; ONLY ID4 recalculated',flush=True)
        return
    verify(a,records)
    if a.stage=='smoke':
        eng,_=v1.mkengine(a,s4,files,forward)
        n1=seed(records[3][1]);n2=seed(records[5][1])
        print('C00_ID4_V2_SMOKE=PASS',
              'neighbor_coords=',[(n1['M'],n1['alpha']),(n2['M'],n2['alpha'])],
              'modal_overlap=',float(eng.overlap(n1,n2)),flush=True)
    elif a.stage=='one':
        solve(a,v1,records,s4,files,forward)
    else:
        report(a,master,records)

if __name__=='__main__':main()

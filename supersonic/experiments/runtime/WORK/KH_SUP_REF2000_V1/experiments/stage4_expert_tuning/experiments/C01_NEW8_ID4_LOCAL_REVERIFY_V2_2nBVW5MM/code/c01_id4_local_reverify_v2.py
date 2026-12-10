#!/usr/bin/env python3
"""Read-only reuse of C01 NEW8 V1 plus targeted independent local verification for ID4.

Never edits V1 results, frozen models, REF2000, or the training pool.
"""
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
TOL=1e-5
OVERLAP=.95

def require(x,msg):
    if not x: raise RuntimeError('STOP: '+msg)

def loadj(p): return json.loads(Path(p).read_text())

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''): h.update(chunk)
    return h.hexdigest()

def savejson(p,obj):
    with Path(p).open('x') as f:
        json.dump(obj,f,indent=2,sort_keys=True,allow_nan=False,default=str)
        f.write('\n')

def load_original(a):
    f=a.original/'code/c01_new8_classical_modal_v1.py'
    require(f.is_file(),'original V1 executable missing')
    spec=importlib.util.spec_from_file_location('c01_original_v1_readonly',f)
    mod=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=mod
    spec.loader.exec_module(mod)
    return mod

def nodes(a,v1):
    src=SimpleNamespace(work=a.work,base=a.base,geometry=a.geometry,out=a.original)
    v1.verify_manifest(src)
    s4,p,new,old,master,forward=v1.checks(src)
    require(len(new)==8 and len(old)==20 and len(master)==99,'inventory mismatch')
    require(abs(float(new.iloc[IDX].Mach)-1.05)<1e-12 and abs(float(new.iloc[IDX].alpha)-.1117)<1e-12,'unexpected target')
    record={}
    for i in range(8):
        f=a.original/'targets'/f'NEW_{i:02d}.json'
        require(f.is_file(),f'missing V1 target {i}')
        r=loadj(f)
        require(int(r['index'])==i and abs(float(r['Mach'])-float(new.iloc[i].Mach))<1e-12 and abs(float(r['alpha'])-float(new.iloc[i].alpha))<1e-12,f'wrong target {i}')
        if i != IDX:
            require(r['status']=='QUALIFIED_BLUMEN_ANCHOR_AND_MODAL',f'V1 target {i} not qualified')
            m=Path(r['modal_npz'])
            require(m.is_file() and sha(m)==r['modal_npz_sha256'],f'V1 mode {i} changed')
        else:
            require(r['status']=='MATCHED_BRANCH_WITH_UNRESOLVED_REVERSE_OR_INDEPENDENCE','expected unresolved id4 only')
        record[i]=(f,r)
    return src,s4,p,master,forward,record

def manifest(a,v1,records):
    return {
        'version':'C01_NEW8_ID4_LOCAL_REVERIFY_V2',
        'original_v1':str(a.original),
        'original_v1_script_sha256':sha(a.original/'code/c01_new8_classical_modal_v1.py'),
        'original_v1_manifest_sha256':sha(a.original/'00_MANIFEST.json'),
        'original_target_sha256':{str(i):sha(records[i][0]) for i in range(8)},
        'original_mode_sha256':{str(i):records[i][1]['modal_npz_sha256'] for i in range(8) if i!=IDX},
        'geometry':str(a.geometry),'base':str(a.base),'work':str(a.work),'output':str(a.out),
        'script_sha256':sha(Path(__file__).resolve()),
        'new_evaluation_target':[1.05,.1117],
        'independent_neighbor_origins':[1,5],
        'training':False,'modify_ref2000':False,'modify_frozen':False,
        'old_seven_recomputed':False,'ref2000_values_read':False,
    }

def verify(a,v1,records):
    require(loadj(a.out/'00_MANIFEST.json')==manifest(a,v1,records),'V2 manifest drift')

def seed(q):
    return {'M':float(q['Mach']),'alpha':float(q['alpha']),
            'cr':float(q['cr']),'ci':float(q['ci']),'residual':0.}

def z(n): return complex(float(n['cr']),float(n['ci']))

def attempt(eng,nd,origin):
    eng._maxsteps=0
    seq=eng.leg(seed(origin),float(nd['Mach']),float(nd['alpha']))
    path=[seed(origin)]+seq
    q=eng.endpoint_check(seq[-1])
    assert q['spectral']['pass'] and q['modal']['pass']
    res={
        'source_Mach':float(origin['Mach']),'source_alpha':float(origin['alpha']),
        'endpoint':{'Mach':float(nd['Mach']),'alpha':float(nd['alpha']),
                    'cr':float(seq[-1]['cr']),'ci':float(seq[-1]['ci'])},
        'n_steps':len(seq),'min_forward_modal_overlap':min(float(s['overlap_prev']) for s in seq),
        'max_forward_eigenvalue_jump':max(float(s['abs_delta_c']) for s in seq),
        'strict_endpoint_spectral_and_modal_pass':True,
    }
    try:
        eng._maxsteps=0
        res['reverse']={'pass':True,**eng.reverse(path)}
    except (KeyError,AttributeError,ImportError,TypeError,NameError): raise
    except Exception as exc:
        res['reverse']={'pass':False,'reason':repr(exc)[:1200]}
    return res,seq[-1]

def one(a,v1,records,s4,p,forward):
    target=records[IDX][1]
    nd={'Mach':target['Mach'],'alpha':target['alpha']}
    outjson=a.out/'targets/NEW_04_LOCAL_V2.json'
    modepath=a.out/'modes/new_c01_anchor_103.npz'
    require(not outjson.exists() and not modepath.exists(),'V2 output already exists')
    run=SimpleNamespace(work=a.work,base=a.base,geometry=a.geometry,out=a.out)
    eng,_=v1.mkengine(run,s4,p,forward)
    result={'version':'V2','index':IDX,'anchor_id':103,'Mach':float(nd['Mach']),
        'alpha':float(nd['alpha']),'status':'UNRESOLVED_LOCAL_VERIFICATION',
        'sources':[str(records[1][0]),str(records[5][0])],
        'historical_v1_status':target['status'],
        'historical_v1_cross_route':target.get('cross_route'),
        'historical_v1_reverse':target.get('reverse_M_first'),
        'routes':{},'training':False,'ref2000_modified':False,
        'mode_generated':False}
    complete={}
    for key in (1,5):
        try:
            r,n=attempt(eng,nd,records[key][1])
            result['routes'][str(key)]=r
            complete[key]=n
        except (KeyError,AttributeError,ImportError,TypeError,NameError): raise
        except Exception as exc:
            result['routes'][str(key)]={'error':repr(exc)[:1800]}
    if len(complete)==2:
        d=abs(z(complete[1])-z(complete[5]))
        ov=eng.overlap(complete[1],complete[5])
        orig_endpoints=[]
        for k in ('M_FIRST','ALPHA_FIRST'):
            if 'end' in target.get('routes',{}).get(k,{}):
                orig_endpoints.append(target['routes'][k]['end'])
        orig_diffs=[float(abs(z(complete[1])-z(t))) for t in orig_endpoints]
        reverse_ok=any(result['routes'][str(i)]['reverse'].get('pass',False) for i in (1,5))
        result['comparison']={'local_abs_delta_c':float(d),
            'local_modal_overlap':float(ov),'historical_v1_endpoint_deltas':orig_diffs,
            'one_or_more_local_reverse_closes':bool(reverse_ok),
            'local_independent_routes_agree':bool(d<=TOL and ov>=OVERLAP),
            'matches_original_Blumen_path':bool(len(orig_diffs)==2 and max(orig_diffs)<=TOL)}
        if d<=TOL and ov>=OVERLAP and len(orig_diffs)==2 and max(orig_diffs)<=TOL and reverse_ok:
            arr,metric=v1.validated_nominal_arrays(eng,complete[1])
            np.savez_compressed(modepath,**arr)
            with np.load(modepath,allow_pickle=False) as f:
                require(set(arr).issubset(f.files),'nominal NPZ missing columns')
            result['status']='QUALIFIED_BLUMEN_ANCHOR_AND_MODAL_LOCAL_V2'
            result['cr']=float(complete[1]['cr'])
            result['ci']=float(complete[1]['ci'])
            result['modal_npz']=str(modepath)
            result['modal_npz_sha256']=sha(modepath)
            result['nominal_metrics']=metric
            result['mode_generated']=True
        else:
            result['status']='NUMERICAL_LOCAL_SUPPORT_BUT_QUALIFICATION_INCOMPLETE'
    savejson(outjson,result)
    print('C01_ID4_V2_STATUS=',result['status'],flush=True)
    print('C01_ID4_V2_DIAGNOSTIC=',json.dumps(result.get('comparison',{})),flush=True)
    for k,r in result['routes'].items():print('ROUTE',k,json.dumps(r),flush=True)

def report(a,v1,master,records):
    f=a.out/'targets/NEW_04_LOCAL_V2.json'
    q=loadj(f) if f.is_file() else {'status':'TARGET_JOB_FAILED_OR_MISSING'}
    status=q['status']
    summary={'status':'INCOMPLETE_DO_NOT_TRAIN','n_qualified':7,
             'n_expected':8,'V2_target4_status':status,'baseline_modified':False,
             'ref2000_modified':False,'training':False,
             'versioned_modal_loader_required':True}
    if status=='QUALIFIED_BLUMEN_ANCHOR_AND_MODAL_LOCAL_V2':
        require(sha(Path(q['modal_npz']))==q['modal_npz_sha256'],'V2 mode hash mismatch')
        rows=[]
        for i in range(8):
            source,rec=(f,q) if i==IDX else records[i]
            mode=Path(rec['modal_npz'])
            require(mode.is_file() and sha(mode)==rec['modal_npz_sha256'],f'mode {i} mismatch')
            rows.append({'anchor_id':99+i,'Mach':float(rec['Mach']),'alpha':float(rec['alpha']),
                'cr':float(rec['cr']),'ci':float(rec['ci']),
                'global_master_split':'train','mode_npz':str(mode),
                'mode_npz_sha256':rec['modal_npz_sha256'],
                'source_result':str(source),'source_result_sha256':sha(source),
                'modal_status':rec['status']})
        new=pd.DataFrame(rows).sort_values('anchor_id')
        require(new['anchor_id'].tolist()==list(range(99,107)),'new anchor IDs mismatch')
        new[['Mach','alpha','cr','ci']].to_csv(a.out/'02_NEW8_CLASSICAL_VERIFIED_V2.csv',index=False)
        merged=pd.concat([master,new],ignore_index=True)
        require(len(merged)==107 and merged['anchor_id'].is_unique,'index 107 invalid')
        require(len(merged[['Mach','alpha']].drop_duplicates())==107,'duplicated coordinates')
        merged.to_csv(a.out/'04_MODAL_REFERENCE_INDEX_107_VERIFIED_V2.csv',index=False)
        summary.update({'status':'ALL8_QUALIFIED_REQUIRE_VERSIONED_MODAL_LOADER','n_qualified':8})
    savejson(a.out/'03_CLASSICAL8_SUMMARY_V2.json',summary)
    print('C01_NEW8_V2_REPORT',summary['status'],'qualified',summary['n_qualified'],'/8',flush=True)

def main():
    p=argparse.ArgumentParser()
    for f in ('work','base','geometry','original','out'):
        p.add_argument('--'+f,type=Path,required=True)
    p.add_argument('--stage',choices=['prepare','smoke','one','report'],required=True)
    a=p.parse_args()
    for key in ('work','base','geometry','original','out'):
        setattr(a,key,getattr(a,key).expanduser().resolve())
    require(a.out!=a.original and a.out.parent==(a.work/'KH_SUP_REF2000_V1/experiments/stage4_expert_tuning/experiments').resolve(), 'V2 must be new experiments directory')
    require(a.out.is_dir() and not a.out.is_symlink(),'V2 output missing')
    v1=load_original(a)
    src,s4,files,master,forward,records=nodes(a,v1)
    if a.stage=='prepare':
        require(not (a.out/'00_MANIFEST.json').exists(),'V2 already prepared')
        savejson(a.out/'00_MANIFEST.json',manifest(a,v1,records))
        print('C01_V2_PREFLIGHT=PASS; V1=7/8; unresolved ID4 only; no test2000 access',flush=True)
        return
    verify(a,v1,records)
    if a.stage=='smoke':
        eng,_=v1.mkengine(a,s4,files,forward)
        n1=seed(records[1][1]);n5=seed(records[5][1])
        print('C01_V2_SMOKE=PASS old neighbors',n1['M'],n5['M'],'modal overlap',eng.overlap(n1,n5),flush=True)
    elif a.stage=='one':one(a,v1,records,s4,files,forward)
    else:report(a,v1,master,records)

if __name__=='__main__': main()

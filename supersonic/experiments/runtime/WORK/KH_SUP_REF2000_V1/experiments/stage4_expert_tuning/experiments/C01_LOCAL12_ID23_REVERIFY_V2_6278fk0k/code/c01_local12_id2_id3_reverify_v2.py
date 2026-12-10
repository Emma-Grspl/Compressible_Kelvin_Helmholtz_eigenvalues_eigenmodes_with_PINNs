#!/usr/bin/env python3
"""Versioned, read-only local numerical re-verification of C01 LOCAL12 V1 IDs 2, 3.

Sources: original qualified V1 local-12 anchors, frozen 115-mode master,
original frozen Blender/V2 classical engine. REF2000 values are never solver seeds.
Writes ONLY to a new C01_LOCAL12_ID23_REVERIFY_V2_* experiment directory.
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, math, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd

IDS=(2,3)
EIG_TOL=1e-5
MIN_MODAL_OVERLAP=.95
OK_V1='QUALIFIED_BLUMEN_ANCHOR_AND_MODAL'
OK_V2='QUALIFIED_BLUMEN_ANCHOR_AND_MODAL_LOCAL_V2'
UNRESOLVED='MATCHED_BRANCH_WITH_UNRESOLVED_REVERSE_OR_INDEPENDENCE'

def need(x, msg):
    if not x: raise RuntimeError('STOP: '+str(msg))

def loadj(path): return json.loads(Path(path).read_text())

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda:f.read(1<<20),b''):h.update(part)
    return h.hexdigest()

def newj(path,obj):
    with Path(path).open('x',encoding='utf8') as f:
        json.dump(obj,f,indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False,default=str)
        f.write('\n')

def coord(x): return (round(float(x['Mach']),9),round(float(x['alpha']),9))
def eig(x): return complex(float(x['cr']),float(x['ci']))
def source(x): return {'M':float(x['Mach']),'alpha':float(x['alpha']),
                       'cr':float(x['cr']),'ci':float(x['ci']),'residual':0.}

def original_module(a):
    path=a.original/'code/c01_local12_classical_modal_v1.py'
    need(path.is_file(),f'V1 original Python missing: {path}')
    spec=importlib.util.spec_from_file_location('c01_local12_original_v1_readonly',path)
    need(spec is not None and spec.loader is not None,'cannot import V1 code')
    mod=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=mod
    spec.loader.exec_module(mod)
    return mod

def inventory(a,v1):
    need(a.original.is_dir() and a.out.is_dir(),'missing V1/V2 directory')
    expected=(a.work/'KH_SUP_REF2000_V1/experiments/stage4_expert_tuning/experiments').resolve()
    need(a.original.parent==expected and a.out.parent==expected,'V1/V2 must be under Stage4/experiments')
    need(a.original!=a.out and a.out!=a.geometry,'V2 cannot replace original or geometry')
    need(not a.out.is_symlink(),'V2 destination must not be symlink')
    oldargs=SimpleNamespace(work=a.work,base=a.base,geometry=a.geometry,
                             modal115=a.modal115,out=a.original)
    v1.verify_manifest(oldargs)
    s4,paths,new,old,master,forward=v1.checks(oldargs)
    need(len(new)==12 and len(old)==20 and len(master)==115,'incorrect V1 inventory')
    summary=loadj(a.original/'03_CLASSICAL12_SUMMARY.json')
    need(summary['status']=='INCOMPLETE_DO_NOT_TRAIN' and summary['n_qualified']==10
         and summary['n_unresolved']==2,'expected exactly 10/12 V1 qualification')
    expected_targets={2:(1.0,.1905),3:(1.025,.1405)}
    records={}
    for i in range(12):
        path=a.original/'targets'/f'NEW_{i:02d}.json'
        need(path.is_file(),f'V1 anchor result missing {i}')
        r=loadj(path)
        need(int(r['index'])==i and int(r['anchor_id'])==115+i,
             f'V1 anchor identity mismatch {i}')
        need(coord(r)==coord(new.iloc[i]),f'V1 geometry mismatch {i}')
        if i in IDS:
            need(coord(r)==expected_targets[i],f'V1 target coord unexpected {i}')
            need(r['status']==UNRESOLVED,f'V1 target {i} was not unresolved')
        else:
            need(r['status']==OK_V1,f'V1 certified anchor {i} no longer qualified')
            mode=Path(r['modal_npz'])
            need(mode.is_file() and sha(mode)==r['modal_npz_sha256'],
                 f'V1 certified anchor {i} mode hash changed')
        records[i]=(path,r)
    need(master.anchor_id.astype(int).tolist()==list(range(115)),
         'original modal115 anchor ids changed')
    return s4,paths,master,forward,records,v1

def master_seeds(master,target,side=None):
    candidates=[]
    for _,r in master.iterrows():
        row=r.to_dict()
        if abs(float(row['Mach'])-float(target['Mach']))>1e-8: continue
        if side=='below' and not (float(row['alpha'])<float(target['alpha'])):continue
        if side=='above' and not (float(row['alpha'])>float(target['alpha'])):continue
        if any(not math.isfinite(float(row[x])) for x in ('cr','ci')): continue
        path=Path(str(row.get('mode_npz','')))
        digest=str(row.get('mode_npz_sha256',''))
        if not (path.is_file() and len(digest)==64 and sha(path)==digest):continue
        candidates.append(row)
    candidates.sort(key=lambda r:abs(float(r['alpha'])-float(target['alpha'])))
    return candidates

def fixed_origins(master,records,idx):
    target=records[idx][1]
    output=[]
    def add(label,r):
        need('cr' in r and 'ci' in r,f'{label} missing spectral certified values')
        if coord(r)!=coord(target) and coord(r) not in {coord(v) for _,v in output}:
            output.append((label,r))
    if idx==2:
        add('V1_NEW_01',records[1][1])
        m=master_seeds(master,target)
        need(m,'no verified modal115 seed on M=1.0 for ID2')
        add('MODAL115_SAME_MACH_NEAREST',m[0])
        add('V1_NEW_04',records[4][1])
    else:
        below=master_seeds(master,target,'below')
        above=master_seeds(master,target,'above')
        need(below and above, 'ID3 requires independently verified same-Mach seeds bracketing alpha')
        add('MODAL115_SAME_MACH_BELOW',below[0])
        add('MODAL115_SAME_MACH_ABOVE',above[0])
        add('V1_NEW_04',records[4][1])
        add('V1_NEW_01',records[1][1])
    need(len(output)>=2,f'ID{idx}: fewer than 2 independent seeds')
    return output

def manifest(a,records,master):
    return {'version':'C01_LOCAL12_ID23_REVERIFY_V2',
            'original':str(a.original),'geometry':str(a.geometry),
            'modal115':str(a.modal115),'base':str(a.base),
            'work':str(a.work),'out':str(a.out),
            'original_code_sha256':sha(a.original/'code/c01_local12_classical_modal_v1.py'),
            'original_manifest_sha256':sha(a.original/'00_MANIFEST.json'),
            'original_summary_sha256':sha(a.original/'03_CLASSICAL12_SUMMARY.json'),
            'original_targets_sha256':{str(i):sha(p) for i,(p,_) in records.items()},
            'modal115_sha256':sha(a.modal115),
            'v2_script_sha256':sha(Path(__file__).resolve()),
            'recalculate_only':[2,3], 'reference_2000_values_used_as_seeds':False,
            'original_10_recomputed':False,'frozen_files_modified':False,
            'training':False}

def verify(a,records,master):
    need(loadj(a.out/'00_MANIFEST.json')==manifest(a,records,master),
         'V2 manifest or frozen input drift')

def route_attempt(eng,target,label,seed):
    eng._maxsteps=0
    seq=eng.leg(source(seed),float(target['Mach']),float(target['alpha']))
    need(len(seq)>0, 'empty local continuation')
    endpoint=seq[-1]
    qa=eng.endpoint_check(endpoint)
    need(bool(qa['spectral']['pass'] and qa['modal']['pass']),
         'strict spectral and modal endpoint verification failed')
    rec={'seed_label':label,'seed':{k:float(seed[k]) for k in ('Mach','alpha','cr','ci')},
         'endpoint':{k:float(endpoint['M' if k=='Mach' else k]) for k in ('Mach','alpha','cr','ci')},
         'n_steps':len(seq),'strict_spectral_modal_pass':True,
         'min_forward_modal_overlap':float(min(x['overlap_prev'] for x in seq)),
         'max_forward_eigenvalue_jump':float(max(x['abs_delta_c'] for x in seq))}
    try:
        eng._maxsteps=0
        r=eng.reverse([source(seed)]+seq)
        d=float(r.get('return_abs_complex_error',float('inf')))
        traj=float(r.get('max_trajectory_eigenvalue_difference',float('inf')))
        ov=float(r.get('min_modal_overlap',float('-inf')))
        passed=all(map(math.isfinite,(d,traj,ov))) and d<=EIG_TOL and traj<=EIG_TOL and ov>=MIN_MODAL_OVERLAP
        rec['reverse']={'pass':bool(passed),**r}
    except (KeyError,AttributeError,ImportError,TypeError,NameError):raise
    except Exception as exc:
        rec['reverse']={'pass':False,'reason':repr(exc)[:1200]}
    return rec,endpoint

def run_one(a,v1,s4,paths,forward,records,master,idx):
    verify(a,records,master)
    need(idx in IDS,'only indices 2 and 3 permitted')
    target=records[idx][1]
    out=a.out/'targets'/f'NEW_{idx:02d}_LOCAL_V2.json'
    mode=a.out/'modes'/f'new_c01_local_anchor_{115+idx:03d}.npz'
    need(not out.exists() and not mode.exists(),'V2 target already run, cannot overwrite')
    eng,_=v1.mkengine(a,s4,paths,forward)
    plan=fixed_origins(master,records,idx)
    res={'version':'C01_LOCAL12_ID23_REVERIFY_V2','index':idx,'anchor_id':115+idx,
         'Mach':float(target['Mach']),'alpha':float(target['alpha']),
         'status':'UNRESOLVED_LOCAL_VERIFICATION',
         'original_v1_status':target['status'],
         'original_cross_route':target.get('cross_route'),
         'origins':[{'label':l,'Mach':float(x['Mach']),'alpha':float(x['alpha'])} for l,x in plan],
         'routes':{},'comparisons':{},'training':False,
         'ref2000_values_used':False,'frozen_modified':False}
    passed={}
    for label,seed in plan:
        try:
            detail,end=route_attempt(eng,target,label,seed)
            res['routes'][label]=detail
            passed[label]=end
        except (KeyError,AttributeError,ImportError,TypeError,NameError):raise
        except Exception as exc:
            res['routes'][label]={'error':repr(exc)[:1600]}
    # Avoid any cherry-picking against REF2000: choose branch by agreement of
    # independently seeded STRICT classical modes only.
    orig=[]
    for name in ('M_FIRST','ALPHA_FIRST'):
        r=target.get('routes',{}).get(name,{})
        if isinstance(r,dict) and 'end' in r: orig.append(r['end'])
    valid_pairs=[]
    labels=list(passed)
    for i in range(len(labels)):
        for j in range(i+1,len(labels)):
            l1,l2=labels[i],labels[j]
            diff=float(abs(eig(passed[l1])-eig(passed[l2])))
            ov=float(eng.overlap(passed[l1],passed[l2]))
            old_diffs=[float(abs(eig(passed[l1])-eig(o))) for o in orig]
            reverse=bool(res['routes'][l1]['reverse'].get('pass') or res['routes'][l2]['reverse'].get('pass'))
            agrees=math.isfinite(diff) and math.isfinite(ov) and diff<=EIG_TOL and ov>=MIN_MODAL_OVERLAP
            historical=bool(orig) and all(math.isfinite(d) and d<=EIG_TOL for d in old_diffs)
            item={'sources':[l1,l2],'abs_delta_c':diff,'modal_overlap':ov,
                  'historical_endpoint_deltas':old_diffs,'same_strict_branch':bool(agrees),
                  'matches_original_v1_endpoints':bool(historical),
                  'at_least_one_strict_reverse':reverse}
            res['comparisons'][l1+'__'+l2]=item
            if agrees and historical and reverse: valid_pairs.append((l1,l2,item))
    if valid_pairs:
        l1,l2,_=valid_pairs[0]  # deterministic fixed plan order
        arr,metrics=v1.validated_nominal_arrays(eng,passed[l1])
        np.savez_compressed(mode,**arr)
        with np.load(mode,allow_pickle=False) as npz:
            need(set(arr).issubset(npz.files),'invalid nominal modal NPZ')
        res.update({'status':OK_V2,'cr':float(passed[l1]['cr']),
                    'ci':float(passed[l1]['ci']),'certification_sources':[l1,l2],
                    'modal_npz':str(mode),'modal_npz_sha256':sha(mode),
                    'nominal_metrics':metrics})
    else:
        res['status']='LOCAL_SUPPORT_BUT_QUALIFICATION_INCOMPLETE'
    newj(out,res)
    print(f'C01_LOCAL12_ID{idx}_V2_STATUS={res["status"]}',flush=True)
    print('CERTIFIED_PAIRS=',json.dumps([p[2] for p in valid_pairs]),flush=True)
    for label,details in res['routes'].items():
        print('ROUTE',label,json.dumps(details),flush=True)

def report(a,v1,master,records):
    verify(a,records,master)
    rows=[];states=[]
    for idx in range(12):
        if idx in IDS:
            path=a.out/'targets'/f'NEW_{idx:02d}_LOCAL_V2.json'
        else:
            path=records[idx][0]
        need(path.is_file(),f'expected result {idx} missing')
        r=loadj(path)
        need(int(r['index'])==idx and coord(r)==coord(records[idx][1]),
             f'index or coord drift {idx}')
        qualified=r['status']==(OK_V2 if idx in IDS else OK_V1)
        states.append({'index':idx,'Mach':float(r['Mach']),
                       'alpha':float(r['alpha']),'status':r['status'],
                       'qualified':qualified})
        if qualified:
            mp=Path(r['modal_npz'])
            need(mp.is_file() and sha(mp)==r['modal_npz_sha256'],f'modal file hash mismatch {idx}')
            rows.append({'anchor_id':115+idx,'Mach':float(r['Mach']),'alpha':float(r['alpha']),
                         'cr':float(r['cr']),'ci':float(r['ci']),
                         'global_master_split':'train','mode_npz':str(mp),
                         'mode_npz_sha256':r['modal_npz_sha256'],
                         'source_result':str(path),'source_result_sha256':sha(path),
                         'modal_status':r['status']})
    status='ALL12_QUALIFIED_REQUIRE_VERSIONED_MODAL_LOADER' if len(rows)==12 else 'INCOMPLETE_DO_NOT_TRAIN'
    result={'version':'C01_LOCAL12_ID23_REVERIFY_V2','status':status,
            'n_expected':12,'n_qualified':len(rows),'n_unresolved':12-len(rows),
            'targets':states,'ref2000_modified':False,'baseline_modified':False,
            'training':False,'versioned_modal_loader_required':True,
            'modal115_source_sha256':sha(a.modal115)}
    if len(rows)==12:
        added=pd.DataFrame(rows).sort_values('anchor_id').reset_index(drop=True)
        need(added.anchor_id.astype(int).tolist()==list(range(115,127)),
             'new anchor IDs not consecutive 115..126')
        merged=pd.concat([master,added],ignore_index=True)
        need(len(merged)==127 and merged.anchor_id.is_unique,'modal127 count or ids invalid')
        need(len(merged[['Mach','alpha']].drop_duplicates())==127,'modal127 duplicate coordinates')
        need(merged.iloc[:115].reset_index(drop=True).equals(master.reset_index(drop=True)),
             'original 115 modal entries changed in memory')
        added[['Mach','alpha','cr','ci']].to_csv(
            a.out/'02_NEW12_CLASSICAL_VERIFIED_V2.csv',index=False)
        index=a.out/'04_MODAL_REFERENCE_INDEX_127_VERIFIED_V2.csv'
        merged.to_csv(index,index=False)
        result.update({'modal127_ready':True,'modal127_path':str(index)})
    else:result['modal127_ready']=False
    newj(a.out/'03_CLASSICAL12_SUMMARY_V2.json',result)
    print('C01_LOCAL12_V2_REPORT',status,'qualified',len(rows),'/12',flush=True)

def main():
    p=argparse.ArgumentParser()
    for name in ('work','base','geometry','modal115','original','out'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--stage',required=True,choices=['prepare','smoke','one','report'])
    p.add_argument('--index',type=int)
    a=p.parse_args()
    for name in ('work','base','geometry','modal115','original','out'):
        setattr(a,name,getattr(a,name).expanduser().resolve())
    v1=original_module(a)
    s4,paths,master,forward,records,v1=inventory(a,v1)
    if a.stage=='prepare':
        need(not (a.out/'00_MANIFEST.json').exists(),'already prepared; V2 is immutable')
        newj(a.out/'00_MANIFEST.json',manifest(a,records,master))
        for idx in IDS:
            print('TARGET',idx,'coord',coord(records[idx][1]),'SEEDS',
                  [(label,coord(x)) for label,x in fixed_origins(master,records,idx)])
        print('C01_LOCAL12_ID23_V2_PREFLIGHT_PASS; 10 old modes SHA checked; no TEST2000 values used',flush=True)
        return
    verify(a,records,master)
    if a.stage=='smoke':
        eng,_=v1.mkengine(a,s4,paths,forward)
        for idx in IDS:
            plan=fixed_origins(master,records,idx)
            for label,r in plan:
                # Importing the real classical solver and checking a known certified
                # mode; no new target reference can be generated by smoke.
                need(math.isfinite(float(r['cr'])) and math.isfinite(float(r['ci'])),
                     f'invalid certified seed {label}')
            print('SMOKE_ID',idx,'sources',[(label,coord(r)) for label,r in plan],flush=True)
        print('C01_LOCAL12_ID23_V2_SMOKE_PASS',flush=True)
    elif a.stage=='one':
        need(a.index in IDS,'only indices 2 and 3 allowed')
        run_one(a,v1,s4,paths,forward,records,master,a.index)
    else:report(a,v1,master,records)

if __name__=='__main__':main()

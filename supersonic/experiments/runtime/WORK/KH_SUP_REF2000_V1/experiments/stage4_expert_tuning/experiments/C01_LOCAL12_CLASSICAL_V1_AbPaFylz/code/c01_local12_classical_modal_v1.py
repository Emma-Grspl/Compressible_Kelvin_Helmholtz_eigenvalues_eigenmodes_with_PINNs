#!/usr/bin/env python3
"""C01 local-12 independent classical+modal study; no REF2000 values in solver.

Reuses (without editing) the already qualified Blumen V1 path and the S4AB
V2 shooting/strict spectral+modal engine. Target coordinates are *only* from
GEOMETRY_V1. No REFERENCE_2000 values are used as seeds, checks, or targets.

Unresolved cases are reported, not exported as training anchors.
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, math, sys, traceback
from pathlib import Path
import numpy as np
import pandas as pd

S4_REL=Path('KH_SUP_REF2000_V1/experiments/stage4_expert_tuning')
N=12
TOL=1e-5
OVERLAP=.95

def need(ok,msg):
    if not ok: raise RuntimeError('STOP: '+str(msg))

def readj(p): return json.loads(Path(p).read_text())

def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for c in iter(lambda:f.read(1<<20),b''): h.update(c)
    return h.hexdigest()

def write_new(p,data):
    with Path(p).open('x',encoding='utf8') as f:
        json.dump(data,f,indent=2,sort_keys=True,allow_nan=False,ensure_ascii=False,default=str)
        f.write('\n')

def loadmod(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    need(spec and spec.loader,f'cannot import {path}')
    mod=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=mod
    spec.loader.exec_module(mod)
    return mod

def coord(p): return (round(float(p['Mach']),9),round(float(p['alpha']),9))
def z(p): return complex(float(p['cr']),float(p['ci']))
def node(r): return {'M':float(r['Mach']),'alpha':float(r['alpha']), 'cr':float(r['cr']),'ci':float(r['ci']),'residual':0.0}

def paths(a):
    s4=a.work/S4_REL
    base=a.base
    geometry=a.geometry
    p={
        'geometry_manifest':geometry/'00_GEOMETRY_MANIFEST.json',
        'new12':geometry/'01_C01_NEW12_TO_COMPUTE.csv',
        'master115':a.modal115,
        'old20':base/'datasets/S4_A1_C01_anchors.csv',
        'v1':s4/'tools/blumen_continuation_v1.py',
        'v3':s4/'tools/blumen_modal_continuity_v3.py',
        'v2_engine':s4/'s4ab_blumen_branch_11_v2_5T0UD9wf/code/s4ab_blumen_branch_11_v2.py',
        'v1_forward':s4/'classical_A2_Blumen_continuation_v1/01_CONTINUATION.json',
        'v2_reverse':s4/'classical_A2_Blumen_reverse_sym_v2/02_VERDICT.json',
        'v3_modal_audit':s4/'classical_A2_Blumen_modal_continuity_v3/01_MODAL_CONTINUITY.json',
        'nominal_loader':base/'code/scripts/pinn_supersonic/modal_n76_supervision_v1.py',
    }
    for key,path in p.items(): need(path.is_file(),f'missing {key}: {path}')
    need(s4.is_dir() and base.is_dir() and geometry.is_dir(),'invalid directories')
    need(geometry.parent.resolve()==(s4/'experiments').resolve(), 'geometry not in Stage4/experiments')
    need(a.out.parent.resolve()==(s4/'experiments').resolve(), 'output must be separate Stage4/experiments child')
    need(a.out.is_dir() and not a.out.is_symlink(),'output must be an existing new non-symlink directory')
    return s4,p

def checks(a):
    s4,p=paths(a)
    geo=readj(p['geometry_manifest'])
    need(geo['status']=='GEOMETRY_ONLY__NOT_TRAINING_READY' and geo['target_anchor_count']==12 and geo['modal_master_count']==115,'invalid geometry manifest')
    need(geo['ref2000_test_count']==2000 and geo['train_test_coordinate_intersection']==0 and geo['new_master_intersection']==0,'training/test overlap in geometry')
    for name,expected in geo['source_sha256'].items():
        file=Path(name)
        need(file.is_file() and digest(file)==expected,'geometry source hash changed: '+name)
    new=pd.read_csv(p['new12'])
    need(len(new)==N and len(set(map(coord,new.to_dict('records'))))==N,'invalid twelve anchor coords')
    need(new['region'].value_counts().to_dict()=={'LOW':6,'HIGH':6}, 'expected six anchors in each specialist region')
    need(set(map(coord,new.to_dict('records')))=={(round(float(m),9),round(float(x),9)) for m,x in geo['target_coordinates']}, 'Candidate coordinates changed since preflight')
    old=pd.read_csv(p['old20']);master=pd.read_csv(p['master115'])
    need(len(old)==20 and len(master)==115,'old anchor/modal inventory changed')
    need(master.anchor_id.astype(int).tolist()==list(range(115)), 'modal115 indices must be 0..114')
    need(not set(map(coord,new.to_dict('records')))&set(map(coord,master.to_dict('records'))),'new coords overlap old modal master')
    need(readj(p['v2_reverse']).get('reverse_full_grid_pass') is True,'historical V1 branch reverse audit not valid')
    modeaudit=readj(p['v3_modal_audit'])
    need(modeaudit.get('n_flagged_core20')==0 and modeaudit.get('n_pairs')==34,'historical V1 modal continuity not valid')
    forward=readj(p['v1_forward']).get('forward',[])
    need(len(forward)==35 and all(v['spectral']['pass'] for v in forward),'35 historical Blumen roots not qualified')
    # Preserve the source-index hashes supplied by Stage4 geometry without ever
    # reading the REF2000 eigenvalues; only its file checksum is checked above.
    return s4,p,new,old,master,forward

def mkengine(a,s4,p,forward):
    # Avoid V2.Engine.__init__(): that initializer verifies a DIFFERENT 11-point
    # REF2000 review. Reuse only the numerical operations of the frozen engine.
    v2=loadmod('c01_new8_v2_engine_readonly',p['v2_engine'])
    v1=loadmod('c01_new8_v1_blumen_readonly',p['v1'])
    v3=loadmod('c01_new8_v3_modal_readonly',p['v3'])
    base,*_=v1.sources(s4)  # validates frozen Stage3 SHA and P1/P3 sources
    science=v1.load_science(base)
    eng=v2.Engine.__new__(v2.Engine)
    eng.work=a.work;eng.out=a.out;eng.s4=s4;eng.files=p
    eng.v1=v1;eng.v3=v3;eng.v4=None
    (eng.helper,eng.config,eng.campaign,eng.audit,
     eng.modal,eng.settings,eng.prod)=science
    eng.old=forward
    eng._strictmodal={};eng._maxsteps=0
    return eng,v2

def validated_nominal_arrays(eng,nd):
    """Export actual reconstructed nominal mode in the historical loader format."""
    M=float(nd['M']);alpha=float(nd['alpha'])
    settings=[x for x in eng.config['modal_settings'] if x['id']=='modal_nominal']
    need(len(settings)==1,'expected exactly one modal_nominal setting')
    conf=dict(eng.prod);conf.update(settings[0])
    arr,metrics=eng.modal.reconstruct_mode(
        row=pd.Series({'alpha':alpha,'cr':nd['cr'],'ci':nd['ci'],'matching_y':1.0}),
        Mach=M,config=conf)
    def field(n):
        return np.asarray(arr[n]).reshape(-1) if n in arr else None
    y=field('y'); need(y is not None and len(y)>=128 and np.all(np.diff(y)>0),'modal nominal y invalid')
    r=field('p_real');im=field('p_imag');p=field('p')
    if p is None:
        need(r is not None and im is not None,'nominal complex pressure absent')
        p=r.astype(float)+1j*im.astype(float)
    p=np.asarray(p,dtype=complex)
    k=field('kappa');q=field('q');g=field('gamma')
    if g is None and 'gamma_real' in arr and 'gamma_imag' in arr:
        g=np.asarray(arr['gamma_real']).reshape(-1)+1j*np.asarray(arr['gamma_imag']).reshape(-1)
    if (k is None or q is None) and g is not None:
        g=np.asarray(g,dtype=complex)
        if k is None:k=g.real
        if q is None:q=g.imag
    need(k is not None and q is not None,'kappa/q/gamma absent in nominal reconstruction; DO NOT synthesize modes')
    k=np.asarray(k,dtype=float);q=np.asarray(q,dtype=float)
    need(all(len(x)==len(y) for x in (p,k,q)),'nominal modal shape mismatch')
    need(all(np.isfinite(x).all() for x in (y,p.real,p.imag,k,q)), 'non-finite nominal mode')
    sel=np.flatnonzero(np.abs(y)<=40.0+1e-12)
    need(len(sel)>=128, 'nominal grid insufficient for frozen 128-point supervision')
    need(abs(p[np.argmin(abs(y))])>=1e-14,'nominal central mode amplitude degenerate')
    return {
        'modal_nominal__y':np.asarray(y,float),
        'modal_nominal__p_real':np.asarray(p.real,float),
        'modal_nominal__p_imag':np.asarray(p.imag,float),
        'modal_nominal__kappa':np.asarray(k,float),
        'modal_nominal__q':np.asarray(q,float),
    },{k:float(metrics[k]) for k in ('gamma_mismatch_at_match','mu_left','mu_right', 'left_far_amplitude','right_far_amplitude')}

def endpoint_record(eng,x,other):
    return {'end':{k:float(x[-1][k]) for k in ('M','alpha','cr','ci')},
            'n_steps':len(x)-1,
            'min_modal_overlap':min(float(v['overlap_prev']) for v in x[1:]),
            'max_eigenvalue_jump':max(float(v['abs_delta_c']) for v in x[1:]),
            'strict_spectral_modal_pass':bool(other['spectral']['pass'] and other['modal']['pass']),
            'trajectory':[{k:float(p[k]) for k in ('M','alpha','cr','ci')} for p in x]}

def solve_one(a,idx):
    s4,p,new,old,master,forward=checks(a)
    verify_manifest(a)
    need(0<=idx<N,'array index must be 0..11')
    t=new.iloc[idx];M=float(t.Mach);alpha=float(t.alpha)
    fn=a.out/'targets'/f'NEW_{idx:02d}.json'
    modefile=a.out/'modes'/f'new_c01_local_anchor_{115+idx:03d}.npz'
    need(not fn.exists() and not modefile.exists(),f'existing output for index {idx}; do not overwrite')
    eng,mod=mkengine(a,s4,p,forward)
    seedrow=min(eng.old,key=lambda q:abs(float(q['alpha'])-alpha))
    seed={'M':1.1,'alpha':float(seedrow['alpha']), 'cr':float(seedrow['cr']),
          'ci':float(seedrow['ci']),'residual':0.}
    res={'index':idx,'anchor_id':115+idx,'Mach':M,'alpha':alpha,
         'seed_source':'certified Blumen V1 M=1.1 35-point trajectory',
         'seed':seed,'routes':{},'status':'UNRESOLVED_CLASSICAL',
         'uses_test2000_as_solver_seed':False,'trained':False,'frozen_modified':False}
    routes={}
    for order in ('M_FIRST','ALPHA_FIRST'):
        try:
            eng._maxsteps=0
            tr,gate=eng.route(seed,M,alpha,order)
            need(gate['spectral']['pass'] and gate['modal']['pass'],'strict endpoint gate unsuccessful')
            res['routes'][order]=endpoint_record(eng,tr,gate)
            routes[order]=tr
        except (KeyError,AttributeError,ImportError,TypeError,NameError):
            raise  # programming errors must surface, never masquerade as a scientific verdict
        except Exception as ex:
            res['routes'][order]={'error':repr(ex)[:1500]}
    if len(routes)==2:
        ea=routes['M_FIRST'][-1];eb=routes['ALPHA_FIRST'][-1]
        diff=abs(z(ea)-z(eb));ov=eng.overlap(ea,eb)
        res['cross_route']={'abs_delta_c':float(diff),'modal_overlap':float(ov)}
        if diff<=TOL and ov>=OVERLAP:
            try:
                eng._maxsteps=0
                res['reverse_M_first']={'pass':True,**eng.reverse(routes['M_FIRST'])}
            except (KeyError,AttributeError,ImportError,TypeError,NameError):raise
            except Exception as ex:
                res['reverse_M_first']={'pass':False,'reason':repr(ex)[:800]}
            # For M=1.1, M_FIRST and ALPHA_FIRST trace the same geometric leg;
            # use a separate certified V1 origin for an independent comparison.
            if abs(M-1.1)<1e-10:
                alternatives=[q for q in eng.old if abs(float(q['alpha'])-float(seed['alpha']))>1e-10]
                extra=min(alternatives,key=lambda q:abs(float(q['alpha'])-alpha))
                independent={'M':1.1,'alpha':float(extra['alpha']),
                             'cr':float(extra['cr']),'ci':float(extra['ci']),'residual':0.}
                try:
                    eng._maxsteps=0
                    tr=eng.leg(independent,M,alpha)
                    qual=eng.endpoint_check(tr[-1])
                    res['other_v1_seed']={'seed':independent,
                                          'abs_delta_c':float(abs(z(tr[-1])-z(ea))),
                                          'modal_overlap':float(eng.overlap(tr[-1],ea)),
                                          'strict_pass':bool(qual['spectral']['pass'] and qual['modal']['pass'])}
                except (KeyError,AttributeError,ImportError,TypeError,NameError):raise
                except Exception as ex:
                    res['other_v1_seed']={'error':repr(ex)[:800]}
            independent_ok=(abs(M-1.1)>1e-10 or
                            (res.get('other_v1_seed',{}).get('strict_pass',False) and
                             res['other_v1_seed']['abs_delta_c']<=TOL and
                             res['other_v1_seed']['modal_overlap']>=OVERLAP))
            # We require a reversed round-trip from the original certified V1 seed
            # before granting automatic training authority. Mirrored/ambiguous
            # return is not a fail of the root, just an unresolved certificate.
            if res['reverse_M_first'].get('pass') and independent_ok:
                nominal,metric=validated_nominal_arrays(eng,ea)
                np.savez_compressed(modefile,**nominal)
                need(modefile.is_file(),'nominal NPZ not written')
                with np.load(modefile,allow_pickle=False) as f:
                    need(set(nominal).issubset(f.files),'NPZ fields missing')
                res['status']='QUALIFIED_BLUMEN_ANCHOR_AND_MODAL'
                res['cr']=float(ea['cr']);res['ci']=float(ea['ci'])
                res['modal_npz']=str(modefile)
                res['modal_npz_sha256']=digest(modefile)
                res['nominal_metrics']=metric
                res['endpoint_checks']='multi_grid_spectral + nominal_strict_modal + 2_paths + reverse + original_Bluemen_V1_origin'
            else:
                res['status']='MATCHED_BRANCH_WITH_UNRESOLVED_REVERSE_OR_INDEPENDENCE'
    write_new(fn,res)
    print('C01_LOCAL12',idx,'M=',M,'alpha=',alpha,'STATUS=',res['status'],flush=True)
    if res['status']!='QUALIFIED_BLUMEN_ANCHOR_AND_MODAL':
        print('NOT_TRAINING_READY; no fallback reference value invented',flush=True)
    return res

def manifest(a):
    s4,p,new,old,master,forward=checks(a)
    return {'version':'C01_LOCAL12_CLASSICAL_MODAL_V1',
            'geometry':str(a.geometry),'base':str(a.base),
            'work':str(a.work),'out':str(a.out),
            'source_sha256':{str(q):digest(q) for q in p.values()},
            'script_sha256':digest(Path(__file__).resolve()),
            'target_coordinates':[[float(x.Mach),float(x.alpha)] for x in new.itertuples()],
            'num_targets':12,'train_test_overlap':0,'test_values_read_by_solver':False,
            'no_reference_edits':True,'no_frozen_edits':True,'no_training':True}

def verify_manifest(a):
    need(readj(a.out/'00_MANIFEST.json')==manifest(a),'preflight source hash or manifest drift')

def smoke(a):
    verify_manifest(a)
    s4,p,_,_,_,forward=checks(a)
    eng,mod=mkengine(a,s4,p,forward)
    n=[]
    for x in forward[:2]:
        n.append({'M':1.1,'alpha':x['alpha'],'cr':x['cr'],'ci':x['ci']})
    ov=eng.overlap(*n)
    need(ov>=OVERLAP,'historical adjacent Blumen modes fail overlap')
    print('SMOKE_C01_LOCAL12_PASS mode_overlap=',ov,'REF2000_VALUES_USED=NO',flush=True)

def report(a):
    verify_manifest(a)
    s4,p,new,old,master,forward=checks(a)
    rows=[];summary=[]
    for idx in range(N):
        path=a.out/'targets'/f'NEW_{idx:02d}.json'
        if not path.is_file():
            summary.append({'index':idx,'status':'MISSING_JOB_RESULT'})
            continue
        q=readj(path)
        need(int(q['index'])==idx,'wrong target index')
        summary.append({'index':idx,'Mach':q['Mach'],'alpha':q['alpha'],'status':q['status']})
        if q['status']=='QUALIFIED_BLUMEN_ANCHOR_AND_MODAL':
            mode=Path(q['modal_npz'])
            need(mode.is_file() and digest(mode)==q['modal_npz_sha256'],'modal file missing or changed')
            rows.append({'anchor_id':int(q['anchor_id']),'Mach':float(q['Mach']),'alpha':float(q['alpha']),
                         'cr':float(q['cr']),'ci':float(q['ci']),
                         'global_master_split':'train',
                         'mode_npz':str(mode),'mode_npz_sha256':str(q['modal_npz_sha256']),
                         'source_result':str(path),'source_result_sha256':digest(path),
                         'modal_status':'QUALIFIED_BLUMEN_V1_DUAL_ROUTE_REVERSE_MODES'})
    count=len(rows)
    out={'n_expected':N,'n_qualified':count,'n_unresolved':N-count,
         'targets':summary, 'mode_npz_generated':count,
         'ref2000_modified':False,'baseline_modified':False,
         'train_allowed_only_after_12_of_12_and_versioned_115_to_127_loader':True,
         'status':'ALL12_QUALIFIED_REQUIRE_VERSIONED_MODAL_LOADER' if count==N else 'INCOMPLETE_DO_NOT_TRAIN'}
    write_new(a.out/'03_CLASSICAL12_SUMMARY.json',out)
    if count==N:
        df=pd.DataFrame(rows)
        df[['Mach','alpha','cr','ci']].to_csv(a.out/'02_NEW12_CLASSICAL.csv',index=False)
        # Keep old 115 index unchanged; append only 12 newly certified entries.
        index=pd.concat([master,pd.DataFrame(rows)],ignore_index=True)
        need(len(index)==127 and index['anchor_id'].nunique()==127, 'modal index 127 invalid')
        need(len(index[['Mach','alpha']].drop_duplicates())==127,'duplicate modal coordinates')
        index.to_csv(a.out/'04_MODAL_REFERENCE_INDEX_127_CANDIDATE.csv',index=False)
    print('C01_LOCAL12_REPORT',out['status'],'QUALIFIED',count,'/',N,flush=True)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--work',type=Path,required=True)
    parser.add_argument('--base',type=Path,required=True)
    parser.add_argument('--geometry',type=Path,required=True)
    parser.add_argument('--modal115',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--stage',choices=['prepare','smoke','one','report'],required=True)
    parser.add_argument('--index',type=int)
    a=parser.parse_args()
    for n in ('work','base','geometry','modal115','out'):setattr(a,n,getattr(a,n).expanduser().resolve())
    if a.stage=='prepare':
        m=manifest(a)
        need(not (a.out/'00_MANIFEST.json').exists(),'manifest exists; this is an immutable run')
        write_new(a.out/'00_MANIFEST.json',m)
        print('C01_LOCAL12_PREFLIGHT=PASS n=12 baseline_unchanged=YES',flush=True)
    elif a.stage=='smoke':smoke(a)
    elif a.stage=='one':
        need(a.index is not None,'missing index')
        solve_one(a,a.index)
    elif a.stage=='report':report(a)

if __name__=='__main__':main()

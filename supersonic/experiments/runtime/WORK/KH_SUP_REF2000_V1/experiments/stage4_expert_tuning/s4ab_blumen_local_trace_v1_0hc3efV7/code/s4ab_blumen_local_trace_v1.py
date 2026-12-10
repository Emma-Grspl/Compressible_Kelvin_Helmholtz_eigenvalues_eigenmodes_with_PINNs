#!/usr/bin/env python3
"""Read-only targeted follow-up to Blumen V2, at M=1.075 for IDs 157/158
and reverse-check localization for ID67. No modification of old results.
"""
import argparse
import hashlib
import importlib.util
import json
import math
import sys
import traceback
from pathlib import Path

IDS = (67, 152, 157, 158, 159)
TARGETS = (157, 158)
SEEDS = (152, 159)


def require(ok, msg):
    if not ok:
        raise RuntimeError('STOP: ' + msg)


def read(path):
    return json.loads(Path(path).read_text())


def newjson(path, obj):
    with Path(path).open('x', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, sort_keys=True, allow_nan=False)
        f.write('\n')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for x in iter(lambda: f.read(1 << 20), b''):
            h.update(x)
    return h.hexdigest()


def load_v2(path):
    spec = importlib.util.spec_from_file_location('s4ab_v2_local_trace_reuse', path)
    require(spec and spec.loader, 'could not import frozen V2 code')
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def src(prev):
    require(prev.is_dir(), 'V2 output path not found')
    p = prev/'code/s4ab_blumen_branch_11_v2.py'
    require(p.is_file(), 'V2 code snapshot missing')
    records={}
    for i in IDS:
        f=prev/f'targets/ID{i:04d}_BRANCH.json'
        require(f.is_file(), f'missing V2 target {i}')
        records[i]=read(f)
        require(int(records[i]['target_id'])==i, 'mismatched target id')
    for i in SEEDS:
        require(records[i]['status']=='ORIGINAL_CONSISTENT_WITH_TRACKED_BLUMEN_BRANCH',
                f'ID{i} not qualified as source in V2')
        require(abs(records[i]['Mach']-1.075)<1e-12, 'source Mach drift')
        require(abs(complex(records[i]['tracked_branch']['cr'], records[i]['tracked_branch']['ci']) - complex(records[i]['original_reference']['cr'], records[i]['original_reference']['ci']))<1e-4,
                'source original and tracked root differ')
    require(records[67]['status']=='UNRESOLVED_CONTINUATION', 'ID67 changed status')
    for i in TARGETS:
        require(records[i]['status']=='UNRESOLVED_CONTINUATION', f'ID{i} changed status')
        require(abs(records[i]['Mach']-1.075)<1e-12, 'target Mach drift')
    return p,records


def init_work(work,prev,out):
    require(work.is_dir(), 'WORK does not exist')
    require(out.is_dir() and not out.is_symlink(), 'output dir missing/unsafe')
    require(out.resolve().parent == (work/'KH_SUP_REF2000_V1/experiments/stage4_expert_tuning').resolve(),
            'output must be fresh Stage4 folder')
    p,records=src(prev)
    m={'purpose':'Fixed-M alpha continuation from already certified ID152/159 to ID157/158; locate ID67 reverse discrepancy',
       'input_v2_output':str(prev.resolve()),'input_v2_source':str(p.resolve()),
       'input_v2_sha256':sha(p),'record_sha256':{str(i):sha(prev/f'targets/ID{i:04d}_BRANCH.json') for i in IDS},
       'ids':list(IDS), 'reference_edits':False,'training':False,
       'strict':{'M':1.075,'alpha_step_max':0.001,'max_complex_step':0.005,'modal_overlap_min':0.99},
       'verification':'not a proof of global branch uniqueness'}
    return m,records,p


def setup(args):
    work=args.work.expanduser().resolve()
    prev=args.previous.expanduser().resolve()
    out=args.output.expanduser().resolve()
    manifest,records,path=init_work(work,prev,out)
    return work,prev,out,manifest,records,path


def prepare(args):
    _,_,out,manifest,_,_=setup(args)
    require(not (out/'00_MANIFEST.json').exists(), 'preflight exists')
    newjson(out/'00_MANIFEST.json',manifest)
    print('PREFLIGHT_OK=YES', flush=True)
    print('WORK_SCOPE=S4_AB_ONLY IDS=67,157,158; SEED_IDs=152,159; TRAINING=NO',flush=True)


def ensure_manifest(args):
    work,prev,out,manifest,records,path=setup(args)
    require(read(out/'00_MANIFEST.json')==manifest,'input V2 changed since preflight')
    return work,prev,out,records,path


def node(record, mod):
    old=record['original_reference']
    return {'M':float(record['Mach']),'alpha':float(record['alpha']),
            'cr':float(old['cr']),'ci':float(old['ci']),'residual':0.}


def z(row):
    return complex(float(row['cr']),float(row['ci']))


def trace_one(eng,mod,seedrec,targetrec):
    seed=node(seedrec,mod);target=node(targetrec,mod)
    # Stronger step control than V2. Avoid accepting a large eigensolution jump
    # based solely on phase-invariant high modal overlap.
    eng._maxsteps=0
    path=[dict(seed)]+eng.leg(seed,float(target['M']),float(target['alpha']))
    endpoint=path[-1]
    checked=eng.endpoint_check(endpoint)
    spectral_delta=float(abs(z(endpoint)-z(target)))
    modal_to_original=float(eng.overlap(endpoint,target))
    forward={'from':int(seedrec['target_id']),'to':int(targetrec['target_id']),
             'end':mod.cdict(z(endpoint)), 'distance_to_original':spectral_delta,
             'mode_overlap_with_original':modal_to_original,
             'trajectory':[{'M':float(q['M']),'alpha':float(q['alpha']),
                            'cr':float(q['cr']),'ci':float(q['ci'])} for q in path],
             'max_eigenvalue_jump':max(float(q['abs_delta_c']) for q in path[1:]),
             'min_step_modal_overlap':min(float(q['overlap_prev']) for q in path[1:]),
             'endpoint_spectral_modal_validated':bool(checked['spectral']['pass'] and checked['modal']['pass'])}
    try:
        eng._maxsteps=0
        reverse=[dict(endpoint)]+eng.leg(endpoint,seed['M'],seed['alpha'])
        back=reverse[-1]
        forward['reverse']={'distance_to_seed':float(abs(z(back)-z(seed))),
                            'mode_overlap_with_seed':float(eng.overlap(back,seed)),
                            'min_step_modal_overlap':min(float(q['overlap_prev']) for q in reverse[1:]),
                            'end':mod.cdict(z(back))}
    except Exception as ex:
        forward['reverse']={'error':type(ex).__name__+': '+str(ex)[:500]}
    return forward


def inspect_67(eng,mod,record):
    path=record.get('route_M_FIRST',{}).get('trajectory',[])
    require(len(path)>3,'missing V2 ID67 first route trajectory')
    now=dict(path[-1]);out=[]
    for i in range(len(path)-2,-1,-1):
        older=path[i]
        try:
            eng._maxsteps=0
            steps=eng.step(now,float(older['M']),float(older['alpha']))
            new=steps[-1]
            d=float(abs(z(new)-z(older)))
            q={'reverse_to_index':i,'M':older['M'],'alpha':older['alpha'],
               'reference_ci':older['ci'],'reverse_ci':new['ci'],
               'distance_to_outbound':d,'overlap_with_outbound':float(eng.overlap(new,older))}
            out.append(q)
            if d>1e-5:
                return {'status':'FIRST_REVERSE_DISAGREEMENT_LOCALIZED','waypoints_checked':out,'first_difference':q}
            now=new
        except Exception as ex:
            return {'status':'REVERSE_NUMERICAL_ERROR','waypoints_checked':out,
                    'error_at_index':i,'error':type(ex).__name__+': '+str(ex)[:500]}
    return {'status':'REVERSE_CLOSED_ON_RECHECK','waypoints_checked':out,
            'return_abs_error':abs(z(now)-z(path[0]))}


def run(args):
    work,prev,out,records,path=ensure_manifest(args)
    mod=load_v2(path)
    # Do not edit the V2 source: adapt only the new module instance.
    mod.A_STEP=0.001
    mod.Z_STEP=0.005
    mod.MIN_OVERLAP=0.99
    mod.MAX_ADAPT=8
    eng=mod.Engine(work,out)
    report={'input_v2':str(prev),'alpha_traces':[],'id67_reverse':None}
    for tid in TARGETS:
        for sid in SEEDS:
            print(f'[TRACE] ID{sid} -> ID{tid}',flush=True)
            try:
                result=trace_one(eng,mod,records[sid],records[tid])
                print('  predicted ci=',result['end']['ci'],
                      ' delta=',result['distance_to_original'],flush=True)
            except (KeyError,AttributeError,TypeError,NameError,ImportError):
                raise
            except Exception as ex:
                result={'from':sid,'to':tid,'status':'NUMERICALLY_UNRESOLVED',
                        'exception':type(ex).__name__+': '+str(ex)[:600]}
                print('  NUMERICALLY_UNRESOLVED:',result['exception'],flush=True)
            report['alpha_traces'].append(result)
            newjson(out/f'01_TRACE_FROM_{sid}_TO_{tid}.json',result)
    print('[ID67] Locate reverse mismatch',flush=True)
    report['id67_reverse']=inspect_67(eng,mod,records[67])
    newjson(out/'02_ID67_REVERSE_DIAGNOSTIC.json',report['id67_reverse'])
    newjson(out/'03_TARGETED_REPORT.json',report)
    print('TARGETED_DIAGNOSTICS_COMPLETE=YES',flush=True)
    print('ID67:',report['id67_reverse']['status'],flush=True)
    print('READ_ONLY_REFERENCE=YES  PINN_TRAINING=NO',flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--stage',required=True,choices=('preflight','run'))
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--previous',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.stage=='preflight':prepare(args)
    else:run(args)

if __name__=='__main__':main()

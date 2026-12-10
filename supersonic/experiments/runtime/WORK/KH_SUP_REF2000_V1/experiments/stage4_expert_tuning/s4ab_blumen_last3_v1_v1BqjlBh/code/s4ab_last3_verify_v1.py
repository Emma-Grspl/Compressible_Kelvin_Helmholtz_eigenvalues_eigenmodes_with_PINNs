#!/usr/bin/env python3
"""Read-only last 3 REF2000 references: ID87 split-leg Blumen continuation,
ID244/246 short fixed-M continuation from certified neighbours ID245/247.
No reference edits, no PINN. Does not weaken numerical convergence gates.
"""
from __future__ import annotations
import argparse, csv, hashlib, importlib.util, json, math, sys, traceback
from pathlib import Path

REL = Path('KH_SUP_REF2000_V1/experiments/stage4_expert_tuning')
V2='s4ab_blumen_branch_11_v2_5T0UD9wf'
REVIEW='s4ab_screenpass42_branch_v1_cMJFkkt1'
FIXED='blumen_ref2000_196_198_S4AB_v1_3fxI3pAI'
IDS=(87,244,246)
REF_SEEDS=(245,247)


def check(cond,msg):
    if not cond: raise RuntimeError('STOP: '+msg)


def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''): h.update(chunk)
    return h.hexdigest()


def load_json(p): return json.loads(p.read_text())


def write_json(p,data):
    with p.open('x',encoding='utf-8') as f:
        json.dump(data,f,indent=2,sort_keys=True,allow_nan=False,ensure_ascii=False)
        f.write('\n')


def module_from(path):
    spec=importlib.util.spec_from_file_location('last3_frozen_v2_solver',path)
    check(spec is not None and spec.loader is not None,'cannot load V2 solver')
    mod=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=mod
    spec.loader.exec_module(mod)
    return mod


def source_paths(work):
    s4=work/REL
    p={
      'v2code':s4/V2/'code/s4ab_blumen_branch_11_v2.py',
      'review_summary':s4/REVIEW/'03_REVIEW_SUMMARY.json',
      'fixed_ref':s4/FIXED/'03_REF2000_CORRECTED_ID196_198.csv',
      'fixed_failures':s4/FIXED/'10_FAILURES_GT5_FIXED_NORMALIZATION.csv',
    }
    for tid in (*IDS,*REF_SEEDS):
        p[f'id{tid}']=s4/REVIEW/'targets'/f'ID{tid:04d}_BLUMEN_REVIEW.json'
    for name,src in p.items(): check(src.is_file(),f'missing {name}: {src}')
    return s4,p


def inputs(work):
    s4,p=source_paths(work)
    with p['fixed_ref'].open(newline='') as f:
        refs={int(r['target_id']):r for r in csv.DictReader(f)}
    check(len(refs)==2000,'reference not 2000 unique rows')
    with p['fixed_failures'].open(newline='') as f:
        failures={int(r['target_id']):r for r in csv.DictReader(f)}
    check(len(failures)==56,'historical fixed-scale 56 failures mismatch')
    review=load_json(p['review_summary'])
    check(review['fixed_gt5_failures']==56 and review['anchor_overlap']==0,
          'not the accepted S4_AB audit')
    for tid in IDS:
        check(tid in failures, f'ID{tid} not in the 56 failed points')
        check(load_json(p[f'id{tid}'])['status']=='UNRESOLVED_CONTINUATION',
              f'ID{tid} is no longer unresolved')
    for tid in REF_SEEDS:
        check(load_json(p[f'id{tid}'])['status']=='ORIGINAL_SUPPORTED_BY_BLUMEN_CONTINUATION',
              f'ID{tid} not a qualified Blumen seed')
    return p,refs


def root(node):return complex(float(node['cr']),float(node['ci']))


def norm(node):
    return {'M':float(node['Mach']),'alpha':float(node['alpha']),
            'cr':float(node['cr']),'ci':float(node['ci']),'residual':0.0}


def grid_diagnostic(eng,node):
    # Keep ALL original strict grid thresholds: never relabel failed convergence as pass.
    eng.v1.MACH=float(node['M'])
    s=eng.v1.qualify(eng.helper,eng.campaign,eng.settings,eng.prod,float(node['alpha']),node)
    out={'pass':bool(s['pass']),'issues':s['issues'],'settings':{}}
    for k,v in s['settings'].items():
        if v is None: out['settings'][k]=None;continue
        out['settings'][k]={**{x:float(v[x]) for x in ('cr','ci','residual')},
                            'difference_from_ref':float(abs(root(v)-root(node)))}
    return out


def leg_splitter(eng,mod):
    original=eng.leg
    def leg(previous,M,a):
        m0=float(previous['M']);a0=float(previous['alpha'])
        n=max(1,math.ceil(abs(M-m0)/mod.M_STEP),math.ceil(abs(a-a0)/mod.A_STEP))
        if n<=60: return original(previous,M,a)
        pieces=math.ceil(n/45)
        points=[];current=previous
        for k in range(1,pieces+1):
            f=k/pieces
            M1=m0+(M-m0)*f;a1=a0+(a-a0)*f
            segment=original(current,M1,a1)
            points.extend(segment);current=segment[-1]
        return points
    eng.leg=leg


def route_87(eng,mod,original):
    # Same engine/gates, but split paths longer than its purely administrative 60-step cap.
    leg_splitter(eng,mod)
    a=float(original['alpha']);M=float(original['M'])
    nearest=min(eng.old,key=lambda z:abs(float(z['alpha'])-a))
    seed={'M':1.1,'alpha':float(nearest['alpha']),
          'cr':float(nearest['cr']),'ci':float(nearest['ci']),'residual':0.0}
    data={'target_id':87,'method':'two original V2 routes with long legs partitioned',
          'reference':{'cr':original['cr'],'ci':original['ci']},'seed':seed,
          'paths':{},'reference_grid_check':None}
    trajectories={}
    for order in ('M_FIRST','ALPHA_FIRST'):
        try:
            eng._maxsteps=0
            path,checks=eng.route(seed,M,a,order)
            last=path[-1]
            details={
              'end':{k:float(last[k]) for k in ('M','alpha','cr','ci')},
              'n_steps':len(path)-1,
              'distance_to_reference':float(abs(root(last)-root(original))),
              'min_step_modal_overlap':min(float(x['overlap_prev']) for x in path[1:]),
              'spectral_modal_gate_pass':bool(checks['spectral']['pass'] and checks['modal']['pass']),
              'mode_overlap_with_reference':float(eng.overlap(last,original)),
              'reverse':None,
            }
            try:
                details['reverse']={'pass':True,**eng.reverse(path)}
            except (KeyError,TypeError,AttributeError,ImportError,NameError): raise
            except Exception as ex:
                details['reverse']={'pass':False,'reason':repr(ex)[:400]}
            data['paths'][order]=details
            trajectories[order]=last
        except (KeyError,TypeError,AttributeError,ImportError,NameError): raise
        except Exception as ex:
            data['paths'][order]={'error':repr(ex)[:600]}
    if len(trajectories)==2:
        data['cross_route_distance']=float(abs(root(trajectories['M_FIRST'])-root(trajectories['ALPHA_FIRST'])))
        data['cross_route_modal_overlap']=float(eng.overlap(*trajectories.values()))
    else:
        data['cross_route_distance']=None
    try: data['reference_grid_check']=grid_diagnostic(eng,original)
    except (KeyError,TypeError,AttributeError,ImportError,NameError): raise
    except Exception as ex:data['reference_grid_check']={'error':repr(ex)[:600]}
    passed=[q for q in data['paths'].values() if 'end' in q and q['distance_to_reference']<1e-4
            and q['mode_overlap_with_reference']>=.95 and q['spectral_modal_gate_pass']]
    data['verdict']='TWO_ROUTES_SUPPORTED' if len(passed)==2 and data['cross_route_distance'] is not None and data['cross_route_distance']<1e-5 else ('ONE_ROUTE_SUPPORTED' if passed else 'NOT_CERTIFIED')
    return data


def short_neighbors(eng,original,refs,tid):
    M=float(original['M']);a=float(original['alpha'])
    data={'target_id':tid,'method':'local continuation at fixed Mach from certified ID245/ID247',
          'reference':{'cr':original['cr'],'ci':original['ci']},
          'direct_grid_check':None,'from_neighbor':{}}
    try: data['direct_grid_check']=grid_diagnostic(eng,original)
    except (KeyError,TypeError,AttributeError,ImportError,NameError): raise
    except Exception as ex:data['direct_grid_check']={'error':repr(ex)[:600]}
    for sid in REF_SEEDS:
        neighbor=norm(refs[sid]);q={}
        check(abs(float(neighbor['M'])-M)<1e-12,'neighbor Mach mismatch')
        try:
            eng._maxsteps=0
            part=eng.leg(neighbor,M,a)
            end=part[-1]
            cert=eng.endpoint_check(end)
            q={'n_adaptive_steps':len(part),
               'end':{k:float(end[k]) for k in ('cr','ci')},
               'difference_from_reference':float(abs(root(end)-root(original))),
               'direct_modal_overlap_with_reference':float(eng.overlap(end,original)),
               'min_step_modal_overlap':min(float(z['overlap_prev']) for z in part),
               'strict_spectral_modal_pass':bool(cert['spectral']['pass'] and cert['modal']['pass']),
               'reverse':None}
            try:
                backward=eng.leg(end,M,float(neighbor['alpha']))[-1]
                q['reverse']={'distance_to_neighbor':float(abs(root(backward)-root(neighbor))),
                              'modal_overlap_with_neighbor':float(eng.overlap(backward,neighbor)),
                              'mirror_distance':float(abs(root(backward)+root(neighbor).conjugate()))}
            except (KeyError,TypeError,AttributeError,ImportError,NameError): raise
            except Exception as ex:q['reverse']={'error':repr(ex)[:400]}
        except (KeyError,TypeError,AttributeError,ImportError,NameError): raise
        except Exception as ex:q={'error':repr(ex)[:600]}
        data['from_neighbor'][str(sid)]=q
    good=[]
    for q in data['from_neighbor'].values():
        if q.get('strict_spectral_modal_pass') and q['difference_from_reference']<1e-4 and q['direct_modal_overlap_with_reference']>=.95:
            good.append(q)
    data['n_strict_qualified_matching_paths']=len(good)
    data['verdict']='TWO_NEIGHBOR_PATHS_SUPPORTED' if len(good)==2 else ('ONE_NEIGHBOR_PATH_SUPPORTED' if len(good)==1 else 'NOT_CERTIFIED')
    return data


def preflight(work,out):
    s4,p=source_paths(work)
    check(out.is_dir() and out.parent.resolve()==s4.resolve(),'output location must be new Stage4 child')
    _,refs=inputs(work)
    manifest={'work':str(work),'reference_count':len(refs),'target_ids':list(IDS),
              'neighbor_ids':list(REF_SEEDS),'inputs':{k:{'path':str(v),'sha256':digest(v)} for k,v in p.items()},
              'script_sha256':digest(Path(__file__).resolve()),
              'frozen_assets_modified':False,'model_training':False,'numerical_tolerances_relaxed':False}
    write_json(out/'00_MANIFEST.json',manifest)
    print('PREFLIGHT_LAST3=PASS. Target 87 path partition; 244/246 use certified 245/247. No baselines modified.')


def verify(work,out):
    p,refs=inputs(work)
    m=load_json(out/'00_MANIFEST.json')
    check(str(work)==m['work'],'WORK changed')
    check({k:{'path':str(v),'sha256':digest(v)} for k,v in p.items()}==m['inputs'], 'source changed')
    check(digest(Path(__file__).resolve())==m['script_sha256'],'script changed')
    return p,refs


def run_one(work,out,tid):
    p,refs=verify(work,out)
    check(tid in IDS,'incorrect ID')
    mod=module_from(p['v2code'])
    eng=mod.Engine(work,out)
    orig=norm(refs[tid])
    if tid==87: data=route_87(eng,mod,orig)
    else: data=short_neighbors(eng,orig,refs,tid)
    data['source_ref_sha256']=digest(p['fixed_ref'])
    data['baseline_changed']=False
    dest=out/f'ID{tid:04d}_DIAGNOSTIC.json'
    write_json(dest,data)
    print(f'ID{tid}: {data["verdict"]}; output={dest}',flush=True)


def report(work,out):
    verify(work,out)
    rr=[load_json(out/f'ID{tid:04d}_DIAGNOSTIC.json') for tid in IDS]
    check([x['target_id'] for x in rr]==list(IDS),'missing or disordered results')
    recap={'model':'S4_AB / new_baseline_complete','n_test':2000,'anchor_overlap':0,
           'references_changed':0,'pinn_retrained':False,'targets':[
             {'id':x['target_id'],'verdict':x['verdict'],
              'n_matching_strict_paths':x.get('n_strict_qualified_matching_paths'),
              'direct_grid_gate':x.get('direct_grid_check',x.get('reference_grid_check',{})).get('pass')}
             for x in rr]}
    write_json(out/'04_SUMMARY.json',recap)
    print(json.dumps(recap,ensure_ascii=False,indent=2),flush=True)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--work',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--stage',choices=('preflight','one','report'),required=True)
    ap.add_argument('--id',type=int)
    args=ap.parse_args()
    work=args.work.resolve();out=args.out.resolve()
    if args.stage=='preflight':preflight(work,out)
    elif args.stage=='one':
        check(args.id is not None,'missing --id');run_one(work,out,args.id)
    else:report(work,out)

if __name__=='__main__':main()

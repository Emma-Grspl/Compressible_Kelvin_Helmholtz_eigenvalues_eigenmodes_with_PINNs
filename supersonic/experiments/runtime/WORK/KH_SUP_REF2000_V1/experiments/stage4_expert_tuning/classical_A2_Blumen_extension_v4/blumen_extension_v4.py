#!/usr/bin/env python3
"""Continuation supersonique Blumen V4, sans modification des references historiques.

V1 exact alpha=0.160064027807 -> nouvelles isolignes a M=1.1.
P1/P3 historiques appeles par l'interface de V1, sans recodage du solveur.
Aucun champ spectral REF2000 utilise comme graine.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

VERSION = 'KH_SUP_S4_BLUMEN_EXTENSION_V4_20261022'
FROZEN_INPUT_SHA = {
    'v1_code': '935cf4411b36b67cc7e4d92ec46d5ddb97386157264c374aa1cf184373c34cfb',
    'v2_code': 'ad6e6e1086647079cb3f84650c633a728b9caa4c80a92d7da926118a428e78ca',
    'v3_code': '1201e6a62b3773746a2d7da5da916fefd43ce0f731c4a953c4f4fca41e96aeb5',
    'v1_data': '1462c299d6db695480ac8768dbbcd3481357d9e5ac8fe240dfdc2c6857ef8273',
    'v2_data': 'e69bac1d36b054462888a36c7968692bd099cc97bc566659305a2c8217d3b6a7',
    'v2_verdict': 'd2857b318f7189b6642f3d50a47dda93f2d6e8cf9514345be50ac447b6f0bac3',
    'v3_data': 'c5c83cc747bb1c0f96d38e14ac171d049a485dcb430a823350ae057bf2d2d0a2',
}
# Bornes NUMERIQUES identiques a V1 et V2. Pas de relaxation silencieuse.
MAX_STEP = 0.0025
MIN_STEP = 0.000078125
MAX_COMPLEX_STEP = 0.015
REVERSE_TOL = 1e-5
MODAL_OVERLAP_MIN = .95  # Seuil de signalement V3, non preuve de branche.
CONTOUR_TOL = .01
CORE_WINDOWS = (10.0, 20.0, 40.0)
TARGETS = (
    ('cr_015', 'cr', '0.15', .17363014, .15, True),
    ('ci_007', 'ci', '0.07', .21760771, .07, True),
    ('ci_005', 'ci', '0.05', .25334445, .05, True),
    ('ci_003', 'ci', '0.03', .28808859, .03, False),
)

def require(cond, msg):
    if not cond: raise RuntimeError('[V4 STOP] ' + msg)

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda:f.read(1<<20),b''):h.update(part)
    return h.hexdigest()

def readj(path): return json.loads(Path(path).read_text(encoding='utf-8'))

def write_new(path, obj):
    with Path(path).open('x',encoding='utf-8') as f:
        json.dump(obj, f, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        f.write('\n')

def load_module(name, filename):
    spec=importlib.util.spec_from_file_location(name, filename)
    require(spec is not None and spec.loader is not None, 'Cannot load '+str(filename))
    mod=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=mod
    spec.loader.exec_module(mod)
    return mod

def root(p):return complex(float(p['cr']),float(p['ci']))

def mirror(z):return -z.conjugate()

def quotient(z,w):return min(abs(z-w),abs(mirror(z)-w))

def filenames(s4):
    return {
      'v1_code':s4/'tools/blumen_continuation_v1.py',
      'v2_code':s4/'tools/blumen_reverse_sym_v2.py',
      'v3_code':s4/'tools/blumen_modal_continuity_v3.py',
      'v1_data':s4/'classical_A2_Blumen_continuation_v1/01_CONTINUATION.json',
      'v2_data':s4/'classical_A2_Blumen_reverse_sym_v2/01_REVERSE_CHECK.json',
      'v2_verdict':s4/'classical_A2_Blumen_reverse_sym_v2/02_VERDICT.json',
      'v3_data':s4/'classical_A2_Blumen_modal_continuity_v3/01_MODAL_CONTINUITY.json',
    }

def certified_inputs(s4):
    require(s4.name=='stage4_expert_tuning','Unexpected s4 folder')
    f=filenames(s4)
    for name,expect in FROZEN_INPUT_SHA.items():
        require(f[name].is_file(),f'Missing {name}: {f[name]}')
        require(sha(f[name])==expect, f'Historical SHA256 changed ({name}); stop instead of overriding')
    v1=load_module('blumen_v4_historical_v1',f['v1_code'])
    v3=load_module('blumen_v4_historical_v3',f['v3_code'])
    v1_dir=s4/'classical_A2_Blumen_continuation_v1'
    v1.verify(SimpleNamespace(s4=s4, out=v1_dir))
    original=readj(f['v1_data'])
    old=original['forward']
    require(len(old)==35 and abs(old[0]['alpha']-.160064027807)<1e-10,
            'Unexpected V1 35-point path')
    require(abs(old[-1]['alpha']-.09)<1e-12, 'Unexpected V1 small-alpha endpoint')
    require(all(p['spectral']['pass'] and (p.get('modal') is None or p['modal']['pass']) for p in old),
            'V1 historical convergence missing')
    rev=readj(f['v2_verdict'])
    require(rev['reverse_full_grid_pass'] is True and rev['n_forward']==35 and rev['n_reverse']==35,
            'V2 reverse audit is not complete')
    mod=readj(f['v3_data'])
    require(mod['n_pairs']==34 and mod['n_flagged_core20']==0,
            'V3 historical modal continuity incomplete')
    start=old[0]
    require(start['spectral']['pass'] and start['modal']['pass'], 'Start point numerical gates failed')
    blumen=v1.anchor(s4)
    ci=v1.xy_contours(Path(blumen['blumen_dir'])/'ci_datasets.csv')
    cr=v1.xy_contours(Path(blumen['blumen_dir'])/'cr_datasets.csv')
    geometry=[]
    for ident,comp,level,nominal,expected,required in TARGETS:
        src=ci if comp=='ci' else cr
        require(level in src,'Missing Blumen contour '+comp+'='+level)
        crossings=v1.crossings(src[level],v1.MACH)
        require(len(crossings)==1,f'Ambiguous Blumen intersection {ident}: {crossings}')
        alpha=float(crossings[0]);require(abs(alpha-nominal)<1e-7,
                f'Unexpected digitized Blumen contour geometry {ident}: {alpha}')
        geometry.append({'id':ident,'alpha':alpha,'component':comp,'contour':expected,'required':required,
                         'nominal_handoff_alpha':nominal})
    return v1,v3,old,blumen,geometry

def build_inputs(s4, out, include_optional):
    v1,v3,old,blumen,geometry=certified_inputs(s4)
    from_path=Path(__file__).resolve()
    require(from_path.is_file(),'V4 code not accessible')
    extras=[x for x in geometry if x['required'] or include_optional]
    require(len(extras)==(4 if include_optional else 3),'Unexpected contour coverage')
    return {
        'version':VERSION, 'stage3_manifest_sha256':v1.STAGE3_SHA,
        'mach':v1.MACH,'start_alpha':float(old[0]['alpha']),
        'start_cr':float(old[0]['cr']),'start_ci':float(old[0]['ci']),
        'start_source_sha256':FROZEN_INPUT_SHA['v1_data'],
        'start_source_index':0, 'number_old_points_recalculated':0,
        'blumen_anchor':blumen,'contours':geometry,'include_optional':bool(include_optional),
        'end_alpha':extras[-1]['alpha'],
        'frozen_sha256':FROZEN_INPUT_SHA,
        'v4_code_sha256':sha(from_path),
        'p3_source_sha256':v1.manifest(s4)['p3_source_sha256'],
        'production_config_sha256':v1.manifest(s4)['production_config_sha256'],
        'max_step':MAX_STEP,'min_step':MIN_STEP,'max_complex_step':MAX_COMPLEX_STEP,
        'max_spectral_residual':v1.MAX_RESIDUAL,
        'max_component_discretization_error':v1.MAX_COMPONENT_CONVERGENCE,
        'modal_matching_tolerance':v1.MODAL_MATCH_TOL,
        'modal_tail_tolerance':v1.MODAL_TAIL_TOL,
        'modal_core_L2_tolerance':v1.MODAL_CORE_L2_TOL,
        'modal_adjacent_core20_min':MODAL_OVERLAP_MIN,
        'reverse_quotient_tolerance':REVERSE_TOL,
        'contour_abs_tolerance':CONTOUR_TOL,
        'ref2000_used_for_seed':False, 'training_authorized':False,
        'experiment_dir':str(out),
    }

def verify(s4,out):
    require(out.is_dir(),'Run folder absent; execute --prepare')
    inputs=readj(out/'00_INPUTS.json')
    expected=build_inputs(s4,out,bool(inputs['include_optional']))
    require(inputs==expected,'SHA/input contract changed after prepare')
    return inputs, *certified_inputs(s4)[:3]

def modal_strict(v1,v3,config,modal,prod,point):
    import pandas as pd
    strict=[q for q in config['modal_settings'] if q['id']=='modal_strict']
    require(len(strict)==1,'Unique modal_strict setting not found')
    cfg=dict(prod);cfg.update(strict[0])
    arr,metrics=modal.reconstruct_mode(
      row=pd.Series({'alpha':float(point['alpha']),'cr':float(point['cr']),
                     'ci':float(point['ci']),'matching_y':1.0}),
      Mach=v1.MACH,config=cfg)
    y,p=v3.get_mode_arrays(arr)
    vals={k:float(metrics[k]) for k in
          ('gamma_mismatch_at_match','mu_left','mu_right','left_far_amplitude','right_far_amplitude')}
    require(all(math.isfinite(z) for z in vals.values()),'Nonfinite modal metric')
    require(vals['gamma_mismatch_at_match']<=v1.MODAL_MATCH_TOL,'Mode matching gate failed')
    require(min(vals['mu_left'],vals['mu_right'])>0,'Mode decaying rates gate failed')
    require(max(vals['left_far_amplitude'],vals['right_far_amplitude'])<=v1.MODAL_TAIL_TOL,
            'Mode far-field gate failed')
    return {'y':y,'p':p},vals

def modal_pair(v3,a,b):
    per={str(int(L)):v3.pair_metrics(a,b,L) for L in CORE_WINDOWS}
    ov=float(per['20']['direct']['overlap'])
    return {'per_core':per, 'core20_direct_overlap':ov,
            'needs_manual_review':ov<MODAL_OVERLAP_MIN}

def is_landmark(alpha,inputs):
    return any(abs(alpha-t['alpha'])<1e-11 for t in inputs['contours'] if t['required'] or inputs['include_optional'])

def select_alpha(a,step,inputs):
    end=inputs['end_alpha']
    cand=min(a+step,end)
    landmarks=sorted(t['alpha'] for t in inputs['contours'] if t['required'] or inputs['include_optional'])
    for x in landmarks:
        if a+1e-12<x<=cand+1e-12:
            return x
    return cand

def forward(s4,out):
    inputs,v1,v3,old=verify(s4,out)
    targetfile=out/'01_FORWARD.json'
    require(not targetfile.exists(),'Forward result exists; no overwriting')
    base,_,_,_=v1.sources(s4)
    helper,config,campaign,audit,modal,settings,prod=v1.load_science(base)
    start=old[0]
    state={'alpha':float(start['alpha']),'cr':float(start['cr']),'ci':float(start['ci']),
           'step':0.,'source':'EXACT_V1_POINT_0_NO_ROOT_SOLVE','spectral':start['spectral'],
           'modal':start['modal'],'mode_strict':None,'modal_pair_from_previous':None}
    states=[state];attempts=[];status='REACHED_END';step=MAX_STEP
    try: prev_mode,start_detail=modal_strict(v1,v3,config,modal,prod,state)
    except Exception as exc:
        status='START_MODAL_RECONSTRUCTION_FAILED';attempts.append({'alpha':state['alpha'],'error':repr(exc)})
    else:state['mode_strict']=start_detail
    while status=='REACHED_END' and states[-1]['alpha']<inputs['end_alpha']-1e-12:
        prev=states[-1];alpha=select_alpha(prev['alpha'],step,inputs)
        require(alpha>prev['alpha']+1e-14,'Non-increasing continuation alpha')
        predictor=root(prev)
        if len(states)>1:
            older=states[-2];da=prev['alpha']-older['alpha']
            require(da>1e-14,'Secant degeneracy')
            predictor+=(root(prev)-root(older))*(alpha-prev['alpha'])/da
        if predictor.imag<=0:predictor=complex(predictor.real,max(prev['ci'],1e-5))
        got,counts=v1.root_from(helper,campaign,settings,prod,alpha,predictor)
        reason=None;sp=None;md=None;strict_detail=None;pair=None;current_mode=None
        if got is None:reason='NO_ROOT'
        elif (abs(root(got)-root(prev))>MAX_COMPLEX_STEP or
              abs(root(got)-predictor)>MAX_COMPLEX_STEP):reason='SPECTRAL_BRANCH_JUMP'
        if reason is None:
            sp=v1.qualify(helper,campaign,settings,prod,alpha,got)
            if not sp['pass']:reason='SPECTRAL_DISCRETIZATION_FAILURE:'+str(sp['issues'])
        if reason is None:
            try:
                current_mode,strict_detail=modal_strict(v1,v3,config,modal,prod,
                                                         {'alpha':alpha,**got})
                pair=modal_pair(v3,prev_mode,current_mode)
                if pair['needs_manual_review']:
                    reason='MODAL_DISCONTINUITY_core20_lt_0p95'
            except Exception as exc:reason='MODAL_STRICT_FAILURE:'+repr(exc)
        if reason is None and is_landmark(alpha,inputs):
            md=v1.modal_check(config,modal,audit,prod,alpha,got)
            if not md['pass']:reason='FULL_MODAL_GATE_FAILURE:'+str(md['issues'])
        attempts.append({'alpha':float(alpha),'step':float(step),'reason':reason,'solves':counts})
        if reason:
            print('[HALVE]',f'alpha={alpha:.12f}',reason,'step',step,flush=True)
            step/=2
            if step<MIN_STEP:
                status='STOPPED_ON_UNRESOLVED_SPECTRAL_OR_MODAL_BRANCH_CHANGE'
            continue
        point={'alpha':float(alpha),'cr':got['cr'],'ci':got['ci'],
               'step':float(alpha-prev['alpha']), 'source':'P1P3_NUMERICAL_CONTINUATION',
               'spectral':sp,'modal':md,'mode_strict':strict_detail,
               'modal_pair_from_previous':pair}
        states.append(point);prev_mode=current_mode
        print('[FORWARD]',len(states)-1,f'alpha={alpha:.12f}',
              f'cr={got["cr"]:.12g}',f'ci={got["ci"]:.12g}',
              f'overlap20={pair["core20_direct_overlap"]:.8f}',flush=True)
        step=min(MAX_STEP,step*1.2)
        if len(states)>1500:
            status='TOO_MANY_STEPS';break
    result={'version':VERSION,'status':status,'n_new_points':len(states)-1,
            'n_historical_roots_recomputed':0, 'forward':states,'attempts':attempts,
            'historical_start_sha256':FROZEN_INPUT_SHA['v1_data'],
            'no_ref2000_solver_seeds':True,'training_authorized':False}
    write_new(targetfile,result)
    csvpath=out/'01_FORWARD.csv'
    with csvpath.open('x',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=['M','alpha','cr','ci','source'])
        writer.writeheader()
        for r in states:writer.writerow({'M':inputs['mach'],'alpha':repr(r['alpha']),
                                         'cr':repr(r['cr']),'ci':repr(r['ci']),'source':r['source']})
    print('[FORWARD RESULT]',status,'new',len(states)-1,'end',states[-1]['alpha'],flush=True)
    if status!='REACHED_END':sys.exit(2)

def reverse(s4,out):
    inputs,v1,v3,old=verify(s4,out)
    result_path=out/'02_REVERSE.json'
    require(not result_path.exists(),'Reverse result already exists')
    fw=readj(out/'01_FORWARD.json')
    require(fw['status']=='REACHED_END','Forward incomplete')
    forward=fw['forward'];require(len(forward)>1,'No new forward points')
    base,_,_,_=v1.sources(s4)
    helper,config,campaign,audit,modal,settings,prod=v1.load_science(base)
    grid=list(reversed(forward));p0=grid[0]
    modes=[];failures=[];status='FULL_REVERSE_SYMMETRY_CONSISTENT';prev_mode=None
    for j,target in enumerate(grid):
        if j==0:
            got={'cr':p0['cr'],'ci':p0['ci']};count={'n_trials':0,'n_accepted':0}
        else:
            prev=modes[-1];pred=root(prev)
            if len(modes)>1:
                prior=modes[-2]
                pred+=(root(prev)-root(prior))*(target['alpha']-prev['alpha'])/(prev['alpha']-prior['alpha'])
            if pred.imag<=0:pred=complex(pred.real,max(prev['ci'],1e-5))
            got,count=v1.root_from(helper,campaign,settings,prod,target['alpha'],pred)
        if got is None:
            status='REVERSE_NO_ROOT';failures.append({'index':j,'alpha':target['alpha'],'counts':count});break
        z=root(got);error=quotient(z,root(target))
        jump=quotient(z,root(modes[-1])) if modes else 0.
        if error>REVERSE_TOL or jump>MAX_COMPLEX_STEP:
            status='REVERSE_SPECTRAL_PATH_MISMATCH'
            failures.append({'index':j,'alpha':target['alpha'],'quotient_error':error,'jump':jump});break
        sp=v1.qualify(helper,campaign,settings,prod,target['alpha'],got)
        if not sp['pass']:
            status='REVERSE_SPECTRAL_GATE_FAILED'
            failures.append({'index':j,'alpha':target['alpha'],'issues':sp['issues']});break
        try:
            current,detail=modal_strict(v1,v3,config,modal,prod,{'alpha':target['alpha'],**got})
            pair=(modal_pair(v3,prev_mode,current) if prev_mode is not None else None)
            if pair and pair['needs_manual_review']:
                raise RuntimeError('Reverse modal overlap core20 below 0.95')
        except Exception as exc:
            status='REVERSE_MODAL_GATE_FAILED'
            failures.append({'index':j,'alpha':target['alpha'],'issue':repr(exc)});break
        md=None
        if is_landmark(target['alpha'],inputs):
            md=v1.modal_check(config,modal,audit,prod,target['alpha'],got)
            if not md['pass']:
                status='REVERSE_FULL_MODAL_GATE_FAILED'
                failures.append({'index':j,'alpha':target['alpha'],'issues':md['issues']});break
        orientation='same' if abs(z-root(target))<=abs(mirror(z)-root(target)) else 'mirror'
        modes.append({'alpha':float(target['alpha']),'cr':got['cr'],'ci':got['ci'],
                      'orientation':orientation,'symmetry_quotient_distance':error,
                      'literal_distance':abs(z-root(target)),'jump_quotient':jump,
                      'spectral':sp,'modal':md,'strict_mode':detail,'modal_pair_from_previous':pair})
        prev_mode=current
        print('[REVERSE]',j,f'alpha={target["alpha"]:.12f}',
              f'quotient={error:.4g}',orientation,flush=True)
    if len(modes)!=len(grid) and status=='FULL_REVERSE_SYMMETRY_CONSISTENT':
        status='INCOMPLETE_REVERSE'
    data={'version':VERSION,'status':status,'n_forward':len(forward),'n_reverse':len(modes),
          'max_quotient_distance':max((r['symmetry_quotient_distance'] for r in modes),default=None),
          'max_literal_distance':max((r['literal_distance'] for r in modes),default=None),
          'reverse':modes,'failures':failures,'training_authorized':False,
          'c_symmetry_comparison_only_not_global_branch_proof':True}
    write_new(result_path,data)
    print('[REVERSE RESULT]',status,len(modes),'/',len(grid),flush=True)
    if status!='FULL_REVERSE_SYMMETRY_CONSISTENT':sys.exit(2)

def audit(s4,out):
    inputs,v1,v3,old=verify(s4,out)
    target=out/'03_FINAL_AUDIT.json';require(not target.exists(),'Audit already exists')
    fp=out/'01_FORWARD.json';rp=out/'02_REVERSE.json'
    fw=readj(fp) if fp.exists() else None
    rv=readj(rp) if rp.exists() else None
    fpoints=fw['forward'] if fw else []
    comparisons=[]
    for t in inputs['contours']:
        active=t['required'] or inputs['include_optional']
        near=[p for p in fpoints if abs(p['alpha']-t['alpha'])<1e-10]
        if len(near)==1:
            p=near[0];observed=float(p[t['component']]);error=abs(observed-t['contour'])
            status='PASS' if error<CONTOUR_TOL else 'FAIL'
            comparisons.append({**t,'active':active,'observed':observed,
                                'absolute_error':error,'status':status,
                                'spectral_pass':p['spectral']['pass'],
                                'full_modal_pass':p['modal'] is not None and p['modal']['pass']})
        else:comparisons.append({**t,'active':active,'status':'MISSING_OR_AMBIGUOUS'})
    max_errors={}
    for x in comparisons:
        if x.get('absolute_error') is not None:max_errors[x['id']]=x['absolute_error']
    forward_ok=(fw is not None and fw['status']=='REACHED_END' and
                all(q['spectral']['pass'] for q in fpoints) and
                all(q.get('modal_pair_from_previous') is None or not q['modal_pair_from_previous']['needs_manual_review']
                    for q in fpoints))
    reverse_ok=(rv is not None and rv['status']=='FULL_REVERSE_SYMMETRY_CONSISTENT' and
                rv['n_reverse']==len(fpoints))
    benchmark_ok=all(x['status']=='PASS' and x.get('spectral_pass') and x.get('full_modal_pass')
                     for x in comparisons if x['active'])
    complete=bool(forward_ok and reverse_ok and benchmark_ok)
    result={'version':VERSION,'status':'V4_ALL_LOCAL_NUMERICAL_AND_CONTOUR_CHECKS_PASS' if complete
                                      else 'V4_INCOMPLETE_OR_PHYSICAL_MISMATCH',
            'forward_numeric_pass':bool(forward_ok),'reverse_numeric_pass':bool(reverse_ok),
            'blumen_contours_pass':bool(benchmark_ok),'comparisons':comparisons,
            'num_new_spectral_points':len(fpoints)-1 if fpoints else 0,
            'min_forward_direct_core20_overlap':min((q['modal_pair_from_previous']['core20_direct_overlap']
                for q in fpoints if q['modal_pair_from_previous'] is not None),default=None),
            'min_reverse_direct_core20_overlap':min((q['modal_pair_from_previous']['core20_direct_overlap']
                for q in (rv['reverse'] if rv else []) if q['modal_pair_from_previous'] is not None),default=None),
            'max_reverse_symmetry_quotient_distance':rv['max_quotient_distance'] if rv else None,
            'not_a_global_blumen_branch_certificate':True,
            'REF2000_unmodified':True,'training_authorized':False,
            'important':'Digitized contours are approximate physical consistency checks; numerically valid '
                        'roots outside evaluable contour data must not be automatically disqualified.'}
    write_new(target,result)
    print(json.dumps({k:result[k] for k in ('status','forward_numeric_pass','reverse_numeric_pass',
           'blumen_contours_pass','min_forward_direct_core20_overlap',
           'max_reverse_symmetry_quotient_distance')},indent=2))
    for c in comparisons:
        print('[CONTOUR]',c['id'],c['status'],'error',c.get('absolute_error'),'active',c['active'])
    if not complete:sys.exit(2)

def seal(s4,out):
    inputs,v1,v3,old=verify(s4,out)
    target=out/'04_SHA256_PROVENANCE.txt'
    files=list(filenames(s4).values())
    files.extend([Path(__file__).resolve(),Path(__file__).resolve().parent/'blumen_v4_contour_audit.py',out/'00_INPUTS.json'])
    for pattern in ('01_FORWARD.json','01_FORWARD.csv','02_REVERSE.json','03_FINAL_AUDIT.json','05_CONTOUR_AUDIT_INDEPENDENT.json'):
        f=out/pattern
        if f.is_file():files.append(f)
    bl=Path(inputs['blumen_anchor']['blumen_dir'])
    files.extend([bl/'ci_datasets.csv',bl/'cr_datasets.csv'])
    base,_,p3,prod=v1.sources(s4)
    files.extend([p3,prod])
    with target.open('x',encoding='utf-8') as f:
        for path in files:
            require(path.is_file(),'File to seal missing: '+str(path))
            f.write(f'{sha(path)}  {path}\n')
    print('[SEALED]',target,flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--s4',required=True,type=Path)
    ap.add_argument('--out',required=True,type=Path)
    ap.add_argument('--include-optional',action='store_true',help='Only with --prepare: extend also to ci=0.03')
    actions=ap.add_mutually_exclusive_group(required=True)
    for key in ('prepare','preflight','run-forward','run-reverse','audit','seal'):
        actions.add_argument('--'+key,action='store_true')
    args=ap.parse_args();s4=args.s4.resolve();out=args.out.resolve()
    require(out.parent==s4/'classical_A2_Blumen_extension_v4',
            'Run must be in separate child of Stage4/classical_A2_Blumen_extension_v4')
    if args.prepare:
        require(not out.exists(),'No overwriting existing experiment')
        inputs=build_inputs(s4,out,args.include_optional)
        out.mkdir(parents=True,exist_ok=False)
        write_new(out/'00_INPUTS.json',inputs)
        print('[PREPARED]',out,'end alpha=',inputs['end_alpha'])
        print('[EXACT V1 START]',inputs['start_alpha'],inputs['start_cr'],inputs['start_ci'])
    elif args.preflight:
        inputs,*_=verify(s4,out)
        print('[PREFLIGHT PASS] historical SHA, stage3 frozen, V1-V3, exact start, Blumen geometry')
        for t in inputs['contours']:
            print('[TARGET]',t['id'],'alpha=',t['alpha'],'value=',t['contour'])
    elif args.run_forward:forward(s4,out)
    elif args.run_reverse:reverse(s4,out)
    elif args.audit:audit(s4,out)
    elif args.seal:seal(s4,out)

if __name__=='__main__':
    main()

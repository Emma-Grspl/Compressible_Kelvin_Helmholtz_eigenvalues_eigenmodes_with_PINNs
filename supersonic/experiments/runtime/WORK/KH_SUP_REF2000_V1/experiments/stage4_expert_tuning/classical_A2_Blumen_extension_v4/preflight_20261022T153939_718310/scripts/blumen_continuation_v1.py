#!/usr/bin/env python3
"""S4-A2: Blumen-anchored continuation for M=1.1, from ci=0.10 isoline to alpha=0.09.

Branch TARGET is Blumen. Anchoring is determined exclusively from digitized Blumen contours.
REF2000 eigenvalue data is read only in --summarize, never as a solver seed.
All data and checkpoints upstream are read-only. No training labels are approved.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path

VERSION = 'KH_SUP_S4_A2_BLUMEN_CONTINUATION_V1'
STAGE3_SHA = '8c063b25f6f668b46dbffa0e93722e2f84c3f40d7dcf0e8ada6d978a2a8441e4'
MACH = 1.1
END_ALPHA = 0.09
MIN_STEP = 0.000078125
MAX_STEP = 0.0025
MAX_COMPLEX_STEP = 0.015
MAX_COMPONENT_CONVERGENCE = 1e-7
MAX_RESIDUAL = 1e-8
BLUMEN_CI_TOL = 0.01
MODAL_MATCH_TOL = 1e-6
MODAL_CORE_L2_TOL = 1e-3
MODAL_TAIL_TOL = 1e-5

def insist(ok, msg):
    if not ok: raise RuntimeError('[STOP] '+msg)

def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for c in iter(lambda:f.read(1<<20),b''):h.update(c)
    return h.hexdigest()

def readj(p):return json.loads(Path(p).read_text())

def writej(path,data):
    with Path(path).open('x',encoding='utf-8') as f:
        json.dump(data,f,indent=2,sort_keys=True,allow_nan=False,default=str)
        f.write('\n')

def xy_contours(path):
    # CSVs are paired X/Y columns, second row contains X,Y and is nonnumeric.
    import pandas as pd
    raw=pd.read_csv(path,dtype=str)
    contours={}
    for k in range(0,len(raw.columns)-1,2):
        name=str(raw.columns[k]).strip()
        x=pd.to_numeric(raw.iloc[:,k],errors='coerce').to_numpy(dtype=float)
        y=pd.to_numeric(raw.iloc[:,k+1],errors='coerce').to_numpy(dtype=float)
        pts=[(float(a),float(b)) for a,b in zip(x,y) if math.isfinite(a) and math.isfinite(b)]
        if pts:contours[name]=pts
    return contours

def crossings(pts,mach):
    vals=[]
    for (x0,y0),(x1,y1) in zip(pts,pts[1:]):
        if x0==x1:
            if abs(x0-mach)<1e-13: vals.extend([y0,y1])
        elif min(x0,x1)<=mach<=max(x0,x1):
            vals.append(y0+(mach-x0)/(x1-x0)*(y1-y0))
    return sorted(set(round(a,12) for a in vals))

def anchor(s4):
    blumen=s4.parent.parent/'These_PINN_KH_RT/KH_RT_Blumen/supersonic'
    # Project 'These_PINN_KH_RT' is a sibling of KH_SUP_REF2000_V1 under $WORK.
    if not blumen.is_dir():
        blumen=s4.parent.parent.parent/'These_PINN_KH_RT/KH_RT_Blumen/supersonic'
    insist(blumen.is_dir(),'Blumen source directory not found')
    ci=xy_contours(blumen/'ci_datasets.csv')
    cr=xy_contours(blumen/'cr_datasets.csv')
    for name in ('0.1','0.07'):
        insist(name in ci,'Missing Blumen ci isoline '+name)
    for name in ('0.10','0.15'):
        insist(name in cr,'Missing Blumen cr isoline '+name)
    ai=crossings(ci['0.1'],MACH)
    a10=crossings(cr['0.10'],MACH)
    a15=crossings(cr['0.15'],MACH)
    insist(len(ai)==len(a10)==len(a15)==1,'Blumen contour crossings ambiguous')
    a0,al,ah=ai[0],a10[0],a15[0]
    insist(END_ALPHA < al < a0 < ah,'Unexpected contour ordering at M=1.1')
    cr_guess=.10+.05*(a0-al)/(ah-al)
    insist(.1<cr_guess<.15 and .14<a0<.18,'Unexpected Blumen anchor geometry')
    return {'Mach':MACH,'alpha_start':a0,'alpha_end':END_ALPHA,
            'ci_Blumen':.1,'cr_interpolated_guess_NOT_Benchmark':cr_guess,
            'cr_contour_010_alpha':al,'cr_contour_015_alpha':ah,
            'ci_contour_010_alpha':a0,'blumen_ci_csv_sha256':digest(blumen/'ci_datasets.csv'),
            'blumen_cr_csv_sha256':digest(blumen/'cr_datasets.csv'),
            'blumen_dir':str(blumen)}

def sources(s4):
    root=s4.parent.parent
    frozen=root/'experiments/new_baseline_complete_frozen'
    base=root/'experiments/baseline'
    marker=readj(frozen/'FROZEN_OK.json')
    insist(marker.get('complete') is True and marker.get('manifest_sha256')==STAGE3_SHA,'Frozen Stage3 marker changed')
    insist(digest(frozen/'FILE_MANIFEST.json')==STAGE3_SHA,'Frozen Stage3 file manifest digest mismatch')
    p3=base/'campaign/p3_branch_modal_qual_v1/scripts/kh_sup_p3_branch_modal_qual_v1.py'
    prod=base/'campaign/p1_calibration_v1/code/configs/production/classical/dense_supersonic_campaign_config.json'
    insist(p3.is_file() and prod.is_file(),'Classical solver source missing')
    return base,frozen,p3,prod

def manifest(s4):
    b=anchor(s4);base,frozen,p3,prod=sources(s4)
    return {'version':VERSION,'blumen_anchor':b,
            'stage3_manifest_sha256':STAGE3_SHA,
            'p3_source_sha256':digest(p3),'production_config_sha256':digest(prod),
            'solver_Mach':MACH,'end_alpha':END_ALPHA,'max_alpha_step':MAX_STEP,
            'min_alpha_step':MIN_STEP,'max_complex_step':MAX_COMPLEX_STEP,
            'spectral_residual_gate':MAX_RESIDUAL,'component_convergence_gate':MAX_COMPONENT_CONVERGENCE,
            'blumen_ci_anchor_tol':BLUMEN_CI_TOL,
            'ref2000_values_used_for_solver_seed':False,'training_authorized':False,
            'branch_selection':'Blumen contour initial point + checked numerical continuation'}

def verify(args):
    s4=args.s4.resolve();out=args.out.resolve()
    insist(s4.name=='stage4_expert_tuning','Unexpected stage4 directory')
    insist(out.parent==s4,'Output must be a new direct child of stage4')
    insist(out.is_dir(),'Experiment not prepared')
    expected=manifest(s4)
    insist(readj(out/'00_INPUTS.json')==expected,'Inputs changed after preparation')
    return expected

def load_science(base):
    # Same P1/P3 numerical components used in original S4-A2 classical probes.
    modfile=base/'campaign/p3_branch_modal_qual_v1/scripts/kh_sup_p3_branch_modal_qual_v1.py'
    spec=importlib.util.spec_from_file_location('blumen_s4_p3',modfile)
    helper=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=helper
    spec.loader.exec_module(helper)
    p1=base/'campaign/p1_calibration_v1'
    v5=base/'campaign/p1_robust_reaudit_v5'
    config,campaign,audit,modal,settings=helper.load_science(p1,v5)
    prod=readj(p1/'code/configs/production/classical/dense_supersonic_campaign_config.json')
    return helper,config,campaign,audit,modal,settings,prod

def root_from(helper,campaign,settings,prod,alpha,predictor):
    try:
        got,trials=helper.solve_from(campaign,settings['box_L50'],prod,MACH,alpha,predictor)
    except Exception as ex:
        return None,{'n_trials':0,'n_accepted':0,'error':repr(ex)}
    if got is None:return None,{'n_trials':len(trials),'n_accepted':0}
    r={k:float(got[k]) for k in ('cr','ci','residual')}
    if not (math.isfinite(r['cr']) and math.isfinite(r['ci']) and r['ci']>0
            and math.isfinite(r['residual']) and r['residual']<=MAX_RESIDUAL):
        return None,{'n_trials':len(trials),'n_accepted':sum(bool(t.get('numeric_pass')) for t in trials)}
    return r,{'n_trials':len(trials),'n_accepted':sum(bool(t.get('numeric_pass')) for t in trials)}

def qualify(helper,campaign,settings,prod,alpha,root):
    z=complex(root['cr'],root['ci'])
    spectral={'box_L50':root};issues=[]
    for name in ('strict_L50_refined','box_L60'):
        try:
            got,_=helper.solve_from(campaign,settings[name],prod,MACH,alpha,z)
        except Exception as ex:
            spectral[name]=None;issues.append(name+':'+repr(ex));continue
        if got is None:
            spectral[name]=None;issues.append(name+':no_root');continue
        r={k:float(got[k]) for k in ('cr','ci','residual')}
        spectral[name]=r
        if (r['residual']>MAX_RESIDUAL or
            abs(r['cr']-z.real)>MAX_COMPONENT_CONVERGENCE or
            abs(r['ci']-z.imag)>MAX_COMPONENT_CONVERGENCE or
            not all(math.isfinite(v) for v in r.values())):
            issues.append(name+':spectral_nonconvergence')
    return {'pass':not issues,'issues':issues,'settings':spectral}

def modal_check(config,modal,audit,prod,alpha,root):
    import pandas as pd
    issues=[];stats={};arrays={}
    for md in config['modal_settings']:
        name=md['id']; settings=dict(prod);settings.update(md)
        try:
            arr,metrics=modal.reconstruct_mode(
                row=pd.Series({'alpha':alpha,'cr':root['cr'],'ci':root['ci'],'matching_y':1.0}),
                Mach=MACH,config=settings)
            arrays[name]=arr
            vals={key:float(metrics[key]) for key in
                  ('gamma_mismatch_at_match','mu_left','mu_right','left_far_amplitude','right_far_amplitude')}
            stats[name]=vals
            if (not all(math.isfinite(x) for x in vals.values()) or
                vals['gamma_mismatch_at_match']>MODAL_MATCH_TOL or
                min(vals['mu_left'],vals['mu_right'])<=0 or
                max(vals['left_far_amplitude'],vals['right_far_amplitude'])>MODAL_TAIL_TOL):
                issues.append(name+':modal_gate')
        except Exception as ex:
            issues.append(name+':'+repr(ex))
    if all(x in arrays for x in ('modal_strict','modal_nominal')):
        try:
            comp=audit.modal_errors(arrays,config)
            match=next(x for x in comp if x.get('modal_setting')=='modal_nominal')
            l2=float(match['p_rel_l2_core'])
            stats['nominal_vs_strict_core_l2']=l2
            if not math.isfinite(l2) or l2>MODAL_CORE_L2_TOL:
                issues.append('nominal_vs_strict_modal_l2')
        except Exception as ex:issues.append('modal_comparison:'+repr(ex))
    else:issues.append('missing_nominal_strict_modal')
    return {'pass':not issues,'issues':issues,'details':stats}

def initial_root(helper,campaign,settings,prod,a0,cr_guess):
    # Blumen c_i=0.10 is an exact contour level; c_r guess comes from
    # interpolation BETWEEN cr=0.10 and cr=0.15 iso-contours, not a benchmark label.
    seeds=[complex(cr_guess+dr,ci) for dr in (0,-.015,.015,-.03,.03)
                               for ci in (.1,.09,.11)]
    opts=[]
    for j,seed in enumerate(seeds):
        got,counts=root_from(helper,campaign,settings,prod,a0,seed)
        if got is None:continue
        z=complex(got['cr'],got['ci'])
        if abs(z.imag-.1)>BLUMEN_CI_TOL:continue
        if not (.08<=z.real<=.17):continue
        if not any(abs(z-complex(x['cr'],x['ci']))<1e-6 for x in opts):
            opts.append({**got,'seed_id':j})
    opts.sort(key=lambda r:(abs(r['ci']-.1),abs(r['cr']-cr_guess)))
    return opts

def is_modal_landmark(alpha,a0):
    landmarks=(a0,.14,.12,.105,.095,.09)
    return any(abs(alpha-a)<.0013 for a in landmarks)

def run(args):
    inp=verify(args)
    out=args.out.resolve();result_file=out/'01_CONTINUATION.json'
    insist(not result_file.exists(),'Result exists; no overwrite')
    b=inp['blumen_anchor'];a0=float(b['alpha_start'])
    helper,config,campaign,audit,modal,settings,prod=load_science(sources(args.s4.resolve())[0])
    options=initial_root(helper,campaign,settings,prod,a0,float(b['cr_interpolated_guess_NOT_Benchmark']))
    print('[BLUMEN INITIAL CANDIDATES]',len(options),flush=True)
    if not options:
        writej(result_file,{'version':VERSION,'status':'NO_BLUMEN_ANCHOR_ROOT',
              'initial_candidates':[],'forward':[],'reverse':[],'training_authorized':False})
        print('[STOP] Could not find root satisfying Blumen ci=0.10 at anchor',flush=True)
        return
    viable=[]
    for candidate in options:
        qual=qualify(helper,campaign,settings,prod,a0,candidate)
        mq=modal_check(config,modal,audit,prod,a0,candidate) if qual['pass'] else {'pass':False,'issues':['spectral_failed']}
        viable.append({'root':candidate,'spectral':qual,'modal':mq})
        print('[ANCHOR]',candidate,'S=',qual['pass'],'M=',mq['pass'],flush=True)
    usable=[item for item in viable if item['spectral']['pass'] and item['modal']['pass']]
    if not usable:
        writej(result_file,{'version':VERSION,'status':'BLUMEN_ANCHOR_NOT_QUALIFIED',
              'initial_candidates':viable,'forward':[],'reverse':[],'training_authorized':False})
        print('[STOP] No Blumen-matching root passed strict spectral+modal gates',flush=True)
        return
    if len(usable)>1:
        # No branch selection by arbitrary minimum residual or largest ci.
        writej(result_file,{'version':VERSION,'status':'AMBIGUOUS_BLUMEN_ANCHOR',
              'initial_candidates':viable,'forward':[],'reverse':[],'training_authorized':False})
        print('[STOP] Multiple distinct qualified roots match Blumen contour',flush=True)
        return
    init=usable[0];ref=init['root'];forward=[{'alpha':a0,'cr':ref['cr'],'ci':ref['ci'],
              'spectral':init['spectral'],'modal':init['modal'],'step':0}]
    status='REACHED_END'
    step=MAX_STEP
    attempts=[]
    while forward[-1]['alpha']>END_ALPHA+1e-12:
        prev=forward[-1];alpha=max(END_ALPHA,prev['alpha']-step)
        # Secant predictor based on previous two accepted roots.
        predictor=complex(prev['cr'],prev['ci'])
        if len(forward)>=2:
            earlier=forward[-2]
            dz=predictor-complex(earlier['cr'],earlier['ci'])
            da=prev['alpha']-earlier['alpha']
            predictor+=dz*(alpha-prev['alpha'])/da
            if predictor.imag<=0:predictor=complex(predictor.real,max(prev['ci'],1e-5))
        got,count=root_from(helper,campaign,settings,prod,alpha,predictor)
        reason=None
        if got is None:reason='no_root'
        elif abs(complex(got['cr'],got['ci'])-complex(prev['cr'],prev['ci']))>MAX_COMPLEX_STEP:
            reason='large_eigenvalue_step'
        spectral=None
        if reason is None:
            spectral=qualify(helper,campaign,settings,prod,alpha,got)
            if not spectral['pass']:reason='spectral_nonconvergence'
        modal_res=None
        if reason is None and (is_modal_landmark(alpha,a0) or alpha==END_ALPHA):
            modal_res=modal_check(config,modal,audit,prod,alpha,got)
            if not modal_res['pass']:reason='modal_nonconvergence'
        attempts.append({'alpha':alpha,'step':step,'reason':reason,'solves':count})
        if reason is not None:
            step/=2
            print('[HALVE]',f'alpha={alpha:.10g}',reason,f'newstep={step:.8g}',flush=True)
            if step<MIN_STEP:
                status='STOPPED_NEAR_BRANCH_AMBIGUITY'
                break
            continue
        forward.append({'alpha':alpha,'cr':got['cr'],'ci':got['ci'],
                        'spectral':spectral,'modal':modal_res,'step':step})
        print('[BRANCH]',f'alpha={alpha:.10g}',f'cr={got["cr"]:.10g}',
              f'ci={got["ci"]:.10g}',f'step={step:.8g}',flush=True)
        step=min(MAX_STEP,step*1.2)
        insist(len(forward)<1500,'Unexpectedly long continuation')
    # Reverse check on the *same accepted alpha grid*, initialized from the final point.
    reverse=[];reverse_max=None
    if status=='REACHED_END':
        reversed_grid=list(reversed(forward))
        reverse=[{'alpha':reversed_grid[0]['alpha'],'cr':reversed_grid[0]['cr'],
                  'ci':reversed_grid[0]['ci']}]
        for original in reversed_grid[1:]:
            alpha=original['alpha'];prev=reverse[-1]
            pred=complex(prev['cr'],prev['ci'])
            if len(reverse)>=2:
                old=reverse[-2]
                pred+=(pred-complex(old['cr'],old['ci']))*(alpha-prev['alpha'])/(prev['alpha']-old['alpha'])
            if pred.imag<=0:pred=complex(pred.real,max(prev['ci'],1e-5))
            got,_=root_from(helper,campaign,settings,prod,alpha,pred)
            if got is None:
                status='REVERSE_FAILED';break
            distance=abs(complex(got['cr'],got['ci'])-complex(original['cr'],original['ci']))
            reverse.append({'alpha':alpha,'cr':got['cr'],'ci':got['ci'],'distance_from_forward':distance})
            if distance>1e-5:
                status='REVERSE_BRANCH_MISMATCH'
                break
        if len(reverse)>1:
            reverse_max=max(q.get('distance_from_forward',0.) for q in reverse)
    writej(result_file,{'version':VERSION,'status':status,'blumen_anchor':b,
           'initial_candidates':viable,'forward':forward,'reverse':reverse,'attempts':attempts,
           'reverse_max_delta_complex':reverse_max,'n_accepted':len(forward),
           'training_authorized':False,'no_REF2000_eigenvalue_solver_seeds':True,
           'limitations':['Blumen contour error/digitization','Local root tracking, not proof of all modes',
                          'Modal quality is numerical, not global mode-identity certificate']})
    print('[RESULT]',status,'n_forward=',len(forward),'reverse=',len(reverse),flush=True)

def summarize(args):
    verify(args)
    out=args.out.resolve()
    r=readj(out/'01_CONTINUATION.json')
    summary=out/'02_BRANCH_COMPARISON.json'
    insist(not summary.exists(),'Summary already exists')
    frozen=sources(args.s4.resolve())[1]
    import csv
    with (frozen/'upstream_frozen_B/reference/01_ALL_2000_NUMERIC_CANDIDATES.csv').open(newline='') as f:
        ref=next(row for row in csv.DictReader(f) if int(row['target_id'])==195)
    refz=complex(float(ref['cr']),float(ref['ci']))
    probe=readj(args.s4.resolve()/'classical_A2_criticalC00_v1/03_REPORT.json')
    low=next(q for q in probe['points'] if q['anchor_id']=='REF2000_195_VALIDATION_ONLY')
    lowz=complex(float(low['cr']),float(low['ci']))
    pred=None;analysis='UNRESOLVED'
    if r.get('status')=='REACHED_END' and r.get('forward') and abs(r['forward'][-1]['alpha']-END_ALPHA)<1e-11:
        z=complex(r['forward'][-1]['cr'],r['forward'][-1]['ci'])
        pred={'cr':z.real,'ci':z.imag,'abs_error_REF2000_cr':abs(z.real-refz.real),
              'abs_error_REF2000_ci':abs(z.imag-refz.imag),
              'abs_error_lowroot_cr':abs(z.real-lowz.real),
              'abs_error_lowroot_ci':abs(z.imag-lowz.imag),
              'complex_distance_REF2000':abs(z-refz),'complex_distance_lowroot':abs(z-lowz)}
        if pred['abs_error_REF2000_cr']<.01 and pred['abs_error_REF2000_ci']<.01:
            analysis='BLUMEN_CONTINUATION_FAVORS_REF2000'
        elif pred['abs_error_lowroot_cr']<.01 and pred['abs_error_lowroot_ci']<.01:
            analysis='BLUMEN_CONTINUATION_FAVORS_LOWROOT'
        else:
            analysis='ENDPOINT_NEITHER_CANDIDATE_WITHIN_0p01'
    result={'version':VERSION,'status':r.get('status'),'branch_interpretation':analysis,
            'blumen_anchor':r.get('blumen_anchor'),
            'n_accepted':r.get('n_accepted',len(r.get('forward',[]))),
            'ref2000_195_validation_only':{'cr':refz.real,'ci':refz.imag},
            'other_P1P3_root_validation_only':{'cr':lowz.real,'ci':lowz.imag},
            'continued_endpoint':pred,'training_authorized':False,
            'note':'REF2000 compared after solver runs; no REF2000 eigenvalue used as a seed.'}
    writej(summary,result)
    print(json.dumps(result,indent=2,ensure_ascii=False))

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--s4',required=True,type=Path)
    ap.add_argument('--out',required=True,type=Path)
    actions=ap.add_mutually_exclusive_group(required=True)
    actions.add_argument('--prepare',action='store_true')
    actions.add_argument('--preflight',action='store_true')
    actions.add_argument('--run',action='store_true')
    actions.add_argument('--summarize',action='store_true')
    args=ap.parse_args()
    if args.prepare:
        insist(not args.out.exists(),'Output already exists')
        insist(args.out.resolve().parent==args.s4.resolve(),'Output must be a new direct child of stage4')
        info=manifest(args.s4.resolve())
        args.out.mkdir(parents=True,exist_ok=False)
        writej(args.out/'00_INPUTS.json',info)
        print('[PREPARED] Blumen-anchored single-branch continuation; ci=0.10, M=1.1',flush=True)
        print('[BLUMEN]',info['blumen_anchor'],flush=True)
    elif args.preflight:
        verify(args)
        print('[PREFLIGHT PASS] SHA source + Blumen anchor + frozen baseline',flush=True)
    elif args.run:
        run(args)
    else:summarize(args)

if __name__=='__main__':main()

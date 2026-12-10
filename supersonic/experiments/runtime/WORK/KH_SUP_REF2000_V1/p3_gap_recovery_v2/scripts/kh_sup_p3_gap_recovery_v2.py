#!/usr/bin/env python3
"""P3 V2: read-only modal reassessment and targeted adaptive alpha continuation.

Does NOT modify P1, V5, P2, P3, Blumen or classical solver sources.
Branch recovery is a local continuation diagnostic, NOT global eigenbranch proof.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import tempfile

sys.dont_write_bytecode = True
VERSION = 'KH_SUP_P3_GAP_RECOVERY_V2'
RES_MAX = 1e-8
BRANCH_ABS_MAX = 1e-6
BRANCH_REL_CI_MAX = .01
MODAL_MATCH_MAX = 1e-6
MODAL_REL_L2_MAX = 1e-3
MODAL_TAIL_MAX = 1e-5
STEP_ALPHA_MAX = .0125
STEP_ALPHA_MIN = .00010
STEP_COMPLEX_MAX = .025
STEP_BUDGET_PER_DIRECTION = 450


def dump(obj):
    return json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + '\n'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_once(path, obj):
    content = dump(obj)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_text(encoding='utf-8') != content:
            raise RuntimeError(f'REFUSE overwrite of existing nonidentical V2 file: {path}')
        return
    with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=path.parent, delete=False,
                                     prefix='.' + path.name + '.', suffix='.tmp') as f:
        f.write(content)
        tmp = Path(f.name)
    os.replace(tmp, path)


def require_paths(p1, v5, p2, p3, out):
    out = out.resolve()
    for src in (p1, v5, p2, p3):
        src = src.resolve()
        if src == out or src in out.parents or out in src.parents:
            raise RuntimeError('V2 output cannot overlap any input project directory: ' + str(src))
    if not (p1 / 'SOURCE_SHA256.json').is_file():
        raise RuntimeError('Missing frozen P1 manifest')


def load_p3_module(p3):
    path = p3 / 'scripts/kh_sup_p3_branch_modal_qual_v1.py'
    if not path.is_file():
        raise RuntimeError('P3 original source not found: ' + str(path))
    spec = importlib.util.spec_from_file_location('p3_original_immutable_reader_v2', path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def source_files(p1, v5, p2, p3):
    files = [p1/'SOURCE_SHA256.json',
             p1/'code/configs/production/classical/dense_supersonic_campaign_config.json',
             v5/'scripts/kh_sup_p1_robust_reaudit_v5.py',
             p2/'P2_SCOUT_TABLE.csv', p2/'P2_SCOUT_SUMMARY.json',
             p3/'P3_TASKS.json', p3/'P3_QUAL_SUMMARY.json',
             p3/'scripts/kh_sup_p3_branch_modal_qual_v1.py']
    files.extend(p3/f'results/task_{i:03d}/RESULT.json' for i in range(50))
    for p in files:
        if not p.is_file():
            raise RuntimeError('Missing V2 input: '+str(p))
    return files


def get_p3_data(p3):
    tasks=read(p3/'P3_TASKS.json')
    if len(tasks)!=50 or len([t for t in tasks if t['type']=='alpha_bidirectional'])!=10:
        raise RuntimeError('Unexpected P3 task manifest')
    branches = {}
    modes = []
    for t in tasks:
        idx=t['index']
        obj=read(p3/f'results/task_{idx:03d}/RESULT.json')['result']
        if t['type']=='alpha_bidirectional':
            if obj['type']!='alpha_bidirectional' or len(obj['comparisons'])!=4:
                raise RuntimeError(f'Invalid P3 branch task {idx}')
            branches[round(float(obj['Mach']),8)]={'task':t, 'result':obj}
        else:
            if obj['type']!='modal_and_spectral':
                raise RuntimeError(f'Invalid P3 modal task {idx}')
            modes.append({'task':t,'result':obj})
    if len(branches)!=10 or len(modes)!=40:
        raise RuntimeError('P3 must contain 10 branch and 40 modal tasks')
    return branches, modes


def review_modal(modes):
    records=[]
    for pack in modes:
        r=pack['result']
        metas=r.get('modal_metadata',{})
        reasons=[]
        for name in ('modal_nominal','modal_strict'):
            meta=metas.get(name)
            if not isinstance(meta,dict):
                reasons.append(name+': missing mode')
                continue
            for field in ('gamma_mismatch_at_match','mu_left','mu_right','left_far_amplitude','right_far_amplitude'):
                if field not in meta or not math.isfinite(float(meta[field])):
                    reasons.append(name+': invalid '+field)
            if reasons and any(x.startswith(name+':') for x in reasons):
                continue
            if float(meta['gamma_mismatch_at_match']) > MODAL_MATCH_MAX:
                reasons.append(name+': high mismatch')
            if min(float(meta['mu_left']),float(meta['mu_right']))<=0:
                reasons.append(name+': nondecaying asymptotics')
            if max(float(meta['left_far_amplitude']),float(meta['right_far_amplitude']))>MODAL_TAIL_MAX:
                reasons.append(name+': tail amplitude warning')
        nominal=next((v for v in r.get('modal_comparisons',[]) if v['modal_setting']=='modal_nominal'),None)
        if nominal is None or not math.isfinite(float(nominal['p_rel_l2_core'])) or float(nominal['p_rel_l2_core'])>MODAL_REL_L2_MAX:
            reasons.append('nominal/strict core L2 not acceptable')
        sgood=bool(r['spectral_screen']['screen_pass'])
        if not sgood:reasons.append('spectral P3 screen failure')
        older_reasons=r.get('modal_screen_reasons',[])
        status=('STRICT_NOMINAL_SCREEN_PASS' if not reasons else 'STRICT_NOMINAL_REVIEW')
        if not reasons and older_reasons:
            status='STRICT_NOMINAL_SCREEN_PASS_WITH_COARSE_WARNING'
        records.append({'task_index':pack['task']['index'],'Mach':r['Mach'],'alpha':r['alpha'],
              'status':status,'reasons':reasons,'P3_original_modal_pass':bool(r['modal_screen_pass']),
              'P3_original_modal_reasons':older_reasons,
              'coarse_gamma_mismatch':metas.get('modal_coarse',{}).get('gamma_mismatch_at_match'),
              'nominal_gamma_mismatch':metas.get('modal_nominal',{}).get('gamma_mismatch_at_match'),
              'strict_gamma_mismatch':metas.get('modal_strict',{}).get('gamma_mismatch_at_match'),
              'nominal_vs_strict_core_l2':nominal.get('p_rel_l2_core') if nominal else None})
    return records


def prepare(p1,v5,p2,p3,out):
    p3mod=load_p3_module(p3)
    branches,modes=get_p3_data(p3)
    _=p3mod.load_p2(p2)  # validates raw spectral solutions against P2 table
    groups=[]
    for m,pack in sorted(branches.items()):
        cmp=pack['result']['comparisons']
        missing=[float(x['alpha']) for x in cmp if not x['comparable']]
        if missing:
            groups.append({'index':len(groups),'Mach':m,'p3_branch_task':pack['task']['index'],
                           'points':pack['task']['points'],'missing_alphas':missing})
    if len(groups)!=5 or sum(len(x['missing_alphas']) for x in groups)!=15:
        raise RuntimeError('Expected exactly 5 affected Mach groups, 15 non-comparable P3 points; inspect P3 first')
    modreport=review_modal(modes)
    coarse=[x for x in modreport if not x['P3_original_modal_pass']]
    if len(coarse)!=3:
        raise RuntimeError('Expected exactly 3 original modal warnings; inspect P3 first')
    files=source_files(p1,v5,p2,p3)
    manifest={'version':VERSION,'source_sha256':{str(x):digest(x) for x in files},
              'affected_mach':[x['Mach'] for x in groups],
              'alpha_step_max':STEP_ALPHA_MAX,'alpha_step_min':STEP_ALPHA_MIN,
              'max_complex_step':STEP_COMPLEX_MAX,
              'branch_acceptance_abs_per_component':BRANCH_ABS_MAX,
              'branch_acceptance_relative_ci':BRANCH_REL_CI_MAX,
              'method_note':'P2 anchored endpoints; fine alpha-step forward/backward local continuation. No independent branch proof.'}
    write_once(out/'V2_TASKS.json',groups)
    write_once(out/'V2_INPUT_SHA256.json',manifest)
    write_once(out/'V2_MODAL_STRICT_NOMINAL_REVIEW.json',{
        'purpose':'New strict/nominal diagnostic interpretation, WITHOUT altering P3 original FAIL screens',
        'status':'PROVISIONAL_MODAL_REVIEW_NOT_REF2000_CERTIFICATION',
        'caveats':['Coarse mismatches remain present in original P3 data',
                   'Analytic far-field amplitudes were constructed, not independently verified',
                   'Spectral branch identity not globally certified'],
        'points':modreport})
    print('[PREPARED] 5 targeted branch tasks at Mach:',[x['Mach'] for x in groups])
    print('[PREPARED] 15 non-comparable P3 branch points to investigate')
    print('[MODAL] strict+nominal preliminary:',sum(not r['reasons'] for r in modreport),'/40')
    print('[MODAL] original P3 coarse-only warnings:',[(x['Mach'],x['alpha']) for x in coarse])


def verify(p1,v5,p2,p3,out,science=False):
    require_paths(p1,v5,p2,p3,out)
    manifest=read(out/'V2_INPUT_SHA256.json')
    for name,hash0 in manifest['source_sha256'].items():
        path=Path(name)
        if not path.is_file() or digest(path)!=hash0:
            raise RuntimeError('Input changed since prepare: '+name)
    groups=read(out/'V2_TASKS.json')
    if len(groups)!=5 or sum(len(x['missing_alphas']) for x in groups)!=15:
        raise RuntimeError('Malformed frozen V2 task manifest')
    modreview=read(out/'V2_MODAL_STRICT_NOMINAL_REVIEW.json')
    assert len(modreview['points'])==40
    if science:
        p3mod=load_p3_module(p3)
        cfg,campaign,audit,modal,settings=p3mod.load_science(p1,v5)
        assert 'box_L50' in settings and len(cfg['modal_settings'])==3
        print('[OK] P1 source hashes and P3 frozen solver imports validated')
        return groups,p3mod,campaign,settings
    return groups


def is_accepted(result):
    try:
        return (bool(result['accepted']) and bool(result['optimizer_success']) and
                math.isfinite(float(result['residual_norm'])) and
                float(result['residual_norm'])<=RES_MAX and
                math.isfinite(float(result['cr'])) and
                math.isfinite(float(result['ci'])) and float(result['ci'])>0)
    except (KeyError,TypeError,ValueError):
        return False


def solve_local(campaign,setting,config,m,a,pred):
    """Try root at one point using strictly previous accepted continuation c as predictor.

    No P2 target root seeds are permitted after the initial endpoint.
    """
    d=config.copy()
    d.update(linear_ci_diff_step=.02,log_ci_diff_step=.02,max_nfev=max(160,int(config.get('max_nfev',100))))
    seeds=[('previous',pred.real,pred.imag),
           ('cr_plus',pred.real+.002,pred.imag),
           ('cr_minus',pred.real-.002,pred.imag),
           ('ci_plus',pred.real,pred.imag*1.005),
           ('ci_minus',pred.real,pred.imag*.995)]
    trials=[]
    for name,cr0,ci0 in seeds:
        if ci0<=0 or cr0<=-.2 or cr0>=1.2:
            trials.append({'seed':name,'accepted':False,'error':'seed outside bounds'})
            continue
        try:
            r=campaign.solve_once(Mach=m,alpha=a,seed_cr=cr0,seed_ci=ci0,
                   settings=setting,config=d,
                   parameterization=campaign.solver_parameterization(ci0,d))
            z=complex(r['cr'],r['ci'])
            success=is_accepted(r)
            trial={'seed':name,'accepted':success,'cr':z.real,'ci':z.imag,
                   'residual':float(r['residual_norm']), 'optimizer_nfev':r['optimizer_nfev'],
                   'optimizer_message':r['optimizer_message'],'distance_to_predictor':abs(z-pred)}
            trials.append(trial)
            # Immediate robust local continuation: one acceptable small step is enough.
            if success and abs(z-pred)<=STEP_COMPLEX_MAX:
                return trial,trials
        except Exception as e:
            trials.append({'seed':name,'accepted':False,'error':f'{type(e).__name__}: {e}'})
    accepted=[t for t in trials if t['accepted'] and t.get('distance_to_predictor',float('inf'))<=STEP_COMPLEX_MAX]
    if accepted:
        return min(accepted,key=lambda t:(t['distance_to_predictor'],t['residual'])),trials
    return None,trials


def one_direction(m,points,campaign,setting,config,reverse=False):
    seq=list(reversed(points)) if reverse else list(points)
    direction='backward' if reverse else 'forward'
    start=seq[0]
    # Initial P2 root has passed the independent three-setting P3 spectral screen.
    current=complex(float(start['cr']),float(start['ci']))
    a_current=float(start['alpha'])
    solved={round(a_current,10):{'cr':current.real,'ci':current.imag,'alpha':a_current,
              'delta_cr_P2':0.,'delta_ci_P2':0.,'status':'P2_INITIAL_ENDPOINT'}}
    segments=[]
    failed=False
    sign=1 if not reverse else -1
    for p in seq[1:]:
        target=float(p['alpha'])
        segment={'alpha_start':a_current,'alpha_target':target,'intermediate_steps':[],
                 'status':'UNFINISHED'}
        step=min(STEP_ALPHA_MAX,abs(target-a_current))
        attempts_used=0
        while sign*(target-a_current)>1e-10:
            if attempts_used>=STEP_BUDGET_PER_DIRECTION:
                segment.update(status='BUDGET_EXCEEDED',current_alpha=a_current)
                failed=True;break
            remaining=abs(target-a_current)
            h=min(step,remaining)
            trial_alpha=target if remaining-h<1e-10 else a_current+sign*h
            found,trials=solve_local(campaign,setting,config,m,trial_alpha,current)
            attempts_used+=1
            if found is None:
                segment['intermediate_steps'].append({'alpha':trial_alpha,'h':h,'status':'FAILED_RETRY_HALF_STEP',
                                                       'attempts':trials})
                if h<=STEP_ALPHA_MIN + 1e-12:
                    segment.update(status='MIN_ALPHA_STEP_FAILURE',current_alpha=a_current)
                    failed=True;break
                step=h/2
                continue
            z=complex(found['cr'],found['ci'])
            segment['intermediate_steps'].append({'alpha':trial_alpha,'h':h,'status':'SOLVED',
                              'cr':z.real,'ci':z.imag,'delta_c_from_prev':abs(z-current),
                              'selected_seed':found['seed'],'residual':found['residual'],
                              'attempts':trials})
            a_current=trial_alpha
            current=z
            step=min(STEP_ALPHA_MAX,h*1.5)
        if failed:
            segments.append(segment)
            break
        ref=complex(float(p['cr']),float(p['ci']))
        delta_cr=abs(current.real-ref.real);delta_ci=abs(current.imag-ref.imag)
        relative_ci=delta_ci/max(abs(current.imag),abs(ref.imag),1e-12)
        matched=(delta_cr<=BRANCH_ABS_MAX and delta_ci<=BRANCH_ABS_MAX
                 and relative_ci<=BRANCH_REL_CI_MAX)
        status='REACHED_MATCH_P2' if matched else 'REACHED_OTHER_CANDIDATE'
        solved[round(target,10)]={'alpha':target,'cr':current.real,'ci':current.imag,
                                   'delta_cr_P2':delta_cr,'delta_ci_P2':delta_ci,
                                   'relative_ci_P2':relative_ci,'status':status}
        segment.update(status=status,delta_cr_P2=delta_cr,delta_ci_P2=delta_ci,
                       relative_ci_P2=relative_ci,accepted_steps=attempts_used)
        segments.append(segment)
        if not matched:  # No hidden re-anchoring from P2 at a disputed endpoint.
            failed=True
            break
    print(f'[BRANCH V2] M={m:.3f} {direction} endpoints={len(solved)}/4 '
          f'status={segments[-1]["status"] if segments else "ONLY_SEED"}',flush=True)
    return {'direction':direction,'Mach':m,'endpoints':list(solved.values()),'segments':segments,
            'complete':not failed and len(solved)==4}


def compare_directions(points,forward,backward):
    fmap={round(p['alpha'],10):p for p in forward['endpoints']}
    bmap={round(p['alpha'],10):p for p in backward['endpoints']}
    out=[]
    for p in points:
        alpha=round(float(p['alpha']),10)
        f=fmap.get(alpha);b=bmap.get(alpha)
        base={'Mach':p['Mach'],'alpha':p['alpha']}
        if f is None or b is None:
            out.append(dict(base,comparable=False,screen_pass=False,reason='one_direction_not_reached'))
            continue
        cr=abs(float(f['cr'])-float(b['cr']));ci=abs(float(f['ci'])-float(b['ci']))
        rel=ci/max(abs(float(f['ci'])),abs(float(b['ci'])),1e-12)
        p2cr=max(f['delta_cr_P2'],b['delta_cr_P2']);p2ci=max(f['delta_ci_P2'],b['delta_ci_P2'])
        good=(cr<=BRANCH_ABS_MAX and ci<=BRANCH_ABS_MAX and rel<=BRANCH_REL_CI_MAX
              and p2cr<=BRANCH_ABS_MAX and p2ci<=BRANCH_ABS_MAX)
        out.append(dict(base,comparable=True,screen_pass=good,
                        delta_cr=cr,delta_ci=ci,relative_ci=rel,
                        max_delta_cr_P2=p2cr,max_delta_ci_P2=p2ci))
    return out


def run_task(i,p1,v5,p2,p3,out):
    groups,p3mod,campaign,settings=verify(p1,v5,p2,p3,out,science=True)
    if i<0 or i>=len(groups):raise RuntimeError('Invalid task index')
    group=groups[i]
    dest=out/'results'/f'task_{i:03d}'
    if dest.exists():raise RuntimeError('V2 output task already exists, refusing overwrite: '+str(dest))
    config=read(p1/'code/configs/production/classical/dense_supersonic_campaign_config.json')
    points=group['points'];m=float(group['Mach'])
    forward=one_direction(m,points,campaign,settings['box_L50'],config,False)
    backward=one_direction(m,points,campaign,settings['box_L50'],config,True)
    comparisons=compare_directions(points,forward,backward)
    dest.mkdir(parents=True,exist_ok=False)
    write_once(dest/'BRIDGE_RESULT.json',{'version':VERSION,'task':i,'Mach':m,
         'P3_original_task':group['p3_branch_task'],
         'forward':forward,'backward':backward,'comparisons':comparisons,
         'status':'DIAGNOSTIC_ONLY_NOT_INDEPENDENT_BRANCH_CERTIFICATION'})
    write_once(dest/'DONE.json',{'version':VERSION,'task':i,'execution_complete':True,
                                'scientific_success_count':sum(x['screen_pass'] for x in comparisons),
                                'science_failures_not_hidden':True})
    print(f'[V2 DONE] M={m:.3f} comparable={sum(x["comparable"] for x in comparisons)}/4 '
          f'pass={sum(x["screen_pass"] for x in comparisons)}/4',flush=True)


def summarize(p1,v5,p2,p3,out):
    groups=verify(p1,v5,p2,p3,out)
    branches,modes=get_p3_data(p3)
    baseline={}
    for m,pack in branches.items():
        for r in pack['result']['comparisons']:
            baseline[(m,round(float(r['alpha']),10))]=bool(r['screen_pass'])
    final=dict(baseline)
    tasks=[];missing=[]
    for group in groups:
        i=group['index'];p=out/'results'/f'task_{i:03d}/BRIDGE_RESULT.json'
        if not p.is_file():missing.append(i);continue
        data=read(p)
        for item in data['comparisons']:
            key=(round(float(item['Mach']),8),round(float(item['alpha']),10))
            final[key]=final[key] or bool(item['screen_pass'])
        tasks.append({'Mach':data['Mach'],'task':i,
              'comparable':sum(x['comparable'] for x in data['comparisons']),
              'pass':sum(x['screen_pass'] for x in data['comparisons']),
              'still_missing':[x['alpha'] for x in data['comparisons'] if not x['screen_pass']]})
    review=read(out/'V2_MODAL_STRICT_NOMINAL_REVIEW.json')['points']
    report={'version':VERSION,'expected_tasks':len(groups),'finished_tasks':len(tasks),
            'missing_tasks':missing,'P3_original_branch_pass':sum(baseline.values()),
            'P3_V2_combined_branch_pass':sum(final.values()),
            'P3_original_modal_all_three_levels_pass':sum(x['P3_original_modal_pass'] for x in review),
            'P3_V2_nominal_strict_modal_screen_pass':sum(not x['reasons'] for x in review),
            'modal_coarse_warnings_retained':[(x['Mach'],x['alpha']) for x in review if x['P3_original_modal_reasons']],
            'tasks':tasks,'status':'DIAGNOSTIC_ONLY_NOT_REF2000_CERTIFICATE',
            'caveats':['V2 retains all original P3 coarse failures, does not retroactively rewrite historical screen',
                       'Modal phase-aligned self-consistency does not establish independent eigenspace identity',
                       'Branch continuation starts from P2 endpoint seeds and does not enumerate global roots',
                       'Blumen agreement if evaluable at componentwise absolute 1e-2; no comparison is not a failure',
                       'No 2000 eigenpair bank is certified']}
    if missing:
        print('[V2 PENDING] Missing task indices:',missing)
        print('[V2 PROVISIONAL SUMMARY]',dump(report))
        return 2
    write_once(out/'V2_SUMMARY.json',report)
    print('[V2 SUMMARY]',dump(report))
    return 0


def main():
    pa=argparse.ArgumentParser(description=__doc__)
    for a in ('p1','v5','p2','p3','out'):
        pa.add_argument('--'+a,required=True,type=Path)
    act=pa.add_mutually_exclusive_group(required=True)
    act.add_argument('--prepare',action='store_true')
    act.add_argument('--preflight',action='store_true')
    act.add_argument('--task-index',type=int)
    act.add_argument('--summarize',action='store_true')
    args=pa.parse_args()
    p1,v5,p2,p3,out=(getattr(args,k).resolve() for k in ('p1','v5','p2','p3','out'))
    require_paths(p1,v5,p2,p3,out)
    if args.prepare:return prepare(p1,v5,p2,p3,out)
    if args.preflight:
        verify(p1,v5,p2,p3,out,science=True)
        print('[OK] V2 PREFLIGHT PASSED: frozen P1 + P2 + P3 hashes, imports, 5 tasks')
        return 0
    if args.summarize:return summarize(p1,v5,p2,p3,out)
    return run_task(args.task_index,p1,v5,p2,p3,out)

if __name__=='__main__':
    try:sys.exit(main() or 0)
    except Exception as e:
        print('[ERROR]',type(e).__name__,str(e),file=sys.stderr)
        sys.exit(1)

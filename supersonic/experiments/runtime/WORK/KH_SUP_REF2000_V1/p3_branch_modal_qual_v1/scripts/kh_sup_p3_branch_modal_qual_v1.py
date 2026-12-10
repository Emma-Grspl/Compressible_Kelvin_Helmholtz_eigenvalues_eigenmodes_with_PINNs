#!/usr/bin/env python3
"""KH supersonic REF2000 P3: screen 40 P2 spectral candidates, modes and alpha branches.

40 spectral audits in read-only P2 SCOUT.json; 40 independent modal computations
and 10 bidirectional alpha continuation tests (50 Slurm tasks). Diagnostics only.
All previous P1/P2 and frozen classical sources remain unchanged.
"""
from __future__ import annotations
import argparse, csv, hashlib, importlib.util, io, json, math, os, sys, tempfile
from pathlib import Path

sys.dont_write_bytecode = True
VERSION = 'KH_SUP_P3_BRANCH_MODAL_QUAL_V1'
SPECTRAL_RESIDUAL_MAX = 1.e-8
SPECTRAL_COMPONENT_DELTA_MAX = 1.e-7  # provisional SCREEN ONLY
SPECTRAL_REL_CI_MAX = .005           # provisional SCREEN ONLY (0.5%)
MODE_MATCH_MAX = 1.e-6              # provisional SCREEN ONLY
MODE_NOMINAL_CORE_L2_MAX = 1.e-3    # provisional SCREEN ONLY
MODE_FAR_AMP_MAX = 1.e-5            # checks constructed analytic tails, not independent physics
BRANCH_COMPONENT_DELTA_MAX = 1.e-6  # provisional SCREEN ONLY
BRANCH_REL_CI_MAX = .01             # provisional SCREEN ONLY


def dump(x):
    return json.dumps(x, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False, default=str) + '\n'


def write_atomic(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=path.parent,
                                     prefix='.'+path.name+'.', suffix='.tmp', delete=False) as f:
        f.write(content); tmp = Path(f.name)
    os.replace(tmp, path)


def write_once(path, content):
    if path.exists():
        if path.read_text(encoding='utf-8') != content:
            raise RuntimeError('Existing P3 file differs; refusing overwrite: '+str(path))
    else:
        write_atomic(path, content)


def read_csv(path):
    with path.open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def csv_text(rows):
    if not rows: return ''
    columns = list(dict.fromkeys(k for row in rows for k in row))
    f = io.StringIO(); writer = csv.DictWriter(f, fieldnames=columns, lineterminator='\n')
    writer.writeheader(); writer.writerows(rows)
    return f.getvalue()


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_p2(p2):
    report = json.loads((p2/'P2_SCOUT_SUMMARY.json').read_text())
    if (report.get('expected_targets') != 40 or report.get('finished_tasks') != 36 or
            report.get('status_counts',{}).get('SCOUT_CANDIDATE') != 40):
        raise RuntimeError('P2 must have 40 SCOUT_CANDIDATE points and 36 finished tasks')
    rows = read_csv(p2/'P2_SCOUT_TABLE.csv')
    if len(rows) != 40: raise RuntimeError('Expected 40 rows in P2 table')
    by_task = {}
    out = []
    for row in rows:
        m = float(row['Mach']); a = float(row['alpha'])
        cr = float(row['cr']); ci = float(row['ci']); task = int(row['task'])
        if not all(math.isfinite(v) for v in (m,a,cr,ci)) or ci<=0: raise RuntimeError('Nonfinite or stable P2 candidate')
        if task not in by_task:
            raw = p2/f'results/task_{task:03d}/SCOUT.json'
            if not raw.is_file(): raise RuntimeError('P2 missing raw task SCOUT.json: '+str(raw))
            by_task[task] = json.loads(raw.read_text())
        matches = [r for r in by_task[task]['records']
                   if abs(float(r['Mach'])-m)<1.e-9 and abs(float(r['alpha'])-a)<1.e-9]
        if len(matches)!=1: raise RuntimeError(f'Cannot uniquely locate raw P2 point M={m} a={a}')
        record = matches[0]
        if record['status'] != 'SCOUT_CANDIDATE':raise RuntimeError('Unexpected raw P2 status')
        if not math.isclose(record['solutions']['box_L50']['cr'],cr,abs_tol=1e-13) or not math.isclose(record['solutions']['box_L50']['ci'],ci,abs_tol=1e-13):
            raise RuntimeError('P2 table and raw spectral solutions disagree')
        out.append({'Mach':m,'alpha':a,'cr':cr,'ci':ci,'task':task,
                    'target_id':int(row['target_id']), 'raw':record})
    out.sort(key=lambda r:(r['Mach'],r['alpha']))
    if len(set((r['Mach'],r['alpha']) for r in out))!=40:raise RuntimeError('Duplicate P2 point')
    return out


def check_spectral(p):
    raw=p['raw']; solutions=raw['solutions']; details=[]; reasons=[]
    c0=complex(p['cr'],p['ci'])
    for label in ('box_L50','strict_L50_refined','box_L60'):
        r=solutions.get(label)
        if not isinstance(r,dict):
            reasons.append(label+': missing solution');continue
        cr=float(r['cr']);ci=float(r['ci']);res=float(r['residual_norm'])
        accepted=bool(r.get('accepted')) and bool(r.get('optimizer_success')) and bool(r.get('numeric_pass',True))
        delta_cr=abs(cr-c0.real);delta_ci=abs(ci-c0.imag)
        rel_ci=delta_ci/max(abs(c0.imag),1.e-12)
        details.append({'setting':label,'cr':cr,'ci':ci,'residual':res,'accepted':accepted,
                        'delta_cr_L50':delta_cr,'delta_ci_L50':delta_ci,'relative_ci_L50':rel_ci})
        if not math.isfinite(res) or res>SPECTRAL_RESIDUAL_MAX or not accepted:reasons.append(label+': residual or optimizer acceptance')
        if label!='box_L50' and (delta_cr>SPECTRAL_COMPONENT_DELTA_MAX or
                delta_ci>SPECTRAL_COMPONENT_DELTA_MAX or rel_ci>SPECTRAL_REL_CI_MAX):
            reasons.append(label+': 2-component strict refinement screen')
    return {'screen_pass':not reasons,'reasons':reasons,'settings':details,
            'classification':'PROVISIONAL_NUMERIC_SCREEN_NOT_CERTIFICATE'}


def prepare(p2,out):
    points=load_p2(p2)
    groups={}
    for point in points:groups.setdefault(point['Mach'],[]).append(point)
    if len(groups)!=10 or any(len(z)!=4 for z in groups.values()):
        raise RuntimeError('Expected 10 Mach groups with exactly 4 alpha values')
    tasks=[]
    for m,items in sorted(groups.items()):
        tasks.append({'index':len(tasks),'type':'alpha_bidirectional','Mach':m,
                      'points':[{k:p[k] for k in ('Mach','alpha','cr','ci','task','target_id')} for p in items]})
    for p in points:
        tasks.append({'index':len(tasks),'type':'modal_and_spectral',
                      'point':{k:p[k] for k in ('Mach','alpha','cr','ci','task','target_id')}})
    assert len(tasks)==50
    input_paths=[p2/'P2_SCOUT_SUMMARY.json',p2/'P2_SCOUT_TABLE.csv',p2/'P2_TARGETS_40.json']
    input_paths += [p2/f'results/task_{i:03d}/SCOUT.json' for i in range(36)]
    manifest={'version':VERSION,'files':{str(path.relative_to(p2)):checksum(path) for path in input_paths},
              'task_count':50,'alpha_bidirectional_tasks':10,'modal_and_spectral_tasks':40,
              'limitations':'Provisional qualification diagnostics; not REF2000 certificates'}
    out.mkdir(parents=True,exist_ok=True)
    write_once(out/'P3_TASKS.json',dump(tasks))
    write_once(out/'P3_INPUT_SHA256.json',dump(manifest))
    print('[PREPARED] 10 branch tasks + 40 modal/spectral tasks = 50 CPU array jobs')
    print('[SMOKE] Suggested task IDs: 4 (M=1.4 branch) and 26 (M=1.4 alpha=0.05 modal)')


def validate_p2_hashes(p2,out):
    manifest=json.loads((out/'P3_INPUT_SHA256.json').read_text())
    if manifest['task_count']!=50:raise RuntimeError('Unexpected P3 manifest task count')
    for relative,digest in manifest['files'].items():
        f=p2/relative
        if not f.is_file() or checksum(f)!=digest:raise RuntimeError('Frozen P2 input mismatch: '+str(f))
    tasks=json.loads((out/'P3_TASKS.json').read_text())
    if len(tasks)!=50 or any(i!=t['index'] for i,t in enumerate(tasks)):
        raise RuntimeError('P3 manifest task index mismatch')
    return tasks


def load_science(p1,v5):
    helper=v5/'scripts/kh_sup_p1_robust_reaudit_v5.py'
    spec=importlib.util.spec_from_file_location('p3_private_v5_helper',helper)
    if spec is None or spec.loader is None:raise RuntimeError('Missing V5 helper')
    mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod
    spec.loader.exec_module(mod)
    cfg,points,campaign,audit,modal=mod.validate_and_load(p1,import_science=True)
    settings_map={}
    for item in cfg['spectral_settings']+mod.extra_settings():
        settings_map[item['id']]=campaign.SolverSettings(item['id'],float(item['extent']),float(item['matching_y']),
                        float(item['max_step']),float(item['rtol']),float(item['atol']))
    return cfg,campaign,audit,modal,settings_map


def solve_from(campaign,s,production,m,a,predictor):
    params=dict(production,linear_ci_diff_step=.02,log_ci_diff_step=.02,
                max_nfev=max(200,int(production.get('max_nfev',100))))
    seeds=[('pred',predictor.real,predictor.imag),
           ('cr_plus',predictor.real+.002,predictor.imag),
           ('cr_minus',predictor.real-.002,predictor.imag),
           ('ci_plus',predictor.real,predictor.imag*1.005),
           ('ci_minus',predictor.real,predictor.imag*.995)]
    trials=[];accepted=[]
    for name,x,y in seeds:
        rec={'seed':name,'initial_cr':x,'initial_ci':y}
        if y<=0:rec.update(numeric_pass=False,error='nonpositive seed');trials.append(rec);continue
        try:
            r=campaign.solve_once(Mach=m,alpha=a,seed_cr=x,seed_ci=y,settings=s,
                        config=params,parameterization=campaign.solver_parameterization(y,production))
            cr=float(r['cr']);ci=float(r['ci']);res=float(r['residual_norm'])
            good=bool(r['accepted'] and r['optimizer_success']) and math.isfinite(res) and res<=SPECTRAL_RESIDUAL_MAX and ci>0
            rec.update(cr=cr,ci=ci,residual=res,accepted=bool(r['accepted']),
                       optimizer_success=bool(r['optimizer_success']),numeric_pass=good)
            if good:accepted.append(rec)
        except Exception as e:rec.update(numeric_pass=False,error=f'{type(e).__name__}: {e}')
        trials.append(rec)
    chosen=min(accepted,key=lambda x:(abs(complex(x['cr'],x['ci'])-predictor),x['residual'])) if accepted else None
    return chosen,trials


def branch_task(task,campaign,settings,prod):
    m=task['Mach'];points=task['points'];traces={}
    for direction,seq in [('forward',points),('backward',list(reversed(points)))]:
        history=[];records=[]
        for p in seq:
            a=float(p['alpha'])
            if not history:pred=complex(p['cr'],p['ci'])
            elif len(history)==1:pred=history[-1][1]
            else:
                ap,cp=history[-2];bp,cb=history[-1]
                pred=cb+(a-bp)/(bp-ap)*(cb-cp)
            clipped=pred.imag<=0
            if clipped:pred=complex(pred.real,1.e-8)
            best,trials=solve_from(campaign,settings['box_L50'],prod,m,a,pred)
            rec={'Mach':m,'alpha':a,'direction':direction,'predictor_cr':pred.real,
                 'predictor_ci':pred.imag,'growth_clipped':clipped,'P2_cr':p['cr'],'P2_ci':p['ci'],
                 'attempts':trials,'selected':best}
            if best is not None:
                z=complex(best['cr'],best['ci']);ref=complex(p['cr'],p['ci'])
                rec.update(delta_cr_P2=abs(z.real-ref.real),delta_ci_P2=abs(z.imag-ref.imag),
                           delta_c_P2=abs(z-ref))
                history.append((a,z))
            records.append(rec)
            print(f'[BRANCH] M={m:.3f} alpha={a:.4f} {direction} converged={best is not None} '
                  f'deltaP2={rec.get("delta_c_P2")}',flush=True)
            if best is None:break
        traces[direction]=records
    fs={round(r['alpha'],10):r for r in traces['forward'] if r['selected']}
    bs={round(r['alpha'],10):r for r in traces['backward'] if r['selected']}
    comparisons=[]
    for p in points:
        a=round(float(p['alpha']),10);f=fs.get(a);b=bs.get(a)
        if f is None or b is None:
            comparisons.append({'Mach':m,'alpha':a,'comparable':False,'screen_pass':False});continue
        zf=complex(f['selected']['cr'],f['selected']['ci'])
        zb=complex(b['selected']['cr'],b['selected']['ci'])
        dr=abs(zf.real-zb.real);di=abs(zf.imag-zb.imag)
        relci=di/max(abs(zf.imag),abs(zb.imag),1.e-12)
        # Both tracks must also agree with the original P2 candidate.
        p2dr=max(f['delta_cr_P2'],b['delta_cr_P2']);p2di=max(f['delta_ci_P2'],b['delta_ci_P2'])
        good=(dr<=BRANCH_COMPONENT_DELTA_MAX and di<=BRANCH_COMPONENT_DELTA_MAX
              and p2dr<=BRANCH_COMPONENT_DELTA_MAX and p2di<=BRANCH_COMPONENT_DELTA_MAX
              and relci<=BRANCH_REL_CI_MAX)
        comparisons.append({'Mach':m,'alpha':a,'comparable':True,'delta_cr_forward_backward':dr,
                 'delta_ci_forward_backward':di,'delta_c_forward_backward':abs(zf-zb),
                 'relative_ci_forward_backward':relci,'max_delta_cr_P2':p2dr,'max_delta_ci_P2':p2di,
                 'screen_pass':good})
    return {'type':'alpha_bidirectional','Mach':m,'tracks':traces,'comparisons':comparisons,
            'limitation':'Two continuations seeded by P2 at their endpoints; no independent global branch enumeration'}


def modal_task(task,p2,p1,cfg,modal,audit):
    import pandas as pd
    pinfo=task['point'];m=float(pinfo['Mach']);a=float(pinfo['alpha'])
    # Re-read immutable raw P2 data instead of trusting only the task manifest.
    ps=[p for p in load_p2(p2) if p['Mach']==m and p['alpha']==a]
    if len(ps)!=1:raise RuntimeError('Cannot uniquely locate P2 raw spectral candidate')
    p=ps[0];spectral=check_spectral(p)
    prod=json.loads((p1/'code/configs/production/classical/dense_supersonic_campaign_config.json').read_text())
    arrays={};metas={};errors=[]
    for mode_cfg in cfg['modal_settings']:
        label=mode_cfg['id'];config=dict(prod);config.update(mode_cfg)
        try:
            vals,meta=modal.reconstruct_mode(row=pd.Series({'alpha':a,'cr':p['cr'],'ci':p['ci'],'matching_y':1.0}),
                                              Mach=m,config=config)
            arrays[label]=vals;metas[label]=meta
            print(f'[MODE] M={m:.3f} alpha={a:.4f} {label} '
                  f'matching={meta["gamma_mismatch_at_match"]:.3e} muL={meta["mu_left"]:.3e} '
                  f'muR={meta["mu_right"]:.3e}',flush=True)
        except Exception as e:
            errors.append({'setting':label,'error':f'{type(e).__name__}: {e}'})
            print(f'[MODE FAILED] M={m:.3f} alpha={a:.4f} {label}: {e}',flush=True)
    comparisons=audit.modal_errors(arrays,cfg) if 'modal_strict' in arrays else []
    nominal=next((r for r in comparisons if r.get('modal_setting')=='modal_nominal'),None)
    required=('modal_coarse','modal_nominal','modal_strict')
    modal_reasons=[]
    for name in required:
        meta=metas.get(name)
        if meta is None:modal_reasons.append(name+': missing reconstruction');continue
        mismatch=float(meta['gamma_mismatch_at_match'])
        if not math.isfinite(mismatch) or mismatch>MODE_MATCH_MAX:modal_reasons.append(name+': matching')
        if float(meta['mu_left'])<=0 or float(meta['mu_right'])<=0:modal_reasons.append(name+': nondecaying far field')
        if (float(meta['left_far_amplitude'])>MODE_FAR_AMP_MAX or
            float(meta['right_far_amplitude'])>MODE_FAR_AMP_MAX):modal_reasons.append(name+': analytic tail target')
    if nominal is None:modal_reasons.append('missing nominal/strict comparison')
    elif float(nominal['p_rel_l2_core'])>MODE_NOMINAL_CORE_L2_MAX:
        modal_reasons.append('nominal/strict phase-aligned modal p_rel_l2_core')
    result={'type':'modal_and_spectral','Mach':m,'alpha':a,'cr':p['cr'],'ci':p['ci'],
            'spectral_screen':spectral,'modal_metadata':metas,'modal_errors':errors,
            'modal_comparisons':comparisons,'modal_screen_pass':not modal_reasons,
            'modal_screen_reasons':modal_reasons,
            'combined_provisional_screen_pass':spectral['screen_pass'] and not modal_reasons,
            'note':'Constructed analytic tails are not an independent far-field solution; no global branch proof'}
    return result,arrays


def run_task(i,p1,v5,p2,out):
    tasks=validate_p2_hashes(p2,out)
    if i<0 or i>=len(tasks):raise RuntimeError('Invalid task index')
    dest=out/'results'/f'task_{i:03d}'
    if dest.exists():raise RuntimeError('P3 task output already exists; refusing overwrite: '+str(dest))
    cfg,campaign,audit,modal,settings=load_science(p1,v5)
    task=tasks[i];arrays=None
    if task['type']=='alpha_bidirectional':
        prod=json.loads((p1/'code/configs/production/classical/dense_supersonic_campaign_config.json').read_text())
        result=branch_task(task,campaign,settings,prod)
    else:
        result,arrays=modal_task(task,p2,p1,cfg,modal,audit)
    dest.mkdir(parents=True,exist_ok=False)
    write_once(dest/'RESULT.json',dump({'version':VERSION,'task_index':i,'result':result,
                             'status':'DIAGNOSTIC_ONLY_NOT_REF2000_CERTIFICATE'}))
    if arrays:
        import numpy as np
        payload={f'{label}__{key}':value for label,vs in arrays.items() for key,value in vs.items()}
        with (dest/'modal_arrays.npz').open('xb') as f:np.savez_compressed(f,**payload)
    write_once(dest/'DONE.json',dump({'version':VERSION,'task_index':i,'task_type':task['type'],
                   'execution_complete':True,'scientific_failures_recorded_separately':True}))
    print('[DONE]',dest,flush=True)


def summarize(p2,out):
    tasks=validate_p2_hashes(p2,out)
    branch=[];modal=[];missing=[];spectral_settings=[]
    for task in tasks:
        i=task['index'];src=out/'results'/f'task_{i:03d}/RESULT.json'
        if not src.is_file():missing.append(i);continue
        obj=json.loads(src.read_text())['result']
        if task['type']=='alpha_bidirectional':branch.extend(obj['comparisons'])
        else:
            spectral=obj['spectral_screen']
            spectral_settings.extend([{'Mach':obj['Mach'],'alpha':obj['alpha'],**s} for s in spectral['settings']])
            strict=obj['modal_metadata'].get('modal_strict',{})
            nominal=next((x for x in obj['modal_comparisons'] if x['modal_setting']=='modal_nominal'),{})
            modal.append({'Mach':obj['Mach'],'alpha':obj['alpha'],'cr':obj['cr'],'ci':obj['ci'],
                'spectral_screen_pass':spectral['screen_pass'],'spectral_reasons':' | '.join(spectral['reasons']),
                'modal_screen_pass':obj['modal_screen_pass'],'modal_reasons':' | '.join(obj['modal_screen_reasons']),
                'combined_provisional_screen_pass':obj['combined_provisional_screen_pass'],
                'modal_success_count':len(obj['modal_metadata']),
                'strict_match':strict.get('gamma_mismatch_at_match'),
                'mu_left':strict.get('mu_left'),'mu_right':strict.get('mu_right'),
                'left_far_amplitude':strict.get('left_far_amplitude'),
                'right_far_amplitude':strict.get('right_far_amplitude'),
                'nominal_strict_p_rel_l2_core':nominal.get('p_rel_l2_core')})
    compare=[r for r in branch if r['comparable']]
    n_pass=sum(1 for r in modal if r['combined_provisional_screen_pass'])
    report={'version':VERSION,'status':'QUALIFICATION_SCREEN_ONLY_NOT_REF2000_CERTIFICATE',
        'expected_tasks':50,'finished_tasks':50-len(missing),'missing_tasks':missing,
        'expected_spectral_points':40,'spectral_points_checked':len(modal),
        'spectral_screen_pass':sum(1 for r in modal if r['spectral_screen_pass']),
        'expected_modal_points':40,'modal_points_checked':len(modal),
        'modal_screen_pass':sum(1 for r in modal if r['modal_screen_pass']),
        'combined_modal_spectral_screen_pass':n_pass,
        'branch_points_expected':40,'branch_points_reported':len(branch),
        'branch_points_bidirectionally_comparable':len(compare),
        'branch_screen_pass':sum(1 for r in branch if r['screen_pass']),
        'max_bidirectional_delta_cr':max((r['delta_cr_forward_backward'] for r in compare),default=None),
        'max_bidirectional_delta_ci':max((r['delta_ci_forward_backward'] for r in compare),default=None),
        'max_nominal_strict_modal_l2_core':max((r['nominal_strict_p_rel_l2_core'] for r in modal if r['nominal_strict_p_rel_l2_core'] is not None),default=None),
        'screen_thresholds_provisional':{
            'spectral_residual_max':SPECTRAL_RESIDUAL_MAX,
            'strict_delta_cr_max':SPECTRAL_COMPONENT_DELTA_MAX,
            'strict_delta_ci_max':SPECTRAL_COMPONENT_DELTA_MAX,
            'strict_relative_ci_max':SPECTRAL_REL_CI_MAX,
            'modal_match_max':MODE_MATCH_MAX,'nominal_strict_core_p_l2_max':MODE_NOMINAL_CORE_L2_MAX,
            'mode_analytic_tail_amplitude_max':MODE_FAR_AMP_MAX,
            'branch_delta_cr_max':BRANCH_COMPONENT_DELTA_MAX,
            'branch_delta_ci_max':BRANCH_COMPONENT_DELTA_MAX,
            'branch_relative_ci_max':BRANCH_REL_CI_MAX},
        'limitations':['P2 candidates start from historical/continuation predictors, not globally independent branch discovery',
            'No full neutral curve mapping or special analytical treatment at M=1',
            'P2 strict spectral checks use same underlying shooting formulation, not independent solver',
            'Modal errors measure three-resolution self-consistency, not independent eigenfunction correctness',
            'Analytic far-field tails are constructed at prescribed amplitude, not independent residual tests',
            'No globally frozen tolerances or 2000-point certified dataset',
            'Blumen digitized contours: physical agreement within absolute 1e-2 where evaluable; missing coverage not rejection']}
    write_atomic(out/'P3_QUAL_SUMMARY.json',dump(report))
    if branch:write_atomic(out/'P3_ALPHA_DIRECTION.csv',csv_text(branch))
    if modal:write_atomic(out/'P3_MODAL_SPECTRAL_POINTS.csv',csv_text(modal))
    if spectral_settings:write_atomic(out/'P3_SPECTRAL_SETTINGS.csv',csv_text(spectral_settings))
    print('[SUMMARY]',dump(report))
    print('[ATTENTION] Scientific FAIL screens are recorded; Slurm COMPLETED does not imply physical certification')
    return 0 if not missing else 2


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for opt in ('p1','v5','p2','out'):
        parser.add_argument('--'+opt,required=True,type=Path)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--prepare',action='store_true')
    group.add_argument('--preflight',action='store_true')
    group.add_argument('--task-index',type=int)
    group.add_argument('--summarize',action='store_true')
    a=parser.parse_args()
    p1,v5,p2,out=[getattr(a,k).resolve() for k in ('p1','v5','p2','out')]
    if any(r==out or r in out.parents for r in (p1,v5,p2)):
        raise RuntimeError('Output P3 is not allowed inside frozen P1/V5/P2')
    if a.prepare:prepare(p2,out);return 0
    if a.summarize:return summarize(p2,out)
    tasks=validate_p2_hashes(p2,out)
    if a.preflight:
        cfg,campaign,audit,modal,settings=load_science(p1,v5)
        assert len(tasks)==50 and len(cfg['modal_settings'])==3
        assert all(k in settings for k in ('box_L50','strict_L50_refined','box_L60'))
        points=load_p2(p2)
        screens=[check_spectral(p) for p in points]
        print('[OK] P2 raw points and 39 pinned source file hashes valid')
        print('[OK] Frozen P1 source hashes and imports from P1/code verified')
        print('[OK] 40 spectral 2-component checks prepared: provisional PASS=',sum(z['screen_pass'] for z in screens),'/40')
        print('[OK] 10 branch + 40 modal tasks; modal reconstruction available')
        print('[OK] P3 PREFLIGHT PASSED; NO SCIENTIFIC SOLVES')
        return 0
    return run_task(a.task_index,p1,v5,p2,out) or 0

if __name__=='__main__':
    try:sys.exit(main())
    except Exception as err:
        print('[ERROR]',type(err).__name__,str(err),file=sys.stderr)
        sys.exit(1)

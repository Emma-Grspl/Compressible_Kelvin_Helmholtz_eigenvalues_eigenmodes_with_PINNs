#!/usr/bin/env python3
"""S4_AB only: inventory 56 fixed-normalization failures and qualify only unresolved sources.

Scientific caveat: spectral/modal pass does NOT certify Blumen branch membership.
Read-only for all historical baselines. Outputs only under explicitly fresh run folder.
"""
from __future__ import annotations
import argparse, collections, hashlib, importlib.util, json, math, os, sys, traceback
from pathlib import Path
import numpy as np
import pandas as pd

S4_REL='KH_SUP_REF2000_V1/experiments/stage4_expert_tuning'
CURRENT='blumen_ref2000_196_198_S4AB_v1_3fxI3pAI'
SOURCE2000='ref2000_nonanchor_test2000_v1_kZ1Q8Mim'
UNCERTAIN_IDS={67,68,69,70,66,150,151,152,157,158,159}
CORRECTED_IDS={196,197,198}

def check(ok,msg):
    if not ok:raise RuntimeError('STOP: '+msg)

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def readj(p):
    p=Path(p);check(p.is_file(),'missing '+str(p));return json.loads(p.read_text())

def writej(p,data):
    p=Path(p)
    with p.open('x',encoding='utf-8') as f:
        json.dump(data,f,indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False,default=str)
        f.write('\n')

def csvx(p,frame):
    p=Path(p);check(not p.exists(),'output already exists '+str(p));frame.to_csv(p,index=False)

def source_path(raw,root):
    if not raw:return None
    p=Path(str(raw));old=root/'ref2000_production_v2'
    if p.is_relative_to(old):
        p=root/'experiments/baseline/campaign/ref2000_production_v2'/p.relative_to(old)
    if not p.is_relative_to(root):return None
    return p if p.is_file() else None

def get_inputs(work):
    root=work/'KH_SUP_REF2000_V1';s4=work/S4_REL
    base=s4/CURRENT;original=s4/SOURCE2000
    files={
        'fixed':base/'10_FAILURES_GT5_FIXED_NORMALIZATION.csv',
        'fixed_metrics':base/'09_METRICS_FIXED_NORMALIZATION.json',
        'corrected':base/'03_REF2000_CORRECTED_ID196_198.csv',
        'predictions':base/'04_S4AB_ALL_CHART_PREDICTIONS_CORRECTED.csv',
        'source_metrics':original/'03_FINAL_METRICS.json',
    }
    for p in files.values():check(p.is_file(),'missing '+str(p))
    return root,s4,base,files

def classify(row):
    status=str(row.get('v2_original_status','')).upper().strip()
    src=str(row.get('source','')).upper().strip()
    if 'UNRESOLVED' in status or 'UNCONFIRMED' in src:return 'UNCONFIRMED'
    if status=='SCREEN_PASS':
        if int(row['target_id']) in CORRECTED_IDS:return 'SCREEN_PASS_HISTORICAL_ALREADY_CORRECTED'
        return 'SCREEN_PASS_UNCORRECTED'
    return 'OTHER_STATUS'

def get_counts(work):
    root,s4,base,files=get_inputs(work)
    metrics=readj(files['fixed_metrics']);frozen=readj(files['source_metrics'])
    d=pd.read_csv(files['fixed'],keep_default_na=False)
    reference=pd.read_csv(files['corrected'],keep_default_na=False)
    pred=pd.read_csv(files['predictions'],keep_default_na=False)
    check(len(d)==56 and d.target_id.is_unique,'not exactly 56 unique failed coords')
    check(len(reference)==2000 and reference.target_id.is_unique,'not 2000 reference test coords')
    check(len(pred)==3387 and pred.target_id.nunique()==2000,'not 3387 S4_AB chart predictions on 2000 coords')
    check(metrics['after_fixed_scale']['hard_no_chart_passes']==56,'fixed audit failures != 56')
    check(metrics['n_train_anchors_in_test']==0,'training anchor overlap')
    check(metrics['normalization_ranges']==frozen['normalization_ranges'],'normalization ranges not frozen')
    for col in ('cr_pct','ci_pct','max_pct'):
        check(col in d.columns,'missing '+col)
        check(np.isfinite(d[col].to_numpy(float)).all(),'non-finite '+col)
    for col in ('source','v2_original_status','source_result','source_result_sha256'):
        check(col in d.columns,'missing '+col)
    check((d.max_pct>=5-1e-8).all(),'a point marked failure has max_pct <5')
    d['audit_group']=d.apply(classify,axis=1)
    flags=d[d.audit_group=='UNCONFIRMED'].copy()
    check(set(map(int,flags.target_id))==UNCERTAIN_IDS,'unconfirmed IDs changed: '+str(sorted(map(int,flags.target_id))))
    check(d[~d.target_id.isin(flags.target_id)].audit_group.isin([
        'SCREEN_PASS_UNCORRECTED','SCREEN_PASS_HISTORICAL_ALREADY_CORRECTED','OTHER_STATUS']).all(),'unexpected statuses')
    allscreen=d[d.v2_original_status.astype(str).str.upper()=='SCREEN_PASS'].copy()
    screen_uncorrected=d[d.audit_group=='SCREEN_PASS_UNCORRECTED'].copy()
    return root,s4,d,flags,allscreen,screen_uncorrected,metrics,files

def stats(frame):
    v=frame.max_pct.to_numpy(float)
    if len(v)==0:return {'count':0}
    return {'count':len(v),'min_max_component_error_pct':float(np.min(v)),
            'mean_max_component_error_pct':float(np.mean(v)),
            'median_max_component_error_pct':float(np.median(v)),
            'max_max_component_error_pct':float(np.max(v)),
            'mean_cr_pct':float(np.mean(frame.cr_pct)),
            'mean_ci_pct':float(np.mean(frame.ci_pct)),
            'max_cr_pct':float(np.max(frame.cr_pct)),
            'max_ci_pct':float(np.max(frame.ci_pct))}

def inspect_source(row,root):
    source=source_path(row.get('source_result',''),root)
    expected=str(row.get('source_result_sha256','')).strip()
    rec={'target_id':int(row['target_id']),'source_path':str(source) if source else '',
         'source_sha':'SOURCE_MISSING' if source is None else 'UNVERIFIED',
         'original_source_status':'','original_source_keys':''}
    if source is not None:
        rec['source_sha']='SHA_OK' if len(expected)==64 and sha(source)==expected else 'SHA_MISMATCH_OR_ABSENT'
        try:
            record=readj(source)
            if isinstance(record,dict):
                rec['original_source_status']=str(record.get('status',record.get('verdict','')))
                rec['original_source_keys']=';'.join(sorted(map(str,record.keys())))
            else:rec['original_source_status']='NOT_DICT'
        except Exception as exc:
            rec['original_source_status']='INVALID_JSON: '+str(exc)
    return rec

def summary(work,out):
    root,s4,d,flags,allscreen,uncorrected,metrics,files=get_counts(work)
    check(out.parent.resolve()==s4.resolve() and out.is_dir(),'output directory must be a fresh Stage4 child')
    check(not (out/'00_SUMMARY.json').exists(),'summary already prepared, use its files')
    source_rows=[inspect_source(r,root) for r in flags.to_dict('records')]
    source_frame=pd.DataFrame(source_rows)
    check(not any(x=='SHA_MISMATCH_OR_ABSENT' for x in source_frame.source_sha),'unconfirmed source SHA mismatch; do not submit solve')
    d=d.sort_values(['max_pct','target_id'],ascending=[False,True]).reset_index(drop=True)
    flags=flags.sort_values(['max_pct','target_id'],ascending=[False,True])
    allscreen=allscreen.sort_values('max_pct',ascending=False)
    uncorrected=uncorrected.sort_values('max_pct',ascending=False)
    groups={str(k):stats(v) for k,v in d.groupby('audit_group')}
    report={'model':'S4_AB_combined/new_baseline_complete ONLY','n_test':2000,
            'n_training_anchors':0,'n_fail':len(d),'normalization_ranges':metrics['normalization_ranges'],
            'total_screen_pass_original_status':stats(allscreen),
            'screen_pass_not_already_corrected':stats(uncorrected),
            'unconfirmed':stats(flags),
            'counts_by_audit_group':groups,
            'unconfirmed_ids':sorted(map(int,flags.target_id)),
            'screen_pass_ids':sorted(map(int,allscreen.target_id)),
            'input_fixed_failure_sha256':sha(files['fixed']),
            'input_corrected_reference_sha256':sha(files['corrected']),
            'caution':'SCREEN_PASS is original numerical screening; it does not certify Blumen branch or modal consistency.'}
    csvx(out/'01_ALL_FAILURES_WITH_STATUS.csv',d)
    csvx(out/'02_SCREEN_PASS_ALL_HISTORICAL.csv',allscreen)
    csvx(out/'03_SCREEN_PASS_NOT_CORRECTED.csv',uncorrected)
    csvx(out/'04_UNCONFIRMED_11.csv',flags)
    csvx(out/'05_UNCONFIRMED_PROVENANCE.csv',source_frame)
    writej(out/'00_SUMMARY.json',report)
    print('===== S4_AB, ECHECS, NORMALISATION FIGEE =====',flush=True)
    print(f'2 000 points; 0 ancres; {len(d)} points en echec >=5%; aucune nouvelle inference',flush=True)
    for key,fr in [('SCREEN_PASS historique',allscreen),('SCREEN_PASS non corriges',uncorrected),('BRANCHE NON CONFIRMEE',flags)]:
        v=stats(fr)
        print(f'{key}: N={v["count"]}  erreur max(composantes) min={v["min_max_component_error_pct"]:.3f}% '
              f'moy={v["mean_max_component_error_pct"]:.3f}% med={v["median_max_component_error_pct"]:.3f}% '
              f'max={v["max_max_component_error_pct"]:.3f}%',flush=True)
    print('========== SCREEN_PASS / ERRORS (normalized fixed) ==========',flush=True)
    print(allscreen[['target_id','Mach','alpha','chart','cr_pct','ci_pct','max_pct','audit_group']].to_string(index=False,
        formatters={col:lambda x:f'{x:.4f}' for col in ('cr_pct','ci_pct','max_pct')}),flush=True)
    print('========== UNCONFIRMED ONLY ==========',flush=True)
    print(flags[['target_id','Mach','alpha','chart','cr_pct','ci_pct','max_pct','source','v2_original_status']].to_string(index=False),flush=True)
    print('OUTPUT=',out,flush=True)
    print('AUDIT_STATUS_READY=YES',flush=True)

def get_classical(work):
    root,s4,base,files=get_inputs(work)
    # Reuse the exact P3 classical-interface code that succeeded for 11 test-point references.
    pipeline=s4/SOURCE2000/'code/ref2000_nonanchor_pipeline_v1.py'
    check(pipeline.is_file(),'prior validated solver interface missing: '+str(pipeline))
    spec=importlib.util.spec_from_file_location('s4ab_ref_source_interface',pipeline)
    mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod)
    science=mod.load_classical({'root':root})
    return science,mod,sha(pipeline)

def numeric_root(helper,campaign,setting,prod,M,a,seed):
    got,trials=helper.solve_from(campaign,setting,prod,M,a,complex(seed))
    if got is None:return None
    try:r={k:float(got[k]) for k in ('cr','ci','residual')}
    except (TypeError,KeyError,ValueError):return None
    if not all(math.isfinite(x) for x in r.values()) or r['ci']<=0 or r['residual']>1e-8:return None
    return r

def modal_check(M,a,z,science):
    helper,config,campaign,audit,modal,settings,prod,_=science
    import pandas as pd
    checks={};arrs={};issues=[]
    for setting in config['modal_settings']:
        name=setting['id'];md=dict(prod);md.update(setting)
        arr,metrics=modal.reconstruct_mode(
            row=pd.Series({'alpha':a,'cr':z.real,'ci':z.imag,'matching_y':1.0}),
            Mach=M,config=md)
        vals={k:float(metrics[k]) for k in ('gamma_mismatch_at_match','mu_left','mu_right','left_far_amplitude','right_far_amplitude')}
        checks[name]=vals;arrs[name]=arr
        if not all(math.isfinite(x) for x in vals.values()):issues.append(name+' nonfinite')
        if vals['gamma_mismatch_at_match']>1e-6:issues.append(name+' gamma')
        if min(vals['mu_left'],vals['mu_right'])<=0:issues.append(name+' decay')
        if max(vals['left_far_amplitude'],vals['right_far_amplitude'])>1e-5:issues.append(name+' far-field')
    if 'modal_nominal' in arrs and 'modal_strict' in arrs:
        comparison=audit.modal_errors(arrs,config)
        record=next((x for x in comparison if x.get('modal_setting')=='modal_nominal'),None)
        if record is None:issues.append('nominal vs strict unavailable')
        else:
            ll=float(record['p_rel_l2_core'])
            checks['nominal_vs_strict_core_rel_l2']=ll
            if not math.isfinite(ll) or ll>1e-3:issues.append('modal core L2')
    else:issues.append('nominal/strict mode absent')
    return {'pass':not issues,'checks':checks,'issues':issues}

def inspect_one(row,science):
    helper,config,campaign,audit,modal,settings,prod,source=science
    M=float(row.Mach);a=float(row.alpha)
    ref=complex(float(row.cr),float(row.ci));pred=complex(float(row.cr_pred),float(row.ci_pred))
    result={'target_id':int(row.target_id),'Mach':M,'alpha':a,
            'source_v2_original_status':str(row.v2_original_status),
            'original_reference':{'cr':ref.real,'ci':ref.imag},
            'pin_pred_for_initialization_only':{'cr':pred.real,'ci':pred.imag},
            'numerical_seed_trials':[],
            'decision':'NO_REFERENCE_CHANGE',
            'branch_Blumen_certified':False,
            'note':'Spectral/modal convergence at a fixed point alone cannot certify which Blumen branch is correct.'}
    for label,zinit in [('reference',ref),('PINN_SEED_DIAGNOSTIC',pred)]:
        trial={'seed':label,'input_seed_cr':zinit.real,'input_seed_ci':zinit.imag,'passed':False}
        try:
            center=numeric_root(helper,campaign,settings['box_L50'],prod,M,a,zinit)
            if center is None:
                trial['reason']='no converged L50 root';result['numerical_seed_trials'].append(trial);continue
            z=complex(center['cr'],center['ci'])
            trial['L50']=center
            trial['abs_complex_change_from_seed']=abs(z-zinit)
            successes={};issues=[]
            for name in ('strict_L50_refined','box_L60'):
                got=numeric_root(helper,campaign,settings[name],prod,M,a,z)
                if got is None:issues.append('missing converged '+name);continue
                delta_cr=abs(got['cr']-z.real);delta_ci=abs(got['ci']-z.imag)
                successes[name]={**got,'delta_cr':delta_cr,'delta_ci':delta_ci}
                if max(delta_cr,delta_ci)>1e-7:issues.append('spectral mismatch '+name)
            trial['strict_box_checks']=successes
            if not issues:
                mc=modal_check(M,a,z,science)
                trial['modal']=mc
                if not mc['pass']:issues.extend(mc['issues'])
            trial['numerical_issues']=issues
            trial['passed']=not issues
        except Exception as exc:
            trial['error_type']=type(exc).__name__
            trial['reason']=str(exc)[:1600]
        result['numerical_seed_trials'].append(trial)
    passes=[t for t in result['numerical_seed_trials'] if t['passed']]
    refpass=[t for t in passes if t['seed']=='reference']
    if refpass and refpass[0]['abs_complex_change_from_seed']<=1e-5:
        result['numerical_diagnostic']='ORIGINAL_REFERENCE_LOCALLY_NUMERICALLY_QUALIFIED'
    elif passes:
        result['numerical_diagnostic']='ALTERNATIVE_NUMERICALLY_QUALIFIED_ROOT_FOUND_REVIEW_REQUIRED'
    else:
        result['numerical_diagnostic']='NO_NUMERICALLY_QUALIFIED_ROOT_FROM_TWO_SEEDS'
    result['n_seed_passes']=len(passes)
    return result

def numerical(work,out):
    root,s4,d,flags,allscreen,uncorrected,metrics,files=get_counts(work)
    summaryj=readj(out/'00_SUMMARY.json')
    check(sha(files['fixed'])==summaryj['input_fixed_failure_sha256'],'source failure table changed')
    check(summaryj['unconfirmed_ids']==sorted(UNCERTAIN_IDS),'target list drift')
    provenance=pd.read_csv(out/'05_UNCONFIRMED_PROVENANCE.csv')
    check(not (provenance.source_sha=='SHA_MISMATCH_OR_ABSENT').any(),'source result SHA mismatch')
    science,mod,interface_sha=get_classical(work)
    recs=[]
    resultdir=out/'numerical'
    resultdir.mkdir(exist_ok=True)
    for i,row in enumerate(flags.sort_values('target_id').itertuples(index=False),1):
        p=resultdir/f'ID{int(row.target_id):04d}_NUMERICAL_CHECK.json'
        if p.exists():
            check(int(readj(p)['target_id'])==int(row.target_id),'cached result ID mismatch')
            result=readj(p)
        else:
            print(f'[NUMERICAL {i}/{len(flags)}] ID{int(row.target_id)} M={float(row.Mach):.6f} alpha={float(row.alpha):.9f}',flush=True)
            result=inspect_one(row,science)
            result['solver_interface_sha256']=interface_sha
            writej(p,result)
            print(f'  -> {result["numerical_diagnostic"]}',flush=True)
        recs.append({'target_id':result['target_id'],'Mach':result['Mach'],'alpha':result['alpha'],
                     'numerical_diagnostic':result['numerical_diagnostic'],
                     'branch_Blumen_certified':result['branch_Blumen_certified'],
                     'n_seed_passes':result['n_seed_passes'],
                     'saved_numerical_proof':str(p),'sha256':sha(p)})
    df=pd.DataFrame(recs)
    csvx(out/'06_NUMERICAL_QUALIFICATION_11.csv',df)
    verdict={'target_ids':sorted(UNCERTAIN_IDS),'n_processed':len(df),
             'n_original_locally_numeric_pass':int((df.numerical_diagnostic=='ORIGINAL_REFERENCE_LOCALLY_NUMERICALLY_QUALIFIED').sum()),
             'n_alternative_qualified':int((df.numerical_diagnostic=='ALTERNATIVE_NUMERICALLY_QUALIFIED_ROOT_FOUND_REVIEW_REQUIRED').sum()),
             'n_no_qualified_root':int((df.numerical_diagnostic=='NO_NUMERICALLY_QUALIFIED_ROOT_FROM_TWO_SEEDS').sum()),
             'branch_certificates':0,'reference_changes':0,
             'note':'No REF2000 correction is authorized by this audit; fixed-point eigenpair checks are distinct from Blumen branch selection.'}
    check(len(df)==len(UNCERTAIN_IDS),'incomplete qualification')
    writej(out/'07_NUMERICAL_SUMMARY.json',verdict)
    print('===== CLASSICAL INSPECTION COMPLETED =====',flush=True)
    print(df[['target_id','Mach','alpha','numerical_diagnostic']].to_string(index=False),flush=True)
    print('REPORT:',out/'07_NUMERICAL_SUMMARY.json',flush=True)
    print('REFERENCES_MODIFIEES=0  NO_RETRAINING=YES',flush=True)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--mode',choices=('summary','numerical'),required=True)
    ap.add_argument('--work',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    work=args.work.resolve();out=args.out.resolve()
    check(out.parent==(work/S4_REL).resolve(),'Output must be within Stage4')
    if args.mode=='summary':summary(work,out)
    else:numerical(work,out)

if __name__=='__main__':main()

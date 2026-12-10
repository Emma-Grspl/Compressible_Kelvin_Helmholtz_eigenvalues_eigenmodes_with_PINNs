#!/usr/bin/env python3
"""S4_AB: exactly 2000 non-training-anchor diagnostic coordinates.

Stages: classical -> inference -> metrics. No frozen input is written.
The original 1989 S4_AB predictions are kept, 11 new coordinates are solved
and inferred using the *same* baseline/tuned checkpoints. Fails closed.
"""
from __future__ import annotations
import argparse, csv, hashlib, importlib.util, json, math, os, sys, traceback
from pathlib import Path

import numpy as np
import pandas as pd

CHARTS = ('C00','C01','C02','C10','C11','C12','C20','C21','C22','C30','C31','C32','C40','C41')
TUNED = {'C00':'S4_A1_C00','C01':'S4_A1_C01','C40':'S4_B1_C40','C41':'S4_B1_C41'}
BASELINE_SHA = '8c063b25f6f668b46dbffa0e93722e2f84c3f40d7dcf0e8ada6d978a2a8441e4'


def demand(ok, msg):
    if not ok: raise RuntimeError('STOP: '+msg)

def shasum(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def readj(p):return json.loads(Path(p).read_text())

def writej(p,o):
    p=Path(p)
    with p.open('x') as f:
        json.dump(o,f,indent=2,sort_keys=True,allow_nan=False,default=str)
        f.write('\n')

def table(p):return pd.read_csv(p,encoding='utf-8-sig',keep_default_na=False)

def xy(r):return (round(float(r['Mach']),9),round(float(r['alpha']),9))

def setup(root,out):
    s4=root/'experiments/stage4_expert_tuning'
    p=s4/'experiments/S4_AB_ANCHOR_DENSITY_V1/payload'
    f=root/'experiments/new_baseline_complete_frozen'
    orig=f/'upstream_frozen_B/reference/01_ALL_2000_NUMERIC_CANDIDATES.csv'
    corrected=s4/'ref2000_blumen_patch_ID195_Z5BmROJV/REF2000_BLUMEN_ID195_CORRECTED.csv'
    cache=s4/'experiments/S4_AB_ANCHOR_DENSITY_V1/audits/ref2000_AB_v1/S4_AB_combined_ALL_CHART_PREDICTIONS.csv'
    audit=s4/'tools/audit_stage4_ab_v1.py'
    for name,path in [('frozen',f),('payload',p),('REF original',orig),('REF corrected',corrected),('S4_AB cached predictions',cache),('historical evaluator',audit)]:
        demand(path.exists(),name+' absent: '+str(path))
    frozen=readj(f/'FROZEN_OK.json')
    demand(frozen.get('complete') is True and frozen.get('manifest_sha256')==BASELINE_SHA,'frozen Stage3 mismatch')
    manifest=readj(p/'STAGE4_INPUT_MANIFEST.json')
    demand(manifest['n_anchors']==99 and manifest['frozen_stage3_manifest_sha256']==BASELINE_SHA,'S4_AB manifest mismatch')
    anchorpath=p/'assets/MODAL_REFERENCE_INDEX_99.csv'
    demand(shasum(anchorpath)==manifest['index_99_sha256'],'N99 anchor index SHA mismatch')
    return {'root':root,'s4':s4,'p':p,'f':f,'orig':orig,'corrected':corrected,'cache':cache,'audit':audit,'anchorpath':anchorpath,'manifest':manifest,'out':out}


def eligible(chart_configs,M,a):
    return [c for c,x in chart_configs.items()
            if float(x['mach_min'])-1e-10<=M<=float(x['mach_max'])+1e-10
            and float(x['alpha_min'])-1e-10<=a<=float(x['alpha_max'])+1e-10]


def prepare(cfg):
    original=table(cfg['orig']); ref=table(cfg['corrected']); anc=table(cfg['anchorpath']); old_pred=table(cfg['cache'])
    demand(len(original)==len(ref)==2000 and len(anc)==99,'unexpected input counts')
    demand(original.target_id.is_unique and ref.target_id.is_unique,'nonunique reference IDs')
    demand(set(original.target_id)==set(ref.target_id),'reference ID coverage changed')
    cols=list(original.columns)
    demand(cols==list(ref.columns),'REF2000 schema changed')
    merged=original.merge(ref,on='target_id',suffixes=('_old','_new'),validate='one_to_one')
    changed=[int(r['target_id']) for _,r in merged.iterrows()
             if any(str(r[k+'_old'])!=str(r[k+'_new']) for k in cols if k!='target_id')]
    demand(changed==[195],f'corrected REF changed unexpected IDs: {changed}')
    akeys={xy(r) for _,r in anc.iterrows()}
    demand(len(akeys)==99,'N99 duplicated anchor coords')
    orig_keys=[xy(r) for _,r in ref.iterrows()]
    demand(len(set(orig_keys))==2000,'duplicated REF coordinates')
    anchor_ids=[int(r.target_id) for _,r in ref.iterrows() if xy(r) in akeys]
    demand(len(anchor_ids)==11,'expected 11 test-anchor overlaps; got '+str(anchor_ids))
    demand(len(old_pred)==3369 and old_pred.target_id.nunique()==1989,'cached S4_AB counts changed')
    cached_ids=set(map(int,old_pred.target_id))
    surviving_ids=set(map(int,ref.target_id))-set(anchor_ids)
    demand(cached_ids==surviving_ids, 'cached predictions not exactly the 1989 non-anchors')
    demand(not old_pred.duplicated(['target_id','chart']).any(),'duplicate cached (target,chart)')
    demand(set(old_pred.chart).issubset(CHARTS),'unknown cached chart')
    # Verify that *every training dataset*, not just the N99 index, agrees with N99.
    for folder,pattern in [('reference_datasets','*_anchors.csv'),('datasets','*_anchors.csv')]:
        for path in sorted((cfg['p']/folder).glob(pattern)):
            keys={xy(r) for _,r in table(path).iterrows()}
            demand(keys<=akeys,'additional training anchor outside N99: '+str(path))
    charts={c:readj(cfg['p']/f'reference_configs/{c}.json') for c in CHARTS}
    for c in CHARTS:
        if c in TUNED:
            cp=cfg['p']/f'runs/{TUNED[c]}/final_checkpoint.pt'
        else:
            cp=cfg['p']/f'reference_runs/{c}/final_checkpoint.pt'
            demand(cp.exists() and shasum(cp)==cfg['manifest']['original_checkpoint_sha256'][c], 'baseline checkpoint drift '+c)
        demand(cp.is_file(),'missing model checkpoint '+str(cp))
    return ref,old_pred,anc,anchor_ids,akeys,charts


def candidate_coords(r, variant):
    M=float(r['Mach']);a=float(r['alpha'])
    # Deterministic perturbations; chosen without PINN predictions or outcomes.
    dM,da=[(0.00231,0.00137),(0.00313,0.00211),(0.00171,0.00119),(0.00403,0.00243)][variant]
    sign_m=1 if M<=1.85 else -1
    if M>=1.998:sign_m=-1
    sign_a=1 if a<=0.20 else -1
    if a>=0.35:sign_a=-1
    if a<=0.053:sign_a=1
    return round(M+sign_m*dM,10),round(a+sign_a*da,10)


def plans(ref,anc,ids,akeys,charts):
    byid=ref.set_index('target_id')
    all_ref={xy(r) for _,r in ref.iterrows()}
    result=[];used=set()
    for k,source_id in enumerate(ids):
        r=byid.loc[source_id]; M0=float(r['Mach']);a0=float(r['alpha'])
        anchor=anc[(abs(anc.Mach.astype(float)-M0)<1e-9)&(abs(anc.alpha.astype(float)-a0)<1e-9)]
        demand(len(anchor)==1,'anchor match not unique '+str(source_id))
        a=anchor.iloc[0]
        demand(abs(float(a['cr'])-float(r['cr']))<1e-10 and abs(float(a['ci'])-float(r['ci']))<1e-10,
               'frozen training anchor / REF2000 mismatch for ID '+str(source_id))
        alternatives=[]
        for variant in range(4):
            M1,a1=candidate_coords(r,variant)
            key=(round(M1,9),round(a1,9))
            cov=eligible(charts,M1,a1)
            if not (1.<=M1<=2. and 0.05<=a1<=.36 and cov):continue
            if key in (all_ref|akeys|used):continue
            alternatives.append({'Mach':M1,'alpha':a1,'charts':cov})
        demand(alternatives,'no valid off-anchor replacements for '+str(source_id))
        used.add((round(alternatives[0]['Mach'],9),round(alternatives[0]['alpha'],9)))
        result.append({'target_id':2000+k,'replaces_anchor_target_id':source_id,
                       'origin':{'anchor_id':int(a['anchor_id']),'Mach':M0,'alpha':a0,
                                 'cr':float(a['cr']),'ci':float(a['ci'])},
                       'candidates':alternatives})
    demand(len(result)==11,'wrong replacement count')
    return result


def load_classical(cfg):
    import pandas as pd
    source=cfg['root']/'experiments/baseline/campaign/p3_branch_modal_qual_v1/scripts/kh_sup_p3_branch_modal_qual_v1.py'
    demand(source.is_file(),'missing frozen P3 classical solver: '+str(source))
    spec=importlib.util.spec_from_file_location('kh_s4_ref2000_nonanchor_p3',source)
    helper=importlib.util.module_from_spec(spec);sys.modules[spec.name]=helper;spec.loader.exec_module(helper)
    base=cfg['root']/'experiments/baseline/campaign'
    p1=base/'p1_calibration_v1';v5=base/'p1_robust_reaudit_v5'
    config,campaign,audit,modal,settings=helper.load_science(p1,v5)
    prod=readj(p1/'code/configs/production/classical/dense_supersonic_campaign_config.json')
    return helper,config,campaign,audit,modal,settings,prod,source


def getroot(helper,campaign,setting,prod,M,a,z):
    got,trials=helper.solve_from(campaign,setting,prod,M,a,z)
    if got is None:return None
    r={k:float(got[k]) for k in ('cr','ci','residual')}
    if not all(math.isfinite(v) for v in r.values()) or r['ci']<=0 or r['residual']>1e-8:return None
    return r


def solve_one(cfg,plan,params):
    helper,config,campaign,audit,modal,settings,prod,source=params
    import pandas as pd
    old=plan['origin']; M0=old['Mach'];a0=old['alpha'];z0=complex(old['cr'],old['ci'])
    attempts=[]
    for candidate in plan['candidates']:
        M1=float(candidate['Mach']);a1=float(candidate['alpha'])
        for nsteps in (2,4,8):
            try:
                z=z0;series=[];reason=None
                for j in range(1,nsteps+1):
                    t=j/nsteps;M=M0+(M1-M0)*t;a=a0+(a1-a0)*t
                    got=getroot(helper,campaign,settings['box_L50'],prod,M,a,z)
                    if got is None:reason=f'no numerical root at {j}/{nsteps}';break
                    nz=complex(got['cr'],got['ci'])
                    if abs(nz-z)>.015:reason=f'eigenvalue jump at {j}/{nsteps}';break
                    series.append({'Mach':M,'alpha':a,**got});z=nz
                if reason is not None:
                    attempts.append({'candidate':candidate,'steps':nsteps,'reason':reason});continue
                eig={}
                for name in ('strict_L50_refined','box_L60'):
                    r=getroot(helper,campaign,settings[name],prod,M1,a1,z)
                    if r is None:reason='spectral convergence '+name;break
                    if max(abs(r['cr']-z.real),abs(r['ci']-z.imag))>1e-7:
                        reason='spectral component discrepancy '+name;break
                    eig[name]=r
                if reason is not None:
                    attempts.append({'candidate':candidate,'steps':nsteps,'reason':reason});continue
                # Original stricter modal validation settings, at the actual target Mach.
                all_modes={};details={};issues=[]
                for setting in config['modal_settings']:
                    name=setting['id'];md=dict(prod);md.update(setting)
                    arr,metrics=modal.reconstruct_mode(
                        row=pd.Series({'alpha':a1,'cr':z.real,'ci':z.imag,'matching_y':1.0}),
                        Mach=M1,config=md)
                    vals={k:float(metrics[k]) for k in ('gamma_mismatch_at_match','mu_left','mu_right','left_far_amplitude','right_far_amplitude')}
                    if (not all(math.isfinite(v) for v in vals.values()) or vals['gamma_mismatch_at_match']>1e-6
                        or min(vals['mu_left'],vals['mu_right'])<=0 or max(vals['left_far_amplitude'],vals['right_far_amplitude'])>1e-5):
                        issues.append('modal gate '+name)
                    all_modes[name]=arr;details[name]=vals
                if 'modal_nominal' in all_modes and 'modal_strict' in all_modes:
                    comparisons=audit.modal_errors(all_modes,config)
                    match=next(x for x in comparisons if x.get('modal_setting')=='modal_nominal')
                    ml2=float(match['p_rel_l2_core']);details['nominal_vs_strict_core_l2']=ml2
                    if not math.isfinite(ml2) or ml2>1e-3:issues.append('modal core L2')
                else:issues.append('missing strict or nominal mode')
                if issues:
                    attempts.append({'candidate':candidate,'steps':nsteps,'reason':';'.join(issues)});continue
                back=getroot(helper,campaign,settings['box_L50'],prod,M0,a0,z)
                if back is None or abs(complex(back['cr'],back['ci'])-z0)>1e-5:
                    attempts.append({'candidate':candidate,'steps':nsteps,'reason':'reverse anchor mismatch'});continue
                return {'version':'S4AB_NONANCHOR_2000_V1','new_target_id':plan['target_id'],
                        'removed_training_anchor_target_id':plan['replaces_anchor_target_id'],
                        'origin':old,'Mach':M1,'alpha':a1,'cr':float(z.real),'ci':float(z.imag),
                        'residual':series[-1]['residual'],'spectral_other_boxes':eig,
                        'modal_validated':True,'modal_checks':details,
                        'reverse_to_source_error':float(abs(complex(back['cr'],back['ci'])-z0)),
                        'continuation':series,'training_anchors_used_as_initialization_only':True,
                        'not_global_Blumen_branch_certificate':True,
                        'p3_solver_sha256':shasum(source),'attempts':attempts}
            except Exception as exc:
                attempts.append({'candidate':candidate,'steps':nsteps,'reason':f'{type(exc).__name__}: {exc}'})
                continue
    raise RuntimeError(f'ID{plan["replaces_anchor_target_id"]}: all 11-point candidate solves failed; '+str(attempts[-8:]))


def stage_classical(cfg):
    ref,oldpred,anc,excluded,akeys,charts=prepare(cfg)
    ps=plans(ref,anc,excluded,akeys,charts)
    out=cfg['out'];out.mkdir(parents=True,exist_ok=True)
    demand(not (out/'TEST_REF2000_NONANCHOR_2000.csv').exists(),'classical output already finished; no overwrite')
    if not (out/'00_PLAN.json').exists():writej(out/'00_PLAN.json',{'original_test_points':2000,'removed_training_anchors':excluded,'surviving_cached':1989,'replacements':ps})
    stored=readj(out/'00_PLAN.json'); demand(stored['replacements']==ps,'plan drift across rerun')
    (out/'classical').mkdir(exist_ok=True)
    science=load_classical(cfg)
    solved=[]
    for i,plan in enumerate(ps,1):
        result_path=out/'classical'/f"new_{plan['target_id']:04d}.json"
        if result_path.exists():
            result=readj(result_path)
            demand(result['origin']==plan['origin'] and result['new_target_id']==plan['target_id'] and result['modal_validated'], 'existing solved point mismatch')
        else:
            print(f'[CLASSICAL {i}/11] replacing anchor ID{plan["replaces_anchor_target_id"]}',flush=True)
            result=solve_one(cfg,plan,science)
            writej(result_path,result)
            print(f'[PASS] ID{plan["target_id"]} M={result["Mach"]:.9f} alpha={result["alpha"]:.9f} cr={result["cr"]:.10g} ci={result["ci"]:.10g}',flush=True)
        solved.append((result,result_path))
    template_cols=list(ref.columns)
    old=ref[~ref.target_id.isin(excluded)].copy()
    new_rows=[]
    for r,p in solved:
        obj={col:'' for col in template_cols}
        obj.update({'target_id':int(r['new_target_id']),'Mach':r['Mach'],'alpha':r['alpha'],'cr':r['cr'],'ci':r['ci'],
                    'source':'S4_AB_CLASSICAL_NONANCHOR_V1','v2_original_status':'NEW_NUMERIC_MODAL_VALIDATED',
                    'source_result':str(p),'source_result_sha256':shasum(p)})
        new_rows.append(obj)
    test=pd.concat([old,pd.DataFrame(new_rows,columns=template_cols)],ignore_index=True)
    test=test.sort_values('target_id').reset_index(drop=True)
    demand(len(test)==2000 and test.target_id.is_unique,'not exactly 2000 unique IDs')
    k=[xy(row) for _,row in test.iterrows()]
    demand(len(set(k))==2000 and not (set(k)&akeys),'test/train overlap or duplicate coordinate')
    demand(all(eligible(charts,float(r.Mach),float(r.alpha)) for _,r in test.iterrows()),'test point lacks chart coverage')
    target=out/'TEST_REF2000_NONANCHOR_2000.csv';test.to_csv(target,index=False)
    writej(out/'01_CLASSICAL_COMPLETE.json',{'n_test':2000,'n_old_nonanchors':1989,'n_new':11,
            'excluded_anchor_ids':excluded,'new_target_ids':[r['new_target_id'] for r,_ in solved],
            'training_anchor_count':99,'train_test_intersection':0,
            'test_csv_sha256':shasum(target),'checkpoint_training_data_unchanged':True,
            'selection_uses_PINN_predictions':False,
            'caveat':'Prior 1989 REF2000 points were used in model diagnostics; this is non-anchor evaluation, not a sealed independent holdout.'})
    print('[CLASSICAL COMPLETE] 2000 non-anchors; 11 new classical validated; no frozen inputs modified',flush=True)


def import_audit(cfg):
    spec=importlib.util.spec_from_file_location('s4_ab_original_audit_nontest',cfg['audit'])
    module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
    return module


def stage_inference(cfg):
    import torch
    ref,oldpred,anc,excluded,akeys,charts=prepare(cfg)
    out=cfg['out']; test_path=out/'TEST_REF2000_NONANCHOR_2000.csv'
    demand(test_path.is_file() and shasum(test_path)==readj(out/'01_CLASSICAL_COMPLETE.json')['test_csv_sha256'],'classical stage not complete')
    target=out/'PREDICTIONS_S4_AB_2000.csv';demand(not target.exists(),'inference output exists')
    test=table(test_path);new=test[test.target_id>=2000].copy();demand(len(new)==11,'new ref count invalid')
    module=import_audit(cfg)
    code=(cfg['p']/'code').resolve();os.chdir(code);sys.path.insert(0,str(code))
    from scripts.pinn_supersonic import train_global_supersonic_kappa_q_logamp_continuousM as trainer
    demand(Path(trainer.__file__).resolve()==code/'scripts/pinn_supersonic/train_global_supersonic_kappa_q_logamp_continuousM.py','wrong trainer source')
    records=[];checkpoints={}
    for c in CHARTS:
        sub=new[[c in eligible(charts,float(r.Mach),float(r.alpha)) for _,r in new.iterrows()]].copy()
        if len(sub)==0:continue
        cp=(cfg['p']/f'runs/{TUNED[c]}/final_checkpoint.pt') if c in TUNED else (cfg['p']/f'reference_runs/{c}/final_checkpoint.pt')
        ck=torch.load(cp,map_location='cpu',weights_only=False)
        demand(isinstance(ck.get('config'),dict) and 'model_state_dict' in ck,'invalid checkpoint '+c)
        if c in TUNED:
            expected=readj(cfg['p']/f'configs/{TUNED[c]}.json')
            demand(all(ck['config'].get(k)==expected.get(k) for k in ('model','loss_weights','seed')),
                   'S4_AB tuned checkpoint protocol mismatch '+c)
        model=trainer.build_model(ck['config']).to('cpu')
        model.load_state_dict(ck['model_state_dict'],strict=True)
        vals=module.spectrum(model,sub)
        demand(vals.shape==(len(sub),2) and np.isfinite(vals).all(),'invalid spectrum '+c)
        checkpoint_hash=shasum(cp);checkpoints[c]=checkpoint_hash
        for (_,r),(cr,ci) in zip(sub.iterrows(),vals):
            ob=r.to_dict();ob.update({'chart':c,'cr_pred':float(cr),'ci_pred':float(ci),
                'checkpoint_sha256':checkpoint_hash})
            records.append(ob)
        print(f'[INFERENCE {c}] {len(sub)} new non-anchors',flush=True)
        del model,ck
    extra=pd.DataFrame(records)
    demand(set(extra.target_id)==set(new.target_id),'some new points have no chart')
    merged=oldpred.copy()
    # Keep historical 1989 predictions exactly, but update their reference columns using the corrected CSV.
    byid=test.set_index('target_id')
    for col in ref.columns:
        if col!='target_id' and col in merged.columns:
            merged[col]=merged.target_id.map(byid[col])
    for col in merged.columns:
        if col not in extra.columns:extra[col]=np.nan
    for col in extra.columns:
        if col not in merged.columns:merged[col]=np.nan
    joined=pd.concat([merged,extra[merged.columns]],ignore_index=True)
    demand(joined.target_id.nunique()==2000 and not joined.duplicated(['target_id','chart']).any(),'inference coverage / duplication invalid')
    joined['n_charts']=joined.groupby('target_id').target_id.transform('size')
    for comp in ('cr','ci'):
        joined[comp+'_abs_error']=(pd.to_numeric(joined[comp+'_pred'])-pd.to_numeric(joined[comp])).abs()
    joined.to_csv(target,index=False)
    writej(out/'02_INFERENCE_COMPLETE.json',{'new_coordinates':11,'total_coordinates':2000,'n_chart_predictions':len(joined),
        'checkpoint_sha256':checkpoints,'model':'S4_AB_combined only','cached_1989_prediction_reuse':True,
        'output_sha256':shasum(target),'no_retraining':True})
    print('[INFERENCE COMPLETE] 2000 unique non-anchor coords; S4_AB only',flush=True)


def stage_metrics(cfg):
    ref,oldpred,anc,excluded,akeys,charts=prepare(cfg)
    out=cfg['out']; p=out/'PREDICTIONS_S4_AB_2000.csv';testpath=out/'TEST_REF2000_NONANCHOR_2000.csv'
    demand(p.is_file() and shasum(p)==readj(out/'02_INFERENCE_COMPLETE.json')['output_sha256'],'inference not complete')
    frame=pd.read_csv(p);test=pd.read_csv(testpath)
    demand(frame.target_id.nunique()==len(test)==2000,'not 2000 tested coordinates')
    demand(not set(map(xy, (r for _,r in test.iterrows()))) & {xy(r) for _,r in anc.iterrows()},'train-test leakage')
    module=import_audit(cfg)
    historical=pd.read_csv(cfg['cache']); fref=pd.read_csv(cfg['orig'])
    # Historical audit self-check: original Stage4 combined hard=56 and 1989 coordinates.
    historical,orig_ref=historical.copy(),fref.set_index('target_id')
    for c in ('cr','ci'):historical[c]=historical.target_id.map(orig_ref[c])
    old_ranges={c:float(fref[c].max()-fref[c].min()) for c in ('cr','ci')}
    historical_metrics,_=module.report_frame(historical,old_ranges)
    demand(historical_metrics['hard_no_chart_passes']==56 and historical_metrics['n_unique_coordinates']==1989,'historical metrics not reproduced')
    ranges={c:float(test[c].max()-test[c].min()) for c in ('cr','ci')}
    demand(all(0<v<2 for v in ranges.values()),'invalid corrected ranges')
    metrics,groups=module.report_frame(frame,ranges)
    demand(metrics['n_unique_coordinates']==2000,'2000-point metric coverage failed')
    data=frame.copy()
    for c in ('cr','ci'):data[c+'_pct']=(data[c+'_pred']-data[c]).abs()*100/ranges[c]
    data['max_pct']=data[['cr_pct','ci_pct']].max(axis=1)
    data['both_pass']=(data.cr_pct<5)&(data.ci_pct<5)
    # The same logic as the original historical evaluator: any chart is a pass.
    winning=data.sort_values('max_pct').drop_duplicates('target_id')
    statuses=groups[['any_pass','all_pass']].reset_index()
    report=winning.merge(statuses,on='target_id',validate='one_to_one')
    report=report.sort_values(['any_pass','max_pct','target_id'],ascending=[True,False,True])
    failed=report[~report.any_pass].copy()
    demand(len(failed)==metrics['hard_no_chart_passes'],'per-point / global failure mismatch')
    report.to_csv(out/'03_POINTWISE_ALL_2000.csv',index=False)
    failed.to_csv(out/'04_FAILURES_GT5_S4_AB.csv',index=False)
    writej(out/'03_FINAL_METRICS.json',{'model':'S4_AB_combined / new_baseline_complete',
        'reference':'2000 non-training-anchor diagnostic coords, ID195 corrected, 11 new numerical classical references',
        'nonanchor_test_count':2000,'anchor_overlap_count':0,'train_anchor_count':99,
        'original_1989_historical_hard':historical_metrics['hard_no_chart_passes'],
        'n_new_test_coordinates':11,'normalization_ranges':ranges,'metrics':metrics,
        'gt5_unique_count':len(failed), 'no_chart_or_missing_predictions':2000-len(report),
        'important':'This is not a sealed independent holdout: 1989 REF2000 coords were previously diagnostic/model-selected.'})
    print('=== S4_AB — REF2000 2000 HORS ANCRES ===',flush=True)
    print('POINTS=2000 ANCRES_DANS_TEST=0',flush=True)
    print('CHART_PREDICTIONS=',metrics['n_chart_predictions'],flush=True)
    print('HARD_GT5=',metrics['hard_no_chart_passes'],flush=True)
    for c in ('cr','ci'):
        print(c, 'mean_norm_pct=',metrics[c]['mean_norm_pct'],'max_norm_pct=',metrics[c]['max_norm_pct'],
              'chart_prediction_failures=',metrics[c]['n_chart_prediction_failures'],flush=True)
    print('TOP_20_FAILURES')
    for _,r in failed.head(20).iterrows():
        print(f"ID{int(r.target_id):04d} M={r.Mach:.7f} alpha={r.alpha:.9f} chart={r.chart} err_max_pct={r.max_pct:.5f}")
    print('DONE:',out,flush=True)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--stage',choices=['classical','inference','metrics'],required=True)
    args=ap.parse_args();cfg=setup(args.root.resolve(),args.out.resolve())
    {'classical':stage_classical,'inference':stage_inference,'metrics':stage_metrics}[args.stage](cfg)

if __name__=='__main__':main()

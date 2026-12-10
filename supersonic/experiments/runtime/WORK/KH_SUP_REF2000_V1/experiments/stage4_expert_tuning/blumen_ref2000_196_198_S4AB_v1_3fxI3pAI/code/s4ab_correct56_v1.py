#!/usr/bin/env python3
"""Targeted correction for S4_AB non-anchor 2000-point REF2000 evaluation.

Stage solve: compute only IDs 196,197,198 from nearest certified Blumen V1
branch point with the existing P1/P3 classical solver, spectral and modal gates.
Stage metrics: create a NEW corrected 2000-point reference and recompute S4_AB
metrics from 3387 cached chart predictions; review all remaining failures.
Frozen/reference/Stage4 historical inputs are read only.
"""
from __future__ import annotations
import argparse
import bisect
import csv
import hashlib
import importlib.util
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

TARGET_IDS=(196,197,198)
SOURCE_2000='ref2000_nonanchor_test2000_v1_kZ1Q8Mim'

def need(ok,msg):
    if not ok:raise RuntimeError('STOP: '+msg)

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def load_json(path):return json.loads(Path(path).read_text(encoding='utf-8'))

def json_new(path,data):
    with Path(path).open('x',encoding='utf-8') as f:
        json.dump(data,f,indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False)
        f.write('\n')

def csv_new(df,path):
    need(not Path(path).exists(),'Output already exists: '+str(path))
    df.to_csv(path,index=False)

def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    need(spec is not None and spec.loader is not None,'No module: '+str(path))
    m=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=m
    spec.loader.exec_module(m)
    return m

def paths(work):
    root=work/'KH_SUP_REF2000_V1'
    s4=root/'experiments/stage4_expert_tuning'
    previous=s4/SOURCE_2000
    v4file=s4/'classical_A2_Blumen_extension_v4/blumen_extension_v4.py'
    v1json=s4/'classical_A2_Blumen_continuation_v1/01_CONTINUATION.json'
    audit=s4/'tools/audit_stage4_ab_v1.py'
    anchors=root/'experiments/stage4_expert_tuning/experiments/S4_AB_ANCHOR_DENSITY_V1/payload/assets/MODAL_REFERENCE_INDEX_99.csv'
    for p in (v4file,v1json,audit,anchors,previous/'TEST_REF2000_NONANCHOR_2000.csv',previous/'PREDICTIONS_S4_AB_2000.csv',previous/'03_FINAL_METRICS.json',previous/'04_FAILURES_GT5_S4_AB.csv',previous/'01_CLASSICAL_COMPLETE.json',previous/'02_INFERENCE_COMPLETE.json'):
        need(p.is_file(),'Missing required input '+str(p))
    return root,s4,previous,v4file,v1json,audit,anchors

def input_data(previous,anchors):
    testpath=previous/'TEST_REF2000_NONANCHOR_2000.csv'
    predpath=previous/'PREDICTIONS_S4_AB_2000.csv'
    first=load_json(previous/'01_CLASSICAL_COMPLETE.json')
    second=load_json(previous/'02_INFERENCE_COMPLETE.json')
    met=load_json(previous/'03_FINAL_METRICS.json')
    need(sha(testpath)==first['test_csv_sha256'],'Classical REF2000 test SHA changed')
    need(sha(predpath)==second['output_sha256'],'S4_AB prediction SHA changed')
    need(met['nonanchor_test_count']==2000 and met['anchor_overlap_count']==0,'Original 2000 test not validated')
    need(met['metrics']['hard_no_chart_passes']==56,'Expected 56 original failures')
    test=pd.read_csv(testpath,keep_default_na=False)
    pred=pd.read_csv(predpath,keep_default_na=False)
    anc=pd.read_csv(anchors)
    need(len(test)==2000 and test.target_id.is_unique,'TEST count/IDs wrong')
    need(pred.target_id.nunique()==2000 and len(pred)==3387,'Prediction count wrong')
    need(len(anc)==99,'N99 anchor count wrong')
    keys=lambda f:{(round(float(r.Mach),9),round(float(r.alpha),9)) for r in f.itertuples()}
    need(not keys(test)&keys(anc),'Training anchor present')
    need(len(keys(test))==2000,'Duplicate test coordinates')
    return test,pred,met

def certified_modules(s4,v4file):
    # V4 validates the historical SHA256 and frozen Stage3 source contracts.
    v4=module('blumen_s4_targeted_v4',v4file)
    v1,v3,old,_,_=v4.certified_inputs(s4)
    need(len(old)==35,'Certified V1 trajectory size mismatch')
    base,*_=v1.sources(s4)
    helper,config,campaign,audit,modal,settings,prod=v1.load_science(base)
    return v4,v1,v3,old,helper,config,campaign,audit,modal,settings,prod

def do_solve(s4,previous,v4file,anchors,out):
    test,pred,meta=input_data(previous,anchors)
    need(not (out/'02_CLASSICAL_SOLVE_COMPLETE.json').exists(),'Already solved')
    ctx=certified_modules(s4,v4file)
    v4,v1,v3,old,helper,config,campaign,audit,modal,settings,prod=ctx
    outc=out/'classical';outc.mkdir(parents=True,exist_ok=True)
    done=[]
    for tid in TARGET_IDS:
        r=test.loc[test.target_id==tid]
        need(len(r)==1,'Missing target '+str(tid))
        row=r.iloc[0]
        M=float(row.Mach);alpha=float(row.alpha)
        need(abs(M-1.1)<1e-10 and .09<alpha<.094,'Unexpected coordinate for '+str(tid))
        closest=min(old,key=lambda p:abs(float(p['alpha'])-alpha))
        da=abs(alpha-float(closest['alpha']))
        need(da<=.0005,'No close certified Blumen continuation seed for ID'+str(tid))
        zstart=complex(float(closest['cr']),float(closest['ci']))
        print(f'[BLUMEN ID{tid}] alpha={alpha:.9f} nearest={closest["alpha"]:.12f} gap={da:.3g}',flush=True)
        got,count=v1.root_from(helper,campaign,settings,prod,alpha,zstart)
        need(got is not None,'No Blumen root at ID'+str(tid))
        z=complex(got['cr'],got['ci'])
        need(abs(z-zstart)<.015,'Branch jump at ID'+str(tid))
        spec=v1.qualify(helper,campaign,settings,prod,alpha,got)
        need(spec['pass'],'Spectral convergence failed at ID'+str(tid)+': '+str(spec['issues']))
        strictmode,modetails=v4.modal_strict(v1,v3,config,modal,prod,{'alpha':alpha,**got})
        anchormode,_=v4.modal_strict(v1,v3,config,modal,prod,closest)
        pair=v4.modal_pair(v3,anchormode,strictmode)
        need(not pair['needs_manual_review'],'Modal continuity <0.95 at ID'+str(tid))
        fullmodal=v1.modal_check(config,modal,audit,prod,alpha,got)
        need(fullmodal['pass'],'Modal quality failed at ID'+str(tid)+': '+str(fullmodal['issues']))
        back,_=v1.root_from(helper,campaign,settings,prod,float(closest['alpha']),z)
        need(back is not None,'Reverse root failed at ID'+str(tid))
        reverse_err=v4.quotient(complex(back['cr'],back['ci']),zstart)
        need(reverse_err<1e-5,'Reverse continuation mismatch at ID'+str(tid))
        record={'target_id':tid,'Mach':M,'alpha':alpha,
                'old':{'cr':float(row.cr),'ci':float(row.ci)},
                'new':{'cr':got['cr'],'ci':got['ci']},'seed':{'alpha':float(closest['alpha']),'cr':closest['cr'],'ci':closest['ci'],'delta_alpha':da},
                'numerical':{'original_box':got,'solve_counts':count,'spectral':spec,'modal':fullmodal,'strict_modal_metrics':modetails,
                             'modal_pair':pair,'reverse_quotient_error':float(reverse_err)},
                'method':'Existing classical P1/P3 shooting from certified Blumen V1, local alpha continuation',
                'scientific_decision':'numerically_qualified_Blumen_local_branch',
                'historical_v4_source_sha256':sha(v4file)}
        resultpath=outc/f'ID{tid}_BLUMEN_CLASSICAL.json'
        npz=outc/f'ID{tid}_MODE_STRICT.npz'
        need(not resultpath.exists() and not npz.exists(),'Repeated ID output '+str(tid))
        # Store the strict reconstructed mode as evidence for the new branch.
        np.savez_compressed(npz,y=np.asarray(strictmode['y']),p=np.asarray(strictmode['p']))
        record['mode_npz']=str(npz);record['mode_npz_sha256']=sha(npz)
        json_new(resultpath,record)
        done.append({'target_id':tid,'file':str(resultpath),'sha256':sha(resultpath),'mode_npz_sha256':sha(npz)})
        print(f'[PASS ID{tid}] cr={z.real:.12g} ci={z.imag:.12g} mode_overlap={pair["core20_direct_overlap"]:.8f}',flush=True)
    json_new(out/'02_CLASSICAL_SOLVE_COMPLETE.json',{'target_ids':list(TARGET_IDS),'certificates':done,'n':3})
    print('[CLASSICAL TARGETED COMPLETE] 3 Blumen references recalculated; historical baselines unchanged',flush=True)

def original_source_path(raw,root):
    p=Path(str(raw))
    if not p.is_absolute():return None
    legacy=root/'ref2000_production_v2'
    if p.is_relative_to(legacy):
        p=root/'experiments/baseline/campaign/ref2000_production_v2'/p.relative_to(legacy)
    if not p.is_relative_to(root):return None
    return p if p.is_file() else None

def do_metrics(root,s4,previous,auditfile,anchors,out):
    test,pred,met=input_data(previous,anchors)
    certfile=out/'02_CLASSICAL_SOLVE_COMPLETE.json'
    need(certfile.is_file(),'Classical targeted step incomplete')
    cert=load_json(certfile)
    need(cert['target_ids']==list(TARGET_IDS) and len(cert['certificates'])==3,'Unexpected classical certificates')
    revised=test.copy()
    corrections=[]
    for e in cert['certificates']:
        tid=e['target_id'];p=Path(e['file'])
        need(p.is_file() and sha(p)==e['sha256'],'Corrupt certificate ID'+str(tid))
        r=load_json(p)
        mode=Path(r['mode_npz'])
        need(mode.is_file() and sha(mode)==r['mode_npz_sha256'],'Missing/corrupt mode ID'+str(tid))
        mask=revised.target_id==tid
        need(mask.sum()==1,'ID not unique '+str(tid))
        need(abs(float(revised.loc[mask,'Mach'].iloc[0])-r['Mach'])<1e-12,'M changed')
        need(abs(float(revised.loc[mask,'alpha'].iloc[0])-r['alpha'])<1e-12,'alpha changed')
        need(abs(float(revised.loc[mask,'cr'].iloc[0])-r['old']['cr'])<1e-10,'cr input changed')
        need(abs(float(revised.loc[mask,'ci'].iloc[0])-r['old']['ci'])<1e-10,'ci input changed')
        revised.loc[mask,'cr']=r['new']['cr']
        revised.loc[mask,'ci']=r['new']['ci']
        revised.loc[mask,'source']='BLUMEN_LOCAL_SHOOTING_NUMERICAL_CERTIFIED'
        revised.loc[mask,'source_result']=str(p)
        revised.loc[mask,'source_result_sha256']=sha(p)
        # Older digitized contour fields remain historical metadata, not updated labels.
        corrections.append({'id':tid,'old':r['old'],'new':r['new']})
    before=pred.copy()
    newpred=pred.copy()
    byid=revised.set_index('target_id')
    for k in revised.columns:
        if k!='target_id' and k in newpred.columns:
            newpred[k]=newpred.target_id.map(byid[k])
    for col in ('cr','ci'):
        newpred[col+'_abs_error']=(pd.to_numeric(newpred[col+'_pred'])-pd.to_numeric(newpred[col])).abs()
    newpred['spectral_error']=np.hypot(newpred['cr_abs_error'],newpred['ci_abs_error'])
    audit=module('s4_ab_original_metric_for_corrected_reference',auditfile)
    original_ranges=met['normalization_ranges']
    original_metrics,_=audit.report_frame(before,original_ranges)
    need(original_metrics['hard_no_chart_passes']==56,'Original 56 failures not reproduced')
    need(original_metrics['n_unique_coordinates']==2000,'Historical 2000 coverage not reproduced')
    ranges={c:float(revised[c].max()-revised[c].min()) for c in ('cr','ci')}
    stats,group=audit.report_frame(newpred,ranges)
    need(stats['n_unique_coordinates']==2000 and stats['n_chart_predictions']==3387,'Corrected metric coverage changed')
    checked=set(int(x) for x in revised.target_id)
    need(checked==set(int(x) for x in test.target_id),'2000 test IDs changed')
    # Exact historical 5% decision: a point passes if ANY chart passes in both components.
    for c in ('cr','ci'):
        newpred[c+'_pct']=100*newpred[c+'_abs_error']/ranges[c]
    newpred['max_pct']=newpred[['cr_pct','ci_pct']].max(axis=1)
    selected=newpred.sort_values('max_pct').drop_duplicates('target_id')
    flags=group.reset_index()
    pointwise=selected.merge(flags,on='target_id',validate='one_to_one')
    pointwise=pointwise.sort_values(['any_pass','max_pct','target_id'],ascending=[True,False,True])
    bad=pointwise[~pointwise.any_pass].copy()
    need(len(bad)==stats['hard_no_chart_passes'],'Global vs pointwise discrepancy')
    before_bad=set(int(x) for x in pd.read_csv(previous/'04_FAILURES_GT5_S4_AB.csv').target_id)
    after_bad=set(int(x) for x in bad.target_id)
    # Review ALL 56 historical failures: evidence and category (no automatic scientific acceptance).
    curve=load_json(s4/'classical_A2_Blumen_continuation_v1/01_CONTINUATION.json')['forward']
    series=sorted((float(q['alpha']),complex(float(q['cr']),float(q['ci']))) for q in curve)
    candidates=[]
    for tid in sorted(before_bad):
        r=revised.loc[revised.target_id==tid].iloc[0]
        orig=test.loc[test.target_id==tid].iloc[0]
        src=original_source_path(orig.get('source_result',''),root)
        value=str(orig.get('source_result_sha256','')).strip()
        status=('SOURCE_NOT_FOUND' if src is None else
                'SHA_OK' if len(value)==64 and sha(src)==value else 'SHA_NOT_VERIFIED')
        m=float(r.Mach); a=float(r.alpha)
        refz=complex(float(r.cr),float(r.ci));curve_err=''; near_da=''
        if abs(m-1.1)<1e-10:
            near=min(series,key=lambda t:abs(t[0]-a))
            if abs(near[0]-a)<.0025:
                curve_err=min(abs(refz-near[1]),abs(refz+near[1].conjugate()))
                near_da=abs(near[0]-a)
        groupid='NUMERICALLY_CORRECTED_BLUMEN' if tid in TARGET_IDS else (
            'CLASSICAL_REFERENCE_REQUIRES_REQUALIFICATION' if 'UNRESOLVED' in str(orig.get('v2_original_status','')).upper() or 'UNCONFIRMED' in str(orig.get('source','')).upper() else
            'BLUMEN_MISMATCH_CANDIDATE' if curve_err!='' and float(curve_err)>.01 else
            'MODEL_OR_CLASSICAL_TO_CHECK')
        obs=pointwise.loc[pointwise.target_id==tid]
        need(len(obs)==1,'Missing pointwise target '+str(tid))
        arow=obs.iloc[0]
        candidates.append({'target_id':tid,'Mach':m,'alpha':a,
                           'ref_cr':float(r.cr),'ref_ci':float(r.ci),
                           'best_chart':str(arow.chart),'max_norm_pct':float(arow.max_pct),
                           'still_failing':bool(tid in after_bad),
                           'v2_original_status':str(orig.get('v2_original_status','')),
                           'source_status':str(orig.get('source','')),
                           'source_SHA':status,'blumen_nearest_alpha_gap':near_da,
                           'blumen_nearest_root_gap_exploratory':curve_err,
                           'review_category':groupid})
    review=pd.DataFrame(candidates).sort_values(['still_failing','max_norm_pct'],ascending=[False,False])
    csv_new(revised,out/'03_REF2000_CORRECTED_ID196_198.csv')
    csv_new(newpred,out/'04_S4AB_ALL_CHART_PREDICTIONS_CORRECTED.csv')
    csv_new(pointwise,out/'05_POINTWISE_AFTER.csv')
    csv_new(bad,out/'06_FAILURES_GT5_AFTER.csv')
    csv_new(review,out/'07_REVIEW_ORIGINAL_56.csv')
    json_new(out/'08_METRICS_BEFORE_AFTER.json',{'model':'S4_AB_combined / new_baseline_complete only',
             'n_test':2000,'train_anchor_overlap':0,'n_charts_predictions':3387,
             'before':original_metrics,'after':stats,
             'n_fail_before':len(before_bad),'n_fail_after':len(after_bad),
             'resolved_ids':sorted(before_bad-after_bad),'new_fail_ids':sorted(after_bad-before_bad),
             'classical_corrected':corrections,
             'nonanchor_grid_unchanged':True,'predictions_unchanged':True,
             'note':'This is the diagnostic grid previously used for model choices, not a sealed independent holdout.'})
    print('========== S4_AB TARGETED REF2000 AUDIT ==========',flush=True)
    print(f'POINTS=2000 ANCHORS=0 BEFORE_FAIL={len(before_bad)} AFTER_FAIL={len(after_bad)}',flush=True)
    for c in ('cr','ci'):
        print(f'{c}: mean={original_metrics[c]["mean_norm_pct"]:.7f}% -> {stats[c]["mean_norm_pct"]:.7f}% ; max={original_metrics[c]["max_norm_pct"]:.7f}% -> {stats[c]["max_norm_pct"]:.7f}%',flush=True)
    print('RESOLVED:',sorted(before_bad-after_bad),'NEW_FAILURES:',sorted(after_bad-before_bad),flush=True)
    print('PRIORITY CLASSICAL (unresolved):',review[review.review_category=='CLASSICAL_REFERENCE_REQUIRES_REQUALIFICATION'].target_id.tolist(),flush=True)
    print('TOP_15_AFTER:',flush=True)
    print(review[review.still_failing][['target_id','Mach','alpha','max_norm_pct','review_category']].head(15).to_string(index=False),flush=True)
    print('AUDIT_TERMINE=YES',flush=True)
    print('RESULTS=',out,flush=True)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--stage',choices=['solve','metrics'],required=True)
    ap.add_argument('--work',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args()
    root,s4,previous,v4file,v1json,audit,anchors=paths(a.work.resolve())
    out=a.out.resolve()
    need(out.parent==s4,'Output must be a fresh direct child of Stage4')
    need(out.is_dir(),'Output dir missing')
    if a.stage=='solve':do_solve(s4,previous,v4file,anchors,out)
    else:do_metrics(root,s4,previous,audit,anchors,out)

if __name__=='__main__':main()

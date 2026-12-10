#!/usr/bin/env python3
"""Read-only spectral evaluation of the 12 N76 baseline_plus_modale checkpoints against REF2000.

Does not train, change charts, select a chart in overlaps, or open the trainer's sealed test.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

CHARTS = ('C00','C01','C02','C10','C11','C12','C20','C21','C22','C30','C31','C32')
EXPECTED_TRAINER_SHA = 'a7dbc4147e42ab6fc3f4ae9c48117cee8a57317b7e728ae00f2c943d8343bb62'


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1048576), b''):
            h.update(chunk)
    return h.hexdigest()


def coord(m,a):
    return (round(float(m),9),round(float(a),9))


def stats(df):
    if len(df)==0:return {'n':0}
    out={'n':int(len(df)), 'n_unique_targets': int(df.target_id.nunique())}
    for key in ('cr_abs_error','ci_abs_error','spectral_error','omega_i_abs_error'):
        arr=df[key].to_numpy(float)
        out[key+'_mean']=float(arr.mean());out[key+'_p95']=float(np.quantile(arr,.95));out[key+'_max']=float(arr.max())
    out['fraction_spectral_error_le_1e-2']=float((df.spectral_error<=1e-2).mean())
    return out


def get_spectrum(model, f, device):
    if f.empty:return np.empty((0,2))
    dtype=next(model.parameters()).dtype
    batches=[]
    with torch.no_grad():
        for lo in range(0,len(f),256):
            sub=f.iloc[lo:lo+256]
            alpha=torch.tensor(sub.alpha.to_numpy(float),dtype=dtype,device=device).reshape(-1,1)
            mach=torch.tensor(sub.Mach.to_numpy(float),dtype=dtype,device=device).reshape(-1,1)
            cr,ci=model.get_spectrum(alpha,mach)
            batches.append(np.column_stack((cr.detach().cpu().numpy().reshape(-1),ci.detach().cpu().numpy().reshape(-1))))
    return np.vstack(batches)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--repo',type=Path,required=True)
    ap.add_argument('--atlas',type=Path,required=True, help='.../atlas_n76_fullc_refresh_v2/payload')
    ap.add_argument('--bank',type=Path,required=True, help='.../ref2000_branch_audit_v1/results')
    ap.add_argument('--out',type=Path,required=True,help='New dedicated output folder; must not already exist')
    ap.add_argument('--device',default='cpu')
    args=ap.parse_args()
    repo=args.repo.resolve();atlas=args.atlas.resolve();bank=args.bank.resolve();out=args.out.resolve()
    if out.exists(): raise RuntimeError('Refusing to overwrite pre-existing audit: '+str(out))
    if any(out==p or p in out.parents for p in (repo,atlas,bank)):
        raise RuntimeError('Output must not be within the frozen repo, training or REF2000 input trees')
    bankpath=bank/'01_ALL_2000_NUMERIC_CANDIDATES.csv'
    ref=pd.read_csv(bankpath)
    required={'target_id','Mach','alpha','cr','ci','source'}
    if len(ref)!=2000 or not required.issubset(ref.columns): raise RuntimeError('Unexpected REF2000 table shape/columns')
    if sorted(ref.target_id.astype(int))!=list(range(2000)): raise RuntimeError('REF2000 IDs are missing/duplicated')
    if not np.isfinite(ref[['Mach','alpha','cr','ci']].to_numpy(float)).all():raise RuntimeError('Nonfinite REF2000 data')
    trainerpath=repo/'scripts/pinn_supersonic/train_global_supersonic_kappa_q_logamp_continuousM.py'
    trainer_sha=sha(trainerpath)
    if trainer_sha!=EXPECTED_TRAINER_SHA:
        raise RuntimeError('Historical trainer SHA mismatch: '+trainer_sha+' != '+EXPECTED_TRAINER_SHA)
    sys.path.insert(0,str(repo))
    from scripts.pinn_supersonic import train_global_supersonic_kappa_q_logamp_continuousM as trainer
    device=torch.device(args.device)
    if device.type=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA requested but unavailable')

    # Extract the ACTUAL training coordinates, not the global N76 split flags.
    config_by_chart={}; train_by_chart={}; train_coords=set(); checkpoint_hashes={}; dataset_hashes={}
    for chart in CHARTS:
        run=atlas/'runs'/chart
        cp=run/'final_checkpoint.pt'
        if not cp.is_file():raise RuntimeError('Missing checkpoint '+str(cp))
        # Original historical fullc trainer saved a config in both final checkpoint and resolved_config.json.
        resolved=json.loads((run/'resolved_config.json').read_text())
        path=Path(resolved['dataset_file'])
        if not path.is_absolute(): path=(repo/path).resolve()
        if not path.is_file():raise RuntimeError('Missing chart training dataset '+str(path))
        train=pd.read_csv(path)
        if not {'Mach','alpha','cr','ci','mach_split','usable_as_training_anchor'}.issubset(train.columns):
            raise RuntimeError('Missing chart train columns '+chart)
        is_train=train['mach_split'].astype(str).str.lower().eq('train') & train['usable_as_training_anchor'].astype(str).str.lower().isin(('true','1','yes','y'))
        if not is_train.all():raise RuntimeError(f'{chart}: historical chart dataset includes non-train anchors; review before external evaluation')
        for m,a in zip(train.Mach,train.alpha):train_coords.add(coord(m,a))
        config_by_chart[chart]=resolved;train_by_chart[chart]=train
        checkpoint_hashes[chart]=sha(cp);dataset_hashes[chart]=sha(path)
    if len(train_coords)!=76 or sum(len(t) for t in train_by_chart.values())!=152:
        raise RuntimeError('Actual training usage changed: expected 76 unique coordinates and 152 chart uses')

    k=[coord(m,a) for m,a in zip(ref.Mach,ref.alpha)]
    in_training=np.asarray([c in train_coords for c in k],dtype=bool)
    excluded_ids=[int(v) for v in ref.loc[in_training,'target_id']]
    available=ref.loc[~in_training].copy()
    if len(available)==0:raise RuntimeError('All REF2000 coordinates overlap training inputs')

    predictions=[];perchart={}; reproduction={}
    for chart in CHARTS:
        run=atlas/'runs'/chart
        # weights_only=False is needed to load the historical dict checkpoint on modern PyTorch.
        cp=torch.load(run/'final_checkpoint.pt',map_location=device,weights_only=False)
        conf=cp['config']
        if conf != config_by_chart[chart]:
            raise RuntimeError(f'{chart}: checkpoint and resolved configs differ')
        model=trainer.build_model(conf).to(device)
        model.load_state_dict(cp['model_state_dict'],strict=True)
        model.eval()
        train=train_by_chart[chart]
        tr_pred=get_spectrum(model,train,device)
        old=pd.read_csv(run/'spectral_audit_predictions.csv')
        # Compare by position after matching sorted (Mach,alpha) coordinates.
        old=old.sort_values(['Mach','alpha']).reset_index(drop=True)
        ordered=train.sort_values(['Mach','alpha']).reset_index(drop=True)
        rt_pred=get_spectrum(model,ordered,device)
        if len(old)!=len(ordered) or not np.allclose(old[['Mach','alpha']].to_numpy(float),ordered[['Mach','alpha']].to_numpy(float),rtol=0,atol=1e-8):
            raise RuntimeError(f'{chart}: saved training predictions refer to other coordinates')
        diff=float(np.max(np.abs(old[['cr_pred','ci_pred']].to_numpy(float)-rt_pred)))
        if not np.isfinite(diff) or diff>3e-6:
            raise RuntimeError(f'{chart}: model does not reproduce saved anchor predictions: max difference {diff}')
        reproduction[chart]=diff

        # Evaluate ONLY within each chart's original domain. Do not invent a routing policy.
        eps=1e-10
        domain=(available.Mach.between(float(conf['mach_min'])-eps,float(conf['mach_max'])+eps) &
                available.alpha.between(float(conf['alpha_min'])-eps,float(conf['alpha_max'])+eps))
        subset=available.loc[domain].copy()
        if subset.empty:
            perchart[chart]={'n':0};print(f'[CHART] {chart} no covered REF2000 nonanchor targets',flush=True)
            del model,cp
            continue
        vals=get_spectrum(model,subset,device)
        subset['cr_pred']=vals[:,0];subset['ci_pred']=vals[:,1]
        subset['cr_abs_error']=np.abs(subset.cr_pred-subset.cr)
        subset['ci_abs_error']=np.abs(subset.ci_pred-subset.ci)
        subset['spectral_error']=np.hypot(subset.cr_pred-subset.cr,subset.ci_pred-subset.ci)
        subset['omega_i_abs_error']=np.abs(subset.alpha*(subset.ci_pred-subset.ci))
        if not np.isfinite(subset[['cr_pred','ci_pred','spectral_error']].to_numpy(float)).all():
            raise RuntimeError(f'{chart} nonfinite spectral predictions')
        subset['chart']=chart
        subset['model_checkpoint_sha256']=checkpoint_hashes[chart]
        predictions.append(subset)
        perchart[chart]=stats(subset)
        print(f'[CHART] {chart}: n={len(subset)} mean={subset.spectral_error.mean():.6g} p95={subset.spectral_error.quantile(.95):.6g} max={subset.spectral_error.max():.6g} anchor_reproduction_max={diff:.3g}',flush=True)
        del model,cp

    if not predictions:raise RuntimeError('No REF2000 coordinates inside the 12 chart domains')
    allpred=pd.concat(predictions,ignore_index=True)
    count=allpred.groupby('target_id',sort=False).size().rename('n_charts')
    allpred=allpred.merge(count,left_on='target_id',right_index=True,validate='many_to_one')
    unique_covered=set(allpred.target_id.astype(int))
    uncovered=sorted(set(available.target_id.astype(int))-unique_covered)
    overlap=allpred[allpred.n_charts>1]
    seam=[]
    for tid,sub in overlap.groupby('target_id',sort=True):
        z=sub[['cr_pred','ci_pred']].to_numpy(float)
        biggest=0.
        for j in range(len(z)):
            for k in range(j+1,len(z)):
                biggest=max(biggest,float(np.linalg.norm(z[j]-z[k])))
        seam.append({'target_id':int(tid),'Mach':float(sub.Mach.iloc[0]),'alpha':float(sub.alpha.iloc[0]),
                     'n_charts':int(len(sub)),'chart_names':';'.join(sorted(sub.chart)),
                     'max_interchart_spectral_distance':biggest})
    seam_df=pd.DataFrame(seam,columns=['target_id','Mach','alpha','n_charts','chart_names','max_interchart_spectral_distance'])
    summary={
        'version':'N76_PLUS_MODALE_REF2000_SPECTRAL_AUDIT_V1',
        'scientific_status':'READ_ONLY_DIAGNOSTIC_NOT_INDEPENDENT_TEST_OR_MODAL_CERTIFICATE',
        'reference_points':2000,'training_coordinate_exclusions':len(excluded_ids),
        'excluded_target_ids':excluded_ids,
        'nontraining_reference_points':int(len(available)),
        'unique_nontraining_covered_points':len(unique_covered),
        'uncovered_nontraining_target_ids':uncovered,
        'points_with_multiple_chart_predictions':int((count>1).sum()),
        'total_chart_predictions':int(len(allpred)),
        'all_predictions':stats(allpred),
        'by_reference_source':{str(k):stats(v) for k,v in allpred.groupby('source')},
        'per_chart':perchart,
        'anchor_reproduction_max_abs':reproduction,
        'max_interchart_spectral_distance':float(seam_df.max_interchart_spectral_distance.max()) if len(seam_df) else None,
        'trainer_sha256':trainer_sha,'reference_catalog_sha256':sha(bankpath),
        'checkpoint_sha256':checkpoint_hashes,'training_csv_sha256':dataset_hashes,
        'limitations':[
            'Exact chart training coordinates are excluded, regardless of global-master train/validation/test labels.',
            'All predictions from overlapping chart domains are retained separately; no new atlas routing or blending is invented.',
            'This is a REF2000 external diagnostic, not an independent sealed test, and some references were used when designing the campaign.',
            'REF2000 V3-recovered roots remain branch-unconfirmed; graphical discrepancy for ID 69 must not be silently cleared.',
            'The trainer historical test remains unopened; this is a read-only audit of newly trained modal-supervised models.',
            'This audit addresses eigenvalues only; eigenmode errors and spectral/modal numerical certifications need separate audits.'
        ]
    }
    # Output-only, immutable-once-written directory.
    out.mkdir(parents=True,exist_ok=False)
    allpred.to_csv(out/'01_PER_CHART_NONANCHOR_PREDICTIONS.csv',index=False)
    seam_df.sort_values('max_interchart_spectral_distance',ascending=False).to_csv(out/'02_OVERLAP_SEAMS.csv',index=False)
    allpred.sort_values('spectral_error',ascending=False).head(50).to_csv(out/'03_WORST_50_SPECTRAL_PREDICTIONS.csv',index=False)
    (out/'00_SUMMARY.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n')
    print('[DONE]',len(unique_covered),'unique nontraining targets covered,',len(uncovered),'uncovered,',len(seam_df),'overlap targets')
    print('[DONE] All outputs:',out)

if __name__=='__main__':main()

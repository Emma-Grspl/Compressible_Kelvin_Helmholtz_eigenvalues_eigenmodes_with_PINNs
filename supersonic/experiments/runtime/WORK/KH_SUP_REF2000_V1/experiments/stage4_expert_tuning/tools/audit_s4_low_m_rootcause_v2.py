#!/usr/bin/env python3
"""Read-only Stage4 A1/B1 failure analysis.  No training, no oracle router.

REF2000 is a tuning diagnostic, not a sealed test.  The V2 reference branch
status is a local numerical screen, not a global physical certification.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

EXPECTED_STAGE3_SHA = '8c063b25f6f668b46dbffa0e93722e2f84c3f40d7dcf0e8ada6d978a2a8441e4'
TUNED = {'C00': 'S4_A1_C00', 'C01': 'S4_A1_C01', 'C40': 'S4_B1_C40', 'C41': 'S4_B1_C41'}


def check(test, msg):
    if not test:
        raise RuntimeError('[STOP] ' + msg)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as fh:
        for block in iter(lambda: fh.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def scores(df, spans):
    df = df.copy()
    for k in ('cr', 'ci'):
        df[k + '_pct'] = np.abs(df[k + '_pred'] - df[k]) / spans[k] * 100
        check(np.isfinite(df[k + '_pct'].to_numpy()).all(), 'nonfinite ' + k)
    df['both_pass'] = (df['cr_pct'] < 5) & (df['ci_pct'] < 5)
    df['joint_pct'] = df[['cr_pct', 'ci_pct']].max(axis=1)
    return df


def slice_table(old, new):
    # Each row is a chart-point prediction, NOT a stitched atlas prediction.
    columns = ['target_id', 'chart', 'Mach', 'alpha', 'source', 'cr', 'ci',
               'cr_pred', 'ci_pred', 'cr_pct', 'ci_pct', 'joint_pct']
    oldcols = old[['target_id', 'chart', 'cr_pred', 'ci_pred']].rename(
        columns={'cr_pred': 'cr_pred_stage3', 'ci_pred': 'ci_pred_stage3'})
    sub = new.loc[new['Mach'].between(0.999999, 1.125001) &
                  new['chart'].isin(['C00', 'C01']), columns].merge(
                      oldcols, on=['target_id', 'chart'], validate='one_to_one')
    sub = sub.sort_values(['chart', 'Mach', 'alpha']).copy()
    for comp in ('cr', 'ci'):
        sub[comp + '_slope_ref'] = np.nan
        sub[comp + '_slope_s4'] = np.nan
        for (_, _), ix in sub.groupby(['chart', 'Mach'], sort=False).groups.items():
            sample = sub.loc[ix].sort_values('alpha')
            x = sample['alpha'].to_numpy(float)
            if len(sample) < 2:
                continue
            check(np.all(np.diff(x) > 0), 'Nonmonotonic alpha within chart/Mach slice')
            sub.loc[sample.index, comp + '_slope_ref'] = np.gradient(
                sample[comp].to_numpy(float), x, edge_order=1)
            sub.loc[sample.index, comp + '_slope_s4'] = np.gradient(
                sample[comp + '_pred'].to_numpy(float), x, edge_order=1)
    return sub


def nearest_rows(new, hard_ids, payload):
    rows = []
    for chart in sorted(new.chart.unique()):
        if chart in TUNED:
            stem = TUNED[chart]
            dataset = payload / 'datasets' / f'{stem}_anchors.csv'
            config = payload / 'configs' / f'{stem}.json'
        else:
            dataset = payload / 'reference_datasets' / f'{chart}_anchors.csv'
            config = payload / 'reference_configs' / f'{chart}.json'
        check(dataset.is_file() and config.is_file(), 'Missing local chart dataset/config ' + chart)
        anchors = pd.read_csv(dataset)
        conf = json.loads(config.read_text())
        check({'Mach','alpha','cr','ci'}.issubset(anchors.columns), 'Anchor schema '+chart)
        dm = float(conf['mach_max']) - float(conf['mach_min'])
        da = float(conf['alpha_max']) - float(conf['alpha_min'])
        check(dm > 0 and da > 0, 'Chart domain width zero ' + chart)
        an = anchors[['Mach', 'alpha', 'cr', 'ci']].to_numpy(float)
        check(np.isfinite(an).all() and len(an) > 0, 'Bad anchor data '+chart)
        local = new[(new.chart == chart) & (new.target_id.isin(hard_ids))]
        for r in local.itertuples(index=False):
            dist = np.hypot((an[:,0] - r.Mach)/dm, (an[:,1] - r.alpha)/da)
            order = np.argsort(dist)
            nearest = an[order[0]]
            rows.append({
                'target_id':int(r.target_id), 'chart':chart, 'Mach':float(r.Mach),
                'alpha':float(r.alpha), 'source':str(r.source),
                'reference_cr':float(r.cr), 'reference_ci':float(r.ci),
                'prediction_cr':float(r.cr_pred), 'prediction_ci':float(r.ci_pred),
                'cr_pct':float(r.cr_pct), 'ci_pct':float(r.ci_pct),
                'joint_pct':float(r.joint_pct),
                'local_anchor_count':len(an),
                'nearest_anchor_Mach':float(nearest[0]),
                'nearest_anchor_alpha':float(nearest[1]),
                'nearest_anchor_cr':float(nearest[2]),
                'nearest_anchor_ci':float(nearest[3]),
                'nearest_delta_Mach':float(r.Mach-nearest[0]),
                'nearest_delta_alpha':float(r.alpha-nearest[1]),
                'nearest_distance_normalized_by_chart_width':float(dist[order[0]]),
                'second_nearest_distance_normalized_by_chart_width':float(dist[order[1]]) if len(order)>1 else float('nan')
            })
    return pd.DataFrame(rows)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--experiment',required=True,type=Path)
    ap.add_argument('--frozen3',required=True,type=Path)
    ap.add_argument('--out',required=True,type=Path)
    args=ap.parse_args()
    exp=args.experiment.resolve();frozen=args.frozen3.resolve();out=args.out.resolve()
    check(out != exp and out not in exp.parents and exp in out.parents, 'Output must be inside the Stage4 experiment, not at its root')
    check(out != frozen and frozen not in out.parents, 'Never write into frozen Stage3')
    check(not out.exists(), 'Output directory already exists: '+str(out))
    check(out.parent.is_dir(), 'Create destination parent first')

    marker=json.loads((frozen/'FROZEN_OK.json').read_text())
    check(marker.get('complete') is True and marker.get('manifest_sha256') == EXPECTED_STAGE3_SHA,
          'Frozen Stage3 identity mismatch')
    aud=exp/'audits/ref2000_AB_v1'
    post=exp/'audits/ref2000_AB_postmortem_v1'
    original_file=aud/'stage3_baseline_ALL_CHART_PREDICTIONS.csv'
    combined_file=aud/'S4_AB_combined_ALL_CHART_PREDICTIONS.csv'
    old=pd.read_csv(original_file);new=pd.read_csv(combined_file)
    info=json.loads((aud/'00_SUMMARY.json').read_text())
    prior=json.loads((post/'00_SUMMARY.json').read_text())
    payload=exp/'payload'
    manifest=json.loads((payload/'STAGE4_INPUT_MANIFEST.json').read_text())
    check(manifest['frozen_stage3_manifest_sha256'] == EXPECTED_STAGE3_SHA and manifest['n_anchors']==99,
          'Wrong Stage4 input manifest')
    check(info['stage3_frozen_manifest_sha256']==EXPECTED_STAGE3_SHA, 'Audit provenance changed')
    # Verify SHA256 against the immutable Stage3 CSV, not its pandas re-export.
    stage3_source_file = frozen / 'experiment/audits/ref2000_coverage14_v1/01_ALL_14_CHART_PREDICTIONS.csv'
    check(stage3_source_file.is_file(), 'Immutable Stage3 source CSV missing')

    source_digest = sha(stage3_source_file)
    check(info['stage3_prediction_csv_sha256'] == source_digest,
          'Immutable Stage3 source SHA256 mismatch')

    # Independently ensure the exported baseline contains identical data.
    immutable_stage3 = pd.read_csv(stage3_source_file)
    keys = ['target_id', 'chart']

    check(len(immutable_stage3) == len(old) == 3369,
          'Stage3 source/export row counts differ')

    check(not immutable_stage3.duplicated(keys).any()
          and not old.duplicated(keys).any(),
          'Duplicate Stage3 chart/target keys')

    source_rows = immutable_stage3.set_index(keys).sort_index()
    export_rows = old.set_index(keys).sort_index()

    check(source_rows.index.equals(export_rows.index),
          'Stage3 source/export keys differ')

    deltas = {}

    for field in ('Mach', 'alpha', 'cr', 'ci', 'cr_pred', 'ci_pred'):
        a = source_rows[field].to_numpy(float)
        b = export_rows[field].to_numpy(float)

        check(np.isfinite(a).all() and np.isfinite(b).all(),
              'Nonfinite values in ' + field)

        delta = float(np.max(np.abs(a - b)))
        deltas[field] = delta

        check(delta <= 5e-12,
              'Stage3 numerical mismatch in ' + field
              + ': delta=' + str(delta))

    check(source_rows['source'].equals(export_rows['source']),
          'Reference provenance changed during CSV export')

    print('[STAGE3 SOURCE SHA256 PASS]', source_digest, flush=True)
    print('[STAGE3 RE-EXPORT CONSISTENCY PASS]',
          len(old), 'predictions; deltas:', deltas, flush=True)
    check(len(old)==len(new)==3369 and old.target_id.nunique()==new.target_id.nunique()==1989,
          'Unexpected prediction counts')
    keys=['target_id','chart']
    check(not old.duplicated(keys).any() and not new.duplicated(keys).any(), 'Repeated point+chart')
    a=old.set_index(keys).sort_index();b=new.set_index(keys).sort_index()
    check(a.index.equals(b.index), 'Chart/REF2000 point pairing changed')
    for k in ('Mach','alpha','cr','ci'):
        check(np.allclose(a[k],b[k],atol=1e-12,rtol=0), 'Reference changed '+k)
    check(a.source.equals(b.source), 'REF2000 provenance changed')
    for chart in set(old.chart)-set(TUNED):
        x=a.xs(chart,level='chart')[['cr_pred','ci_pred']]
        y=b.xs(chart,level='chart')[['cr_pred','ci_pred']]
        check(np.allclose(x,y,atol=1e-12,rtol=0), 'Untuned chart changed '+chart)
    spans={k:float(info['normalization_ranges'][k]) for k in ('cr','ci')}
    old=scores(old,spans);new=scores(new,spans)
    old_pass=old.groupby('target_id').both_pass.any()
    new_pass=new.groupby('target_id').both_pass.any()
    oldhard=set(old_pass.index[~old_pass]);newhard=set(new_pass.index[~new_pass])
    resolved=oldhard-newhard;regressed=newhard-oldhard;persisting=newhard&oldhard
    check((len(oldhard),len(newhard),len(resolved),len(regressed),len(persisting))==(114,56,72,14,42),
          'Hard point transitions differ from archived postmortem')
    check(prior['remaining_branch_uncertain']==11, 'Postmortem branch-uncertain count mismatch')

    oldbest=old.sort_values(['joint_pct','chart']).drop_duplicates('target_id').set_index('target_id')
    newbest=new.sort_values(['joint_pct','chart']).drop_duplicates('target_id').set_index('target_id')
    rows=[]
    for tid in sorted(newhard):
        x=newbest.loc[tid];y=oldbest.loc[tid]
        rows.append({'target_id':int(tid),'Mach':float(x.Mach),'alpha':float(x.alpha),
                    'source':str(x.source),'source_V3_uncertain':bool('V3' in str(x.source).upper()),
                    'transition':'REGRESSION' if tid in regressed else 'PERSISTING',
                    'best_chart_oracle_DIAGNOSTIC_ONLY':str(x.chart),
                    'cr_ref':float(x.cr),'ci_ref':float(x.ci),
                    'cr_pred':float(x.cr_pred),'ci_pred':float(x.ci_pred),
                    'cr_pct':float(x.cr_pct),'ci_pct':float(x.ci_pct),
                    'joint_pct':float(x.joint_pct),
                    'old_best_joint_pct':float(y.joint_pct)})
    failures=pd.DataFrame(rows).sort_values(['Mach','alpha'])
    check(int(failures.source_V3_uncertain.sum())==11, 'Unexpected V3 provenance')

    chart=[]
    for chart_id in sorted(new.chart.unique()):
        x=old[old.chart==chart_id];y=new[new.chart==chart_id]
        chart.append({'chart':chart_id,'n':len(y),
                      'cr_fail_old':int((x.cr_pct>=5).sum()),'cr_fail_new':int((y.cr_pct>=5).sum()),
                      'ci_fail_old':int((x.ci_pct>=5).sum()),'ci_fail_new':int((y.ci_pct>=5).sum()),
                      'cr_max_pct_old':float(x.cr_pct.max()),'cr_max_pct_new':float(y.cr_pct.max()),
                      'ci_max_pct_old':float(x.ci_pct.max()),'ci_max_pct_new':float(y.ci_pct.max()),
                      'hard_targets_covered_new':len(set(y.target_id)&newhard)})
    per_chart=pd.DataFrame(chart)
    slices=slice_table(old,new)
    closest=nearest_rows(new,newhard,payload)
    check(len(closest)>0 and set(closest.target_id)==newhard, 'Nearest anchor coverage wrong')
    low_m1p1=slices[np.isclose(slices.Mach,1.1,atol=1e-9)&(slices.alpha <= 0.115)]
    check(len(low_m1p1)>0, 'M=1.1 REF2000 slice unavailable')

    summary={'version':'KH_SUP_STAGE4_LOW_M_ROOTCAUSE_V1',
             'source_frozen_sha256':EXPECTED_STAGE3_SHA,
             'source_stage3_predictions_sha256':sha(original_file),
             'source_combined_predictions_sha256':sha(combined_file),
             'baseline_hard':114,'combined_hard':56,
             'old_hard_resolved':72,'new_regressions':14,'persistent':42,
             'remaining_V3_not_globally_confirmed':11,
             'hard_by_mach':{str(k):int(v) for k,v in failures.groupby('Mach').size().items()},
             'hard_high_M':int((failures.Mach>=1.85).sum()),
             'remaining_other_numeric_reference_not_globally_certified':45,
             'no_training_modification':True,'no_oracle_routing':True,
             'note':'REF2000 used to target these diagnostics; not an independent holdout. Nearest anchor distance is dimensionless scaled by each chart width, not proof of causality.'}
    check(summary['hard_high_M']==0, 'Unexpected high-M irreducible failure')

    tmp=Path(tempfile.mkdtemp(prefix='.'+out.name+'_TMP_',dir=out.parent))
    try:
        (tmp/'00_SUMMARY.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n')
        failures.to_csv(tmp/'01_REMAINING_HARD_LOW_M.csv',index=False)
        failures[failures.transition=='REGRESSION'].to_csv(tmp/'02_NEW_REGRESSIONS.csv',index=False)
        per_chart.to_csv(tmp/'03_ALL_CHART_FAILURES.csv',index=False)
        slices.to_csv(tmp/'04_LOW_M_SLICE_SLOPES.csv',index=False)
        closest.to_csv(tmp/'05_NEAREST_LOCAL_TRAINING_ANCHORS.csv',index=False)
        low_m1p1.to_csv(tmp/'06_MACH_1P1_SHARP_REGION.csv',index=False)
        # Optional visual diagnostics, with no dependency on them for scientific PASS.
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            for Mach in (1.0,1.025,1.05,1.075,1.1,1.125):
                sample=slices[np.isclose(slices.Mach,Mach,atol=1e-9)]
                if sample.empty:
                    continue
                fig,ax=plt.subplots(figsize=(9,5))
                refline=sample.sort_values('alpha').drop_duplicates('target_id')
                ax.plot(refline.alpha,refline.ci,'k.-',label='REF2000 candidate ci',lw=1.5)
                for ch in ('C00','C01'):
                    ss=sample[sample.chart==ch].sort_values('alpha')
                    if not ss.empty:
                        ax.plot(ss.alpha,ss.ci_pred,'o-',label=ch+' S4-A1',ms=2)
                ax.set_xlabel(r'$\alpha$');ax.set_ylabel(r'$c_i$')
                ax.set_title(f'Low Mach spectral branch diagnostic — M={Mach:.3f}')
                ax.legend(loc='best');ax.grid(True,alpha=.2);fig.tight_layout()
                fig.savefig(tmp/f'plot_ci_Mach_{Mach:.3f}.png',dpi=155)
                plt.close(fig)
        except ImportError:
            (tmp/'PLOTS_NOT_GENERATED.txt').write_text('matplotlib not installed; tabular audit completed.\n')
        os.rename(tmp,out)
    except Exception:
        print('[PARTIAL OUTPUT] '+str(tmp),flush=True)
        raise
    print('========== TRANSITIONS ==========')
    print('72 corrected, 14 new regressions, 42 persistent, 56 hard left (11 V3), all low Mach')
    print('\n========== FAILURES BY CHART (INCLUDING OVERLAPS) ==========')
    print(per_chart[['chart','cr_fail_new','ci_fail_new','cr_max_pct_new','ci_max_pct_new']].to_string(index=False))
    print('\n========== M=1.100 LOW-ALPHA SPECTRUM ==========')
    cols=['target_id','chart','alpha','cr','cr_pred','ci','ci_pred','ci_pred_stage3',
          'ci_pct','ci_slope_ref','ci_slope_s4']
    print(low_m1p1[cols].sort_values(['alpha','chart']).head(45).to_string(index=False,float_format=lambda x:f'{x:.6g}'))
    print('\n========== NEAREST LOCAL TRAINING ANCHORS FOR TARGET 195 ==========')
    selection=closest[closest.target_id==195]
    print(selection.to_string(index=False,float_format=lambda x:f'{x:.6g}'))
    print('\n[PASS] Stage4 low-M diagnostic is saved (no model changes): '+str(out))

if __name__=='__main__':
    main()

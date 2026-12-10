#!/usr/bin/env python3
"""Strict A/B metric comparison: same chart/point, frozen baseline vs modal experiment.

Does not select experts based on ground truth or open any sealed trainer test.
"""
from __future__ import annotations
import argparse,csv,json
from pathlib import Path
import numpy as np

def readj(p):return json.loads(Path(p).read_text())
def rows(p):
    with Path(p).open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def pair_key(row):return (row['chart'],round(float(row['Mach']),9),round(float(row['alpha']),9))

def compare(a,b,cols):
    ra=rows(a);rb=rows(b)
    left={pair_key(r):r for r in ra};right={pair_key(r):r for r in rb}
    if len(left)!=len(ra) or len(right)!=len(rb) or left.keys()!=right.keys():
        raise RuntimeError('A/B pointwise coordinates differ: '+str(a)+' '+str(b))
    out={}
    for c in cols:
        old=np.asarray([float(left[k][c]) for k in sorted(left)],float)
        new=np.asarray([float(right[k][c]) for k in sorted(left)],float)
        if not np.isfinite(old).all() or not np.isfinite(new).all():
            raise RuntimeError('Nonfinite metric '+c)
        out[c]={'n':len(old),'baseline_mean':float(old.mean()),
                'plus_modale_mean':float(new.mean()),
                'absolute_mean_reduction':float(old.mean()-new.mean()),
                'relative_mean_reduction_percent':float(100*(old.mean()-new.mean())/max(abs(old.mean()),1e-14)),
                'baseline_max':float(old.max()),'plus_modale_max':float(new.max()),
                'improved_point_fraction':float(np.mean(new<old))}
    return out

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--baseline',type=Path,required=True)
    ap.add_argument('--plus',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    b=args.baseline.resolve();p=args.plus.resolve();out=args.out.resolve()
    if out.exists():raise RuntimeError('Immutable comparison already exists')
    modal_base=b/'campaign/atlas_n76_baseline_modal_audit_v1/results'
    modal_plus=p/'audits/modal_n76'
    old=readj(modal_base/'00_SUMMARY.json');new=readj(modal_plus/'00_SUMMARY.json')
    if (old['chart_uses'],old['unique_anchors'])!=(152,76) or (new['chart_uses'],new['unique_anchors'])!=(152,76):
        raise RuntimeError('Modal audit not complete in both A/B experiments')
    modal=compare(modal_base/'01_ALL_CHART_ANCHOR_MODAL_METRICS.csv',modal_plus/'01_ALL_CHART_ANCHOR_MODAL_METRICS.csv',
        ('pressure_rel_l2_aligned_core20','pressure_rel_l2_aligned_core40','pressure_rel_l2_aligned_support40',
         'kappa_nrmse_core40','q_nrmse_core40','logamp_rmse_support40',
         'cr_abs_error','ci_abs_error'))
    src1=b/'campaign/atlas_n76_ref2000_spectral_audit_v1/results'
    src2=p/'audits/ref2000_spectral'
    m1=readj(src1/'00_SUMMARY.json');m2=readj(src2/'00_SUMMARY.json')
    for field in ('reference_points','training_coordinate_exclusions','nontraining_reference_points',
                  'unique_nontraining_covered_points','uncovered_nontraining_target_ids','points_with_multiple_chart_predictions'):
        if m1[field]!=m2[field]:raise RuntimeError('REF2000 evaluation coverage changed: '+field)
    spec=compare(src1/'01_PER_CHART_NONANCHOR_PREDICTIONS.csv',src2/'01_PER_CHART_NONANCHOR_PREDICTIONS.csv',
        ('cr_abs_error','ci_abs_error','spectral_error','omega_i_abs_error'))
    # Use one immutable component-wise normalization on the identical 2000
    # reference points. These are per-chart diagnostics, not a routed atlas score.
    frozen_ref=rows(b/'campaign/ref2000_branch_audit_v1/results/01_ALL_2000_NUMERIC_CANDIDATES.csv')
    if len(frozen_ref)!=2000:raise RuntimeError('Unexpected reference grid length')
    scale={k:float(np.ptp([float(r[k]) for r in frozen_ref])) for k in ('cr','ci')}
    if min(scale.values())<=0:raise RuntimeError('Nonpositive REF2000 component span')
    normalized={}
    for name,component in (('cr_abs_error','cr'),('ci_abs_error','ci')):
        v=spec[name]
        for source,tag in (('baseline','baseline'),('plus_modale','plus_modale')):
            normalized[tag+'_'+component]={'mean_percent':100*v[source+'_mean']/scale[component],
                                          'max_percent':100*v[source+'_max']/scale[component],
                                          'mean_lt_2percent':100*v[source+'_mean']/scale[component]<2.,
                                          'max_lt_5percent':100*v[source+'_max']/scale[component]<5.}
    result={'version':'N76_A_B_SPECTRAL_VS_SPECTRAL_PLUS_MODAL_V1','component_scales_ref2000':scale,
            'normalized_spectral_per_chart_prediction_diagnostic':normalized,
            'scientific_comparison':'Paired 12-chart A/B; identical N76 anchors and REF2000 non-anchor coverage',
            'modal_in_sample':modal,'ref2000_diagnostic':spec,
            'test_status':'Historical independent test still sealed',
            'caveats':['Modal comparison on 76 supervised coordinates, not out-of-sample',
                       'REF2000 evaluation informed domain design, not sealed independent test',
                       'No reference-based chart selection or blending used']}
    out.mkdir(parents=True,exist_ok=False)
    (out/'AB_METRICS.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    print('[AB DONE] modal pressure L2 core40 baseline/plus:',
          modal['pressure_rel_l2_aligned_core40']['baseline_mean'],
          modal['pressure_rel_l2_aligned_core40']['plus_modale_mean'])
    print('[AB DONE] REF2000 spectral error baseline/plus:',
          spec['spectral_error']['baseline_mean'],
          spec['spectral_error']['plus_modale_mean'])

if __name__=='__main__':main()

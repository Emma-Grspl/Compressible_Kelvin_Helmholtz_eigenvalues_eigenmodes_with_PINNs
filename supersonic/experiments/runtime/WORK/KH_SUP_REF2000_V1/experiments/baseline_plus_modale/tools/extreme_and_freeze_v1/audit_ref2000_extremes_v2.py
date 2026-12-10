#!/usr/bin/env python3
"""Read-only, paired REF2000 spectral extreme-error diagnosis for N76 baseline vs baseline_plus_modale.

Only writes a new --out directory with CSV/JSON/Markdown diagnostics; never alters models,
configs, the original audits or the frozen baseline. Standard library only.
"""
from __future__ import annotations
import argparse, csv, json, math, statistics, hashlib
from pathlib import Path
from collections import defaultdict, Counter

CHARTS=('C00','C01','C02','C10','C11','C12','C20','C21','C22','C30','C31','C32')
FIELDS=('cr','ci')

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def loadj(p):return json.loads(Path(p).read_text())
def readcsv(p):
    with Path(p).open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def require(c,m):
    if not c:raise RuntimeError(m)
def num(row,key):
    v=float(row[key]); require(math.isfinite(v),f'Nonfinite {key} in {row}');return v

def pct_quantile(v,q):
    a=sorted(v)
    if not a:return None
    x=(len(a)-1)*q;lo=int(x);hi=min(len(a)-1,lo+1);return a[lo]*(hi-x)+a[hi]*(x-lo)

def prepare(base,plus):
    base=Path(base).resolve();plus=Path(plus).resolve()
    require((base/'FROZEN_OK.json').is_file(),'Baseline not frozen')
    frozen=loadj(base/'FROZEN_OK.json')
    require(frozen.get('complete') is True,'Baseline freeze incomplete')
    bm=base/'campaign/atlas_n76_ref2000_spectral_audit_v1/results'
    pm=plus/'audits/ref2000_spectral'
    comp=plus/'audits/comparison/AB_METRICS.json'
    ref_file=base/'campaign/ref2000_branch_audit_v1/results/01_ALL_2000_NUMERIC_CANDIDATES.csv'
    a_file=bm/'01_PER_CHART_NONANCHOR_PREDICTIONS.csv'
    b_file=pm/'01_PER_CHART_NONANCHOR_PREDICTIONS.csv'
    for p in (a_file,b_file,comp,ref_file,bm/'00_SUMMARY.json',pm/'00_SUMMARY.json'):
        require(p.is_file(),f'Missing input {p}')
    old=readcsv(a_file);new=readcsv(b_file);ref=readcsv(ref_file)
    require(len(ref)==2000,'REF2000 not exactly 2000 rows')
    require(len(old)==len(new)==3022,'Expected 3022 paired per-chart predictions')
    refidx={int(r['target_id']):r for r in ref}
    require(set(refidx)==set(range(2000)),'REF2000 IDs duplicate/missing')
    ranges={c:max(num(r,c) for r in ref)-min(num(r,c) for r in ref) for c in FIELDS}
    require(all(v>0 for v in ranges.values()),'Reference range nonpositive')
    ab=loadj(comp)
    for c in FIELDS:
        require(math.isclose(ranges[c],float(ab['component_scales_ref2000'][c]),abs_tol=1e-10,rel_tol=1e-10),f'{c} reference span differs from existing comparison')
    baseline_summary=loadj(bm/'00_SUMMARY.json');plus_summary=loadj(pm/'00_SUMMARY.json')
    for s in (baseline_summary,plus_summary):
        require(s['reference_points']==2000 and s['total_chart_predictions']==3022 and s['unique_nontraining_covered_points']==1794 and len(s['uncovered_nontraining_target_ids'])==195,'REF2000 coverage changed')
    def keyed(records):
        idx={}
        for r in records:
            chart=r['chart'];tid=int(r['target_id']);k=(tid,chart)
            require(chart in CHARTS and k not in idx,'Unknown chart/duplicate target')
            rr=refidx[tid]
            for f in ('Mach','alpha','cr','ci'):
                require(math.isclose(num(r,f),num(rr,f),rel_tol=0.,abs_tol=2e-9),f'REF mismatch {k} {f}')
            idx[k]=r
        return idx
    a=keyed(old);b=keyed(new)
    require(a.keys()==b.keys(),'Paired charts/targets not identical')
    require(len({k[0] for k in a})==1794,'Unexpected unique target count')
    inputs={};cfg={}
    for ch in CHARTS:
        p=plus/'payload/datasets'/f'{ch}_anchors.csv'
        c=plus/'payload/configs'/f'{ch}.json'
        require(p.is_file() and c.is_file(),f'Chart input missing: {ch}')
        pts=[(num(r,'Mach'),num(r,'alpha')) for r in readcsv(p)]
        cfg[ch]=loadj(c)
        require(pts,'Empty training anchor file '+ch)
        inputs[ch]=pts
    allrows=[]; grouped=defaultdict(list)
    for tid,ch in sorted(b):
        u=b[tid,ch];v=a[tid,ch];m=num(u,'Mach');alpha=num(u,'alpha')
        for f in ('Mach','alpha'):
            require(abs(num(u,f)-num(v,f))<=1e-9,f'Paired coordinate mismatch: {tid},{ch}')
        c=cfg[ch];wm=float(c['mach_max'])-float(c['mach_min']);wa=float(c['alpha_max'])-float(c['alpha_min'])
        require(wm>0 and wa>0,'Invalid chart dimensions '+ch)
        nearest=min(inputs[ch],key=lambda p:((p[0]-m)/wm)**2+((p[1]-alpha)/wa)**2)
        r={
          'target_id':tid,'chart':ch,'Mach':m,'alpha':alpha,
          'reference_source':u.get('source',''),
          'reference_branch_review_flag':bool('v3' in str(u.get('source','')).lower() or 'recover' in str(u.get('source','')).lower()),
          'n_charts':int(u['n_charts']),
          'closest_anchor_Mach':nearest[0], 'closest_anchor_alpha':nearest[1],
          'distance_to_nearest_chart_anchor_normalized':math.hypot((nearest[0]-m)/wm,(nearest[1]-alpha)/wa),
          'distance_to_nearest_chart_anchor_raw':math.hypot(nearest[0]-m,nearest[1]-alpha),
        }
        for f in FIELDS:
            rv=num(u,f);pv=num(u,f+'_pred');pa=num(v,f+'_pred')
            abs_e=abs(pv-rv);base_e=abs(pa-rv);rg=ranges[f]
            # Rounded CSV predictions can differ from full-precision stored errors.
            # This tolerance checks serialization, not spectral acceptance.
            require(abs(abs_e-num(u,f+'_abs_error'))<=5e-8,f'Recorded {f} error mismatch: {tid},{ch}')
            r.update({
                f+'_ref':rv, f+'_pred':pv, f+'_pred_baseline':pa,
                f+'_abs_error':abs_e,f+'_abs_error_baseline':base_e,
                f+'_span_norm_percent':100*abs_e/rg,
                f+'_span_norm_percent_baseline':100*base_e/rg,
                f+'_local_relative_percent':(100*abs_e/abs(rv) if abs(rv)>1e-12 else None),
                f+'_relative_floored_percent':100*abs_e/max(abs(rv),.01*rg),
                f+'_near_zero_1pct_range':abs(rv)<=.01*rg,
                f+'_near_zero_abs_1e_minus_3':abs(rv)<=1e-3,
                f+'_fails_5pct_span':abs_e>=.05*rg,
            })
        r['omega_i_abs_error']=alpha*r['ci_abs_error']
        r['spectral_euclidean_error']=math.hypot(r['cr_abs_error'],r['ci_abs_error'])
        allrows.append(r);grouped[tid].append(r)
    for r in allrows:
        siblings=grouped[r['target_id']]
        r['overlap_best_cr_percent_diagnostic_only']=min(t['cr_span_norm_percent'] for t in siblings)
        r['overlap_best_ci_percent_diagnostic_only']=min(t['ci_span_norm_percent'] for t in siblings)
        r['overlap_min_spectral_euclidean_diagnostic_only']=min(t['spectral_euclidean_error'] for t in siblings)
        r['overlap_chart_list']=';'.join(sorted(t['chart'] for t in siblings))
        r['overlap_spectral_prediction_spread']=max((math.hypot(x['cr_pred']-y['cr_pred'],x['ci_pred']-y['ci_pred']) for x in siblings for y in siblings),default=0.)
        r['other_chart_under_5pct_both_diagnostic_only']=any(t is not r and t['cr_span_norm_percent']<5 and t['ci_span_norm_percent']<5 for t in siblings)
    bycomp={}
    for f in FIELDS:
        vals=sorted(allrows,key=lambda r:r[f+'_span_norm_percent'],reverse=True)
        bad=[r for r in vals if r[f+'_fails_5pct_span']]
        unique={r['target_id'] for r in bad}
        maxr=vals[0]
        expected=ab['ref2000_diagnostic'][f+'_abs_error']
        require(math.isclose(maxr[f+'_abs_error'],float(expected['plus_modale_max']),rel_tol=1e-8,abs_tol=2e-9),f'AB max inconsistent: {f}')
        require(math.isclose(statistics.mean(r[f+'_abs_error'] for r in allrows),float(expected['plus_modale_mean']),rel_tol=1e-8,abs_tol=2e-9),f'AB mean inconsistent: {f}')
        bycomp[f]={
           'global_reference_span':ranges[f],
           'max':{k:maxr[k] for k in ('target_id','chart','Mach','alpha','reference_source','reference_branch_review_flag','n_charts',f+'_ref',f+'_pred',f+'_abs_error',f+'_span_norm_percent',f+'_local_relative_percent',f+'_near_zero_1pct_range','distance_to_nearest_chart_anchor_normalized','overlap_chart_list','overlap_best_'+f+'_percent_diagnostic_only')},
           'mean_normalized_percent':statistics.mean(r[f+'_span_norm_percent'] for r in allrows),
           'p95_normalized_percent':pct_quantile([r[f+'_span_norm_percent'] for r in allrows],.95),
           'over_threshold_5pct_n_chart_predictions':len(bad),
           'over_threshold_5pct_n_unique_targets':len(unique),
           'over_threshold_ref_near_zero_1pct_span_n_chart_predictions':sum(r[f+'_near_zero_1pct_range'] for r in bad),
           'over_threshold_ref_near_zero_abs_1e_minus_3_n_chart_predictions':sum(r[f+'_near_zero_abs_1e_minus_3'] for r in bad),
           'over_threshold_v3_or_recovered_n_chart_predictions':sum(r['reference_branch_review_flag'] for r in bad),
           'over_threshold_multiple_charts_n':sum(r['n_charts']>1 for r in bad),
           'over_threshold_other_chart_under_both_limits_n_diagnostic_only':sum(r['other_chart_under_5pct_both_diagnostic_only'] for r in bad),
           'over_threshold_nearest_anchor_distance_mean':statistics.mean(r['distance_to_nearest_chart_anchor_normalized'] for r in bad) if bad else None,
        }
    report={
      'version':'N76_PLUS_MODALE_REF2000_EXTREME_ERROR_AUDIT_V1',
      'status':'READ_ONLY_DIAGNOSTIC_NO_RETRAINING_NO_BRANCH_CERTIFICATION',
      'dataset':'REF2000 fixed 2000 candidate eigenpairs; 1989 non-anchor coordinates; 1794 covered unique coordinates; 3022 chart predictions',
      'normalization':'componentwise abs error / global fixed 2000-point reference range; NOT per-point relative error; modal pressure L2 is a separate metric',
      'near_zero_flags':'abs(ref)<=1% of global component range and independent abs(ref)<=1e-3; floored relative diagnostic denom=max(abs(ref),1% global span)',
      'source_sha256':{str(x):sha(x) for x in (a_file,b_file,comp,ref_file,bm/'00_SUMMARY.json',pm/'00_SUMMARY.json')},
      'n_predictions':len(allrows),'n_unique_covered':len(grouped),
      'reference_scales':ranges,'components':bycomp,
      'reference_caveats':['REF2000 references are candidate numerical eigenpairs; V3 local recovery does not by itself certify global branch identity.',
        'Any disagreement with digitized Blumen curves must be assessed only where geometrically evaluable; do not reject otherwise numerically strict points.',
        'Oracle best-of-overlap is a DIAGNOSTIC only, NOT a valid atlas routing score.',
        'Shared REF2000 informed domain geometry and is NOT a sealed independent test.',
        'All chart predictions at overlap coordinates counted separately in 3022 predictions.',
        'Near-zero local c values can inflate LOCAL relative error but CANNOT inflate range-normalized 5% thresholds.']}
    return allrows,report

def dumpcsv(path,rr):
    if not rr:return
    cols=list(rr[0])
    with path.open('x',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerows(rr)

def markdown(report):
    lines=['# N76 baseline_plus_modale — REF2000 extremes diagnostic','',
      'Reference: unchanged 2000 points; 3022 per-chart predictions, 1794 unique covered non-anchor points.','',
      '**Important:** the reported 11.06% and 44.73% extrema use **global-range normalized absolute error**, not |delta c|/|c_ref|. Tiny c_ref cannot inflate the reported thresholds.','',
      '| Component | REF2000 range | Max absolute difference | Max range-normalized | Point ID | Chart | M | alpha | reference | predicted | near zero? |','|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---|']
    for c in FIELDS:
        x=report['components'][c]['max'];lines.append(f"| {c} | {report['reference_scales'][c]:.9g} | {x[c+'_abs_error']:.9g} | {x[c+'_span_norm_percent']:.3f}% | {x['target_id']} | {x['chart']} | {x['Mach']:.6g} | {x['alpha']:.6g} | {x[c+'_ref']:.9g} | {x[c+'_pred']:.9g} | {x[c+'_near_zero_1pct_range']} |")
    lines+=['','## Number of failures (per-chart predictions; not unique targets)','',
      '| Component | >5% (predictions) | Unique targets | Near-zero refs (<=1% span) | Ref source flagged V3/recovered | Other chart <5% both components (diagnostic only) |',
      '|---|---:|---:|---:|---:|---:|']
    for c in FIELDS:
        s=report['components'][c];lines.append(f"| {c} | {s['over_threshold_5pct_n_chart_predictions']} | {s['over_threshold_5pct_n_unique_targets']} | {s['over_threshold_ref_near_zero_1pct_span_n_chart_predictions']} | {s['over_threshold_v3_or_recovered_n_chart_predictions']} | {s['over_threshold_other_chart_under_both_limits_n_diagnostic_only']} |")
    lines+=['','## Interpretation constraints','',
     '- For each max, inspect the absolute c error and the other charts covering that point. A globally normalized error >5% is a substantive absolute difference independently of the local reference magnitude.',
     '- `other_chart_under_5pct_both_diagnostic_only` is an oracle diagnostic, not a proposed routing algorithm.',
     '- This audit does not prove whether a point is on the correct physical branch: targeted strict classical verification is needed for ambiguous references.',
     '- REF2000 is a fixed diagnostic grid, not a sealed independent test. No checkpoints or training configuration were altered.','']
    return '\n'.join(lines)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--baseline',type=Path,required=True)
    ap.add_argument('--plus',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    g=ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--preflight',action='store_true');g.add_argument('--run',action='store_true')
    args=ap.parse_args()
    base=args.baseline.resolve();plus=args.plus.resolve();out=args.out.resolve()
    require(out!=base and base not in out.parents,'Do not write to frozen baseline')
    require(out!=plus/'payload' and (plus/'payload') not in out.parents,'Do not write to payload')
    rows,report=prepare(base,plus)
    print('[PASS] Input/reference/spectral coverage paired; 3022 predictions; max reconciled with AB metrics',flush=True)
    for c in FIELDS:
        x=report['components'][c]['max']
        print(f"[MAX {c}] ID={x['target_id']} {x['chart']} M={x['Mach']:.7g} alpha={x['alpha']:.7g} ref={x[c+'_ref']:.10g} pred={x[c+'_pred']:.10g} abs_err={x[c+'_abs_error']:.10g} range_norm={x[c+'_span_norm_percent']:.4f}% near_zero={x[c+'_near_zero_1pct_range']}",flush=True)
    if args.preflight:
        print('[PREFLIGHT OK] output not created; input files unchanged')
        return
    require(not out.exists(),'Refusing overwrite existing report '+str(out))
    require(plus in out.parents,'Audit output must live inside the new experiment')
    out.mkdir(parents=True,exist_ok=False)
    dumpcsv(out/'01_ALL_3022_DIAGNOSTICS.csv',rows)
    for c in FIELDS:
        ordered=sorted(rows,key=lambda r:r[c+'_span_norm_percent'],reverse=True)
        dumpcsv(out/f'02_TOP_100_{c.upper()}.csv',ordered[:100])
        dumpcsv(out/f'03_ALL_ABOVE_5PCT_{c.upper()}.csv',[r for r in ordered if r[c+'_fails_5pct_span']])
        by_tid={}
        for r in ordered:
            by_tid.setdefault(r['target_id'],r)
        dumpcsv(out/f'04_TOP_100_UNIQUE_TARGETS_{c.upper()}.csv',list(by_tid.values())[:100])
    (out/'00_SUMMARY.json').write_text(json.dumps(report,indent=2,sort_keys=True,ensure_ascii=False)+'\n')
    (out/'README_AUDIT.md').write_text(markdown(report)+'\n')
    print('[AUDIT DONE]',out,flush=True)

if __name__=='__main__':main()

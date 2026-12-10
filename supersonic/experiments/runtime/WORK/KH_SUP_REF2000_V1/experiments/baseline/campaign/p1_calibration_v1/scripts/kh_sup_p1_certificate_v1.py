#!/usr/bin/env python3
"""Conservative P1 historical convergence gate; stdlib only; no solves."""
import argparse,csv,json,math
from pathlib import Path

def f(x):
    try: return float(x)
    except (ValueError,TypeError):return math.nan

def yes(x):return str(x).strip().lower() in ('true','1','yes')

def read_csv(p):
    if not p.is_file():return []
    with p.open(newline='') as src:return list(csv.DictReader(src))

def err_complex(a,b):return abs(complex(f(a.get('cr')),f(a.get('ci')))-complex(f(b.get('cr')),f(b.get('ci'))))

def check(root):
    audit=root/'audit'
    points=read_csv(audit/'audit_points.csv')
    setting=json.loads((audit/'audit_config.json').read_text())
    allowed=[s['id'] for s in setting['spectral_settings']]
    modal_allowed=[s['id'] for s in setting['modal_settings']]
    results=[]
    for point in points:
        i=int(point['task_index'])
        task=audit/'tasks'/f'task_{i:03d}'
        failures=[]
        if not (task/'DONE.json').is_file():
            results.append(dict(task_index=i,Mach=float(point['Mach']),alpha=float(point['alpha']),status='PENDING',failures=['DONE.json missing']))
            continue
        spec=read_csv(task/'spectral_runs.csv');modal=read_csv(task/'modal_runs.csv');errors=read_csv(task/'modal_errors.csv')
        if len(spec)!=8:failures.append(f'spectral rows={len(spec)} != 8')
        if not math.isfinite(f(point.get('reference_residual_norm'))) or f(point.get('reference_residual_norm')) > 1e-8:
            failures.append('historical seed reference residual > 1e-8')
        byid={r.get('audit_setting'):r for r in spec}
        for key in allowed:
            r=byid.get(key)
            if r is None:
                failures.append(f'missing spectral setting {key}');continue
            if not yes(r.get('accepted')):failures.append(f'{key}: accepted=false')
            if not yes(r.get('optimizer_success')):failures.append(f'{key}: optimizer_success=false')
            if not math.isfinite(f(r.get('residual_norm'))) or f(r.get('residual_norm'))>1e-8:failures.append(f'{key}: residual>{1e-8}')
            if f(r.get('ci'))<=0:failures.append(f'{key}: ci<=0')
        comparisons=[('box_L40_vs_L50','strict_L40_y1','box_L50',1e-5),
                     ('nominal_vs_strict','accuracy_nominal','strict_L40_y1',1e-5),
                     ('matching_y0p5','matching_y0p5','strict_L40_y1',1e-5),
                     ('matching_y1p5','matching_y1p5','strict_L40_y1',1e-5)]
        metrics={}
        for label,left,right,limit in comparisons:
            if left in byid and right in byid:
                d=err_complex(byid[left],byid[right]);metrics[label]=d if math.isfinite(d) else None
                if not math.isfinite(d) or d>limit:failures.append(f'{label}={d:g} > {limit:g}')
        if len(modal)!=3:failures.append(f'modal rows={len(modal)} != 3')
        bymodal={r.get('modal_setting'):r for r in modal}
        for key in modal_allowed:
            if key not in bymodal or not yes(bymodal[key].get('modal_success')):failures.append(f'{key}: modal did not complete')
        byerr={r.get('modal_setting'):r for r in errors}
        mr=byerr.get('modal_nominal')
        if mr is None:failures.append('modal nominal convergence metric missing')
        else:
            d=f(mr.get('p_rel_l2_core'));metrics['modal_nominal_p_rel_l2_core']=d if math.isfinite(d) else None
            if not math.isfinite(d) or d>.005:failures.append(f'modal_nominal_p_rel_l2_core={d:g} > .005')
        results.append(dict(task_index=i,Mach=float(point['Mach']),alpha=float(point['alpha']),status=('PASS_HISTORICAL_GATES' if not failures else 'FAIL'),failures=failures,metrics=metrics))
    return results

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',required=True,type=Path);args=ap.parse_args()
    root=args.root.expanduser().resolve()
    result=check(root)
    out=root/'audit'/'P1_CERTIFICATE_SUMMARY.json'
    summary=dict(scope='P1 pilot only; not 2000-point certification',n=len(result),
                 pass_count=sum(r['status']=='PASS_HISTORICAL_GATES' for r in result),
                 failed_count=sum(r['status']=='FAIL' for r in result),
                 pending_count=sum(r['status']=='PENDING' for r in result),
                 points=result)
    out.write_text(json.dumps(summary,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    print('P1 CALIBRATION STATUS:',f"{summary['pass_count']} PASS / {summary['failed_count']} FAIL / {summary['pending_count']} PENDING")
    for r in result:
        print(f"task {r['task_index']}: M={r['Mach']:.3f}, alpha={r['alpha']:.4f}, {r['status']}")
        for e in r['failures']:print('  -',e)
    print('REPORT:',out)
    return 0 if summary['pass_count']==summary['n'] else 1
if __name__=='__main__':raise SystemExit(main())

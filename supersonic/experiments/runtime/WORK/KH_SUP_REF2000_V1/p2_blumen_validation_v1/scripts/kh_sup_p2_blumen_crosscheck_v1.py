#!/usr/bin/env python3
"""Read-only crosscheck of KH supersonic P2 shooting candidates vs Blumen wide CSV isolines.

Physical coordinate X=M is *not* shifted for wide `*_datasets.csv` files.
Only interpolate locally between POSITIVE neighboring isoline levels; keep all
vertical-line intersections to expose multivalued geometry. Not a certificate.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_float(value):
    try:
        f = float(str(value).strip().replace(',', '.'))
        return f if math.isfinite(f) else None
    except (ValueError, TypeError):
        return None


def load_wide(path):
    with path.open('r', encoding='utf-8-sig', newline='') as fh:
        rows = list(csv.reader(fh))
    if len(rows) < 3:
        raise ValueError(f'Not enough rows: {path}')
    labels, axes = rows[0], rows[1]
    kind = 'ci' if path.name.startswith('ci_') else 'cr'
    curves = []
    for col in range(0, min(len(labels), len(axes)) - 1, 2):
        label = labels[col].strip()
        if not label or axes[col].strip().upper() != 'X' or axes[col+1].strip().upper() != 'Y':
            continue
        pairs = []
        for row in rows[2:]:
            if col+1 >= len(row):
                continue
            x, y = parse_float(row[col]), parse_float(row[col+1])
            if x is not None and y is not None:
                # For the wide Blumen datasets X is *already the physical Mach*.
                pairs.append((x, y))
        if len(pairs) < 2:
            continue
        level = parse_float(label)
        quantity = kind if level is not None else 'special'
        curves.append(dict(source=path.name, label=label, quantity=quantity,
                           level=level, points=pairs))
    return curves


def crossings(polyline, mach):
    """Intersections of digitized segments with the vertical line M=mach."""
    out = []
    for (x0,y0), (x1,y1) in zip(polyline, polyline[1:]):
        if abs(x1-x0) <= 1e-14:
            if abs(mach-x0) <= 1e-12:
                out.extend([y0, y1])
            continue
        t = (mach-x0)/(x1-x0)
        if -1e-12 <= t <= 1+1e-12:
            out.append(y0 + min(1.0,max(0.0,t))*(y1-y0))
    result = []
    for y in sorted(out):
        if not result or abs(y-result[-1]) > 1e-9:
            result.append(y)
    return result


def compare_point(point, curves, quantity):
    """Bracket q=cr or ci by two available POSITIVE isolines, never extrapolate.

    Multiple crossings stay explicitly flagged and are not treated as branch proof.
    """
    mach, alpha, val = point['Mach'], point['alpha'], point[quantity]
    positive = sorted({c['level'] for c in curves
                       if c['quantity']==quantity and c['level'] is not None and c['level']>0})
    result = dict(coverage='OUTSIDE_POSITIVE_LEVELS', lower='', upper='',
                  upper_alpha_count=0, lower_alpha_count=0,
                  possible_branches=0, alpha_blumen_est='', delta_alpha='',
                  level_blumen_est='', delta_level='', comment='')
    if not positive or val < positive[0] or val > positive[-1]:
        result['comment'] = 'No extrapolation; zero/special isolines assessed separately'
        return result
    if val in positive:
        lo = hi = val
    else:
        pos = next((i for i,l in enumerate(positive) if l>val), None)
        if pos is None or pos == 0:
            return result
        lo, hi = positive[pos-1], positive[pos]
    for key, level in [('lower',lo),('upper',hi)]:
        result[key] = level
    def at(level):
        coords = []
        for c in curves:
            if c['quantity']==quantity and c['level']==level:
                coords.extend(crossings(c['points'],mach))
        dedup = []
        for v in sorted(coords):
            if not dedup or abs(v-dedup[-1]) > 1e-9:
                dedup.append(v)
        return dedup
    lower,upper = at(lo),at(hi)
    result['lower_alpha_count']=len(lower)
    result['upper_alpha_count']=len(upper)
    if not lower or not upper:
        result['coverage']='NO_MACH_INTERSECTION'
        result['comment']='At least one bracketing isoline has no segment at this M'
        return result
    f = 0.0 if lo==hi else (val-lo)/(hi-lo)
    candidates = []
    for a in lower:
        for b in upper:
            alpha_est = (1-f)*a+f*b
            q_est = None
            if lo==hi:
                q_est=lo
            elif abs(b-a)>1e-13 and min(a,b) <= alpha <= max(a,b):
                q_est=lo+(hi-lo)*(alpha-a)/(b-a)
            candidates.append((abs(alpha-alpha_est),alpha_est,q_est))
    best = min(candidates,key=lambda e:e[0])
    result['possible_branches']=len(candidates)
    result['alpha_blumen_est']=best[1]
    result['delta_alpha']=alpha-best[1]
    result['level_blumen_est']='' if best[2] is None else best[2]
    result['delta_level']='' if best[2] is None else val-best[2]
    if len(candidates)>1:
        result['coverage']='AMBIGUOUS_MULTIPLE_INTERSECTIONS'
        result['comment']='Closest geometric hypothesis shown only; no branch identity inferred'
    else:
        result['coverage']='INTERPOLATED_GEOMETRIC_DIAGNOSTIC'
        result['comment']='Piecewise linear between digitized contours; no certification threshold'
    return result


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def make_plot(curves, points, quantity, out):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib.colors import Normalize
    except ImportError:
        return False
    levels=[c['level'] for c in curves if c['quantity']==quantity and c['level'] is not None and c['level']>0]
    maxval=max(levels) if levels else 1
    cmap=plt.get_cmap('viridis')
    norm=Normalize(vmin=0, vmax=maxval)
    fig,ax=plt.subplots(figsize=(11.0,6.5))
    used_labels=set()
    for c in curves:
        if c['quantity'] == quantity:
            # Preserve digitization order; no sorting by M.
            x=[v[0] for v in c['points']]
            y=[v[1] for v in c['points']]
            lbl=f'{quantity}={c["level"]:g}'
            ax.plot(x,y,color=cmap(norm(c['level'])),linewidth=1.8,
                    label=lbl if lbl not in used_labels else None)
            used_labels.add(lbl)
        elif c['quantity']=='special':
            # Neutral/zero curves plotted as context only, without merging families.
            if c['source'].startswith(quantity+'_'):
                lbl=f'{c["source"]}:{c["label"]}'
                x=[v[0] for v in c['points']]
                y=[v[1] for v in c['points']]
                ax.plot(x,y,color='grey',alpha=0.4,linestyle=':',linewidth=0.9,
                        label=lbl if lbl not in used_labels else None)
                used_labels.add(lbl)
    scatter=ax.scatter([p['Mach'] for p in points], [p['alpha'] for p in points],
                       c=[p[quantity] for p in points],cmap=cmap,norm=norm,
                       s=37,edgecolors='black',linewidths=.4,zorder=8,
                       label='P2 shooting candidates')
    fig.colorbar(scatter,ax=ax,label=f'P2 {quantity} (not certified)')
    ax.set(xlabel='Mach M (physical coordinates)',ylabel=r'$\alpha$',
           title=f'P2 shooting candidates vs digitized Blumen {quantity} isolines')
    ax.grid(alpha=.18)
    ax.legend(loc='best',fontsize=7,ncol=2)
    fig.tight_layout()
    fig.savefig(out,dpi=180)
    plt.close(fig)
    return True


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--blumen',type=Path,required=True)
    parser.add_argument('--p2',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    ci_path=args.blumen/'ci_datasets.csv'
    cr_path=args.blumen/'cr_datasets.csv'
    p2_path=args.p2/'P2_SCOUT_TABLE.csv'
    for p in (ci_path,cr_path,p2_path):
        if not p.is_file():
            raise FileNotFoundError(p)
    curves=load_wide(ci_path)+load_wide(cr_path)
    if not any(c['quantity']=='ci' for c in curves) or not any(c['quantity']=='cr' for c in curves):
        raise RuntimeError('Failed to parse positive c_i and c_r isolines')
    with p2_path.open(newline='',encoding='utf-8-sig') as f:
        raw=list(csv.DictReader(f))
    points=[]
    for i,r in enumerate(raw):
        p={k:parse_float(r.get(k)) for k in ('Mach','alpha','cr','ci')}
        if any(v is None for v in p.values()):
            raise ValueError(f'Incomplete P2 row #{i}: {r}')
        p['status']=r.get('status','')
        points.append(p)
    args.out.mkdir(parents=True,exist_ok=True)
    curve_rows=[]
    for c in curves:
        xs=[p[0] for p in c['points']]
        ys=[p[1] for p in c['points']]
        curve_rows.append(dict(csv=c['source'],label=c['label'],quantity=c['quantity'],
                               level='' if c['level'] is None else c['level'],
                               vertices=len(xs),M_min=min(xs),M_max=max(xs),
                               alpha_min=min(ys),alpha_max=max(ys)))
    write_csv(args.out/'01_CURVES_INVENTORY.csv',curve_rows)
    comparison=[]
    for p in points:
        row=dict(p)
        for quantity in ('ci','cr'):
            diag=compare_point(p,curves,quantity)
            row.update({f'{quantity}_{key}':value for key,value in diag.items()})
        comparison.append(row)
    write_csv(args.out/'02_P2_VS_BLUMEN.csv',comparison)
    pictures={q:make_plot(curves,points,q,args.out/f'03_OVERLAY_{q.upper()}.png') for q in ('ci','cr')}
    counts={q:dict(Counter(r[f'{q}_coverage'] for r in comparison)) for q in ('ci','cr')}
    summary=dict(purpose='Diagnostic geometric only; NO branch or mode certification',
                 source_coordinates='wide *_datasets.csv: X is physical Mach, NEVER add 0.9',
                 source_sha256={str(p):digest(p) for p in (ci_path,cr_path,p2_path)},
                 p2_targets=len(points),digitized_curves=len(curves),
                 isoline_counts=Counter(c['quantity'] for c in curves),
                 coverage=counts,plot_created=pictures,
                 limitations=[
                   'Contour levels are not pointwise true values; interpolation is a geometric estimate.',
                   'Only positive contour levels are bracketed; zero/neutral/supersonic-neutral curves remain separate.',
                   'No extrapolation outside sampled levels or Mach-support.',
                   'Multiple curve intersections retain ambiguity even when one geometric candidate is closest.',
                   'Digitization uncertainty is not quantified here.',
                   'No branch identity, eigenmode, or REF2000 certification.'
                 ])
    (args.out/'00_SUMMARY.json').write_text(json.dumps(summary,indent=2,default=dict,ensure_ascii=False)+'\n',encoding='utf-8')
    print('BLUMEN P2 CROSSCHECK (READ ONLY)')
    print('P2 targets:',len(points),'Blumen curves:',len(curves))
    print('Wide CSV X means physical Mach. No coordinate offset applied.')
    for q in ('ci','cr'):
        print(q,'coverage',counts[q]);print(q,'plot',pictures[q])
    for p in comparison:
        print(f'M={p["Mach"]:.3f} a={p["alpha"]:.4f}  '
              f'ci={p["ci"]:.6g} [{p["ci_coverage"]}]  '
              f'cr={p["cr"]:.6g} [{p["cr_coverage"]}]')
    print('OUTPUT:',args.out)

if __name__=='__main__':
    main()

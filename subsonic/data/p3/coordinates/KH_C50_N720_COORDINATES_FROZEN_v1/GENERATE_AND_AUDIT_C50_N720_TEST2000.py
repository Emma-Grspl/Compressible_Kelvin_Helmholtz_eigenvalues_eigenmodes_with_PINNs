#!/usr/bin/env python3
"""Create a NEW, immutable-coordinate C50/N720 design and disjoint 2000-point test.

No physics solver is run: spectral and modal labels MUST be computed and audited
separately. No historical checkpoint or prior 2048 reference is used for labels.
Requires scipy and numpy. Does not modify any historical input.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import qmc

SEED_ANCHOR_GLOBAL = 20261020
SEED_ANCHOR_CHART = 20261021
SEED_TEST_GLOBAL = 20261022
SEED_TEST_CHART = 20261023
DOMAIN = (0.02, 0.98)
A_GLOBAL, A_PER_CHART = 320, 8
T_GLOBAL, T_PER_CHART = 1500, 10
ANCHOR_MIN_DIST = 0.0015
TEST_ANCHOR_MIN_DIST = 0.002


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for buf in iter(lambda:f.read(1024*1024),b''):
            h.update(buf)
    return h.hexdigest()


def read_charts(path):
    charts = []
    with path.open(newline='') as f:
        for row in csv.DictReader(f, delimiter='\t'):
            charts.append(dict(chart_id=row['chart_id'], family=row['family'],
                               mach_min=float(row['mach_min']), mach_max=float(row['mach_max']),
                               eta_min=float(row['eta_min']), eta_max=float(row['eta_max'])))
    if len(charts) != 50 or len({x['chart_id'] for x in charts}) != 50:
        raise RuntimeError(f'Expected 50 unique historical charts, got {len(charts)}')
    for c in charts:
        if not (DOMAIN[0] <= c['mach_min'] < c['mach_max'] <= DOMAIN[1] and
                DOMAIN[0] <= c['eta_min'] < c['eta_max'] <= DOMAIN[1]):
            raise RuntimeError(f'Bad chart rectangle: {c}')
    return charts


def covering(M, eta, charts):
    return [c['chart_id'] for c in charts if c['mach_min'] <= M <= c['mach_max']
            and c['eta_min'] <= eta <= c['eta_max']]


def pt(m, e):
    return (round(float(m),12),round(float(e),12))


def far_enough(p, previous, radius):
    if not previous:
        return True
    v = np.asarray(previous)
    return bool(np.min(np.sum((v - p)**2, axis=1)) >= radius*radius)


def add_points(dest, proposed, quota, charts, stratum, chart_id=None, blockers=(), sep=0.,
               source_holdout=()):
    added=0
    existing=[p['point'] for p in dest]
    forbidden=set(existing) | set(blockers) | set(source_holdout)
    for coords in proposed:
        p=pt(*coords)
        if not (DOMAIN[0] < p[0] < DOMAIN[1] and DOMAIN[0] < p[1] < DOMAIN[1]):
            continue
        if p in forbidden:
            continue
        if sep and not far_enough(p,blockers,sep):
            continue
        if sep and not far_enough(p,existing,sep):
            continue
        cov=covering(*p,charts)
        if not cov or (chart_id is not None and chart_id not in cov):
            continue
        dest.append(dict(point=p,source_stratum=stratum,source_chart=chart_id or '',
                         eligible_charts=';'.join(cov)))
        existing.append(p)
        forbidden.add(p)
        added+=1
        if added == quota:
            break
    if added != quota:
        raise RuntimeError(f'Failed {stratum} {chart_id}: {added}/{quota} accepted')


def sobol_points(seed, m, bounds):
    u=qmc.Sobol(d=2, scramble=True, seed=seed).random_base2(m=m)
    return np.column_stack((bounds[0]+(bounds[1]-bounds[0])*u[:,0],
                            bounds[2]+(bounds[3]-bounds[2])*u[:,1]))


def writedicts(path, rows, columns):
    with path.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=columns)
        w.writeheader()
        w.writerows(rows)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--charts',type=Path,required=True)
    ap.add_argument('--historical-holdout',type=Path,default=None,
                    help='Optional prior 2048 coordinates to forbid reusing')
    ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args()
    if a.out.exists():
        raise SystemExit('[STOP] Destination already exists; nothing overwritten: '+str(a.out))
    charts=read_charts(a.charts)
    old=set()
    if a.historical_holdout:
        with a.historical_holdout.open(newline='') as f:
            old={pt(r['Mach'],r['eta']) for r in csv.DictReader(f)}
        if len(old)!=2048:
            raise RuntimeError('Historical holdout should contain 2048 distinct points')
    anchors=[]
    add_points(anchors,sobol_points(SEED_ANCHOR_GLOBAL,11,(.02,.98,.02,.98)),
               A_GLOBAL,charts,'GLOBAL_SPACE_FILLING',source_holdout=old,sep=ANCHOR_MIN_DIST)
    for j,c in enumerate(charts):
        box=(c['mach_min'],c['mach_max'],c['eta_min'],c['eta_max'])
        add_points(anchors,sobol_points(SEED_ANCHOR_CHART+j,8,box),A_PER_CHART,charts,
                   'CHART_QUOTA',c['chart_id'],sep=ANCHOR_MIN_DIST,source_holdout=old)
    assert len(anchors)==720
    test=[]
    anc=[p['point'] for p in anchors]
    add_points(test,sobol_points(SEED_TEST_GLOBAL,14,(.02,.98,.02,.98)),
               T_GLOBAL,charts,'TEST_GLOBAL_SPACE_FILLING',
               blockers=anc,source_holdout=old,sep=TEST_ANCHOR_MIN_DIST)
    for j,c in enumerate(charts):
        box=(c['mach_min'],c['mach_max'],c['eta_min'],c['eta_max'])
        add_points(test,sobol_points(SEED_TEST_CHART+j,9,box),T_PER_CHART,charts,
                   'TEST_CHART_QUOTA',c['chart_id'],blockers=anc,
                   source_holdout=old,sep=TEST_ANCHOR_MIN_DIST)
    assert len(test)==2000
    ak={p['point'] for p in anchors}
    tk={p['point'] for p in test}
    if len(ak)!=720 or len(tk)!=2000 or ak&tk or ak&old or tk&old:
        raise RuntimeError('Disjointness/uniqueness failure')
    chart_anchor_counts={c['chart_id']:0 for c in charts}
    chart_test_counts={c['chart_id']:0 for c in charts}
    for x in anchors:
        for k in x['eligible_charts'].split(';'):chart_anchor_counts[k]+=1
    for x in test:
        for k in x['eligible_charts'].split(';'):chart_test_counts[k]+=1
    if min(chart_anchor_counts.values()) < A_PER_CHART or min(chart_test_counts.values()) < T_PER_CHART:
        raise RuntimeError('One or more charts lack minimum coverage')
    # Independent coverage check, not using the test to choose anchors
    bins=np.histogram2d(np.array(list(ak))[:,0], np.array(list(ak))[:,1],
                        bins=[np.linspace(.02,.98,9)]*2)[0]
    if np.any(bins==0):
        raise RuntimeError('At least one of the 8x8 coarse global cells lacks anchors')
    a.out.mkdir(parents=True,exist_ok=False)
    anchor_file=a.out/'ANCHORS_720_SPECTRAL_MODAL_COORDINATES.csv'
    test_file=a.out/'TEST_2000_SEALED_COORDINATES.csv'
    chart_file=a.out/'CHART_USAGE_50.csv'
    arows=[]
    for i,r in enumerate(anchors):
        M,e=r['point']
        arows.append({'anchor_id':f'A720_{i:04d}','Mach':f'{M:.12f}','eta':f'{e:.12f}',
                      'alpha':f'{e*math.sqrt(1-M*M):.16g}',
                      'source_stratum':r['source_stratum'],'source_chart':r['source_chart'],
                      'eligible_charts':r['eligible_charts'],
                      'ci_reference':'','modal_reference_file':'',
                      'spectral_label_status':'PENDING_CLASSICAL_SOLVER',
                      'modal_label_status':'PENDING_CLASSICAL_SOLVER'})
    trows=[]
    for i,r in enumerate(test):
        M,e=r['point']
        trows.append({'test_id':f'T2000_{i:04d}','Mach':f'{M:.12f}',
                      'eta':f'{e:.12f}','alpha':f'{e*math.sqrt(1-M*M):.16g}',
                      'stratum':r['source_stratum'],'source_chart':r['source_chart'],
                      'eligible_charts':r['eligible_charts']})
    writedicts(anchor_file,arows,list(arows[0]))
    writedicts(test_file,trows,list(trows[0]))
    crow=[]
    for c in charts:
        crow.append(dict(chart_id=c['chart_id'],family=c['family'],
                         mach_min=c['mach_min'],mach_max=c['mach_max'],
                         eta_min=c['eta_min'],eta_max=c['eta_max'],
                         n_global_anchors_in_chart=chart_anchor_counts[c['chart_id']],
                         n_test_points_in_chart=chart_test_counts[c['chart_id']],
                         difficulty_proxy='MINIMUM_PER_CHART_AND_INVERSE_AREA_DENSITY'))
    writedicts(chart_file,crow,list(crow[0]))
    vals=np.asarray(list(ak)); tv=np.asarray(list(tk))
    from scipy.spatial import cKDTree
    min_d=float(cKDTree(vals).query(tv,k=1)[0].min())
    manifest=dict(schema='C50_FIXED_SUPERVISION_DESIGN_V1',
                  note='COORDINATES ONLY; SPECTRAL AND MODAL TRUTH NOT YET COMPUTED',
                  full_domain={'Mach':list(DOMAIN),'eta':list(DOMAIN)},
                  chart_source_sha256=sha256(a.charts),
                  old_2048_holdout_sha256=sha256(a.historical_holdout) if a.historical_holdout else None,
                  count_anchors=len(anchors),count_test=len(test),
                  all_720_coords_are_SHARED_for_spectral_and_modal=True,
                  anchor_rule={'global_uniform_sobol':A_GLOBAL,'quota_per_chart':A_PER_CHART,
                               'chart_count':50,'global_min_distance':ANCHOR_MIN_DIST,
                               'notes':'Small charts receive higher spatial sampling density via equal local quotas; this is a geometric difficulty proxy, NOT physical-error-derived adaptation'},
                  test_rule={'uniform_global':T_GLOBAL,'quota_per_chart':T_PER_CHART,
                             'out_of_anchor_min_euclidean_distance':TEST_ANCHOR_MIN_DIST,
                             'notes':'TEST is a mixture: report global-stratum and chart-stratum separately, never treat raw unweighted total as uniform-area performance'},
                  seeds=dict(anchor_global=SEED_ANCHOR_GLOBAL,anchor_chart=SEED_ANCHOR_CHART,
                             test_global=SEED_TEST_GLOBAL,test_chart=SEED_TEST_CHART),
                  no_supervised_training_coordinates_outside_global_720=True,
                  n_training_labels_spectral_ready=0,n_training_labels_modal_ready=0,
                  test_labels_must_remain_unavailable_to_training=True,
                  n_coarse_bins_8x8_with_anchor=int((bins>0).sum()),
                  min_distance_test_to_train=float(min_d),
                  files_sha256={p.name:sha256(p) for p in [anchor_file,test_file,chart_file]})
    (a.out/'MANIFEST.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n')
    (a.out/'README.md').write_text('''# C50/N720 — fixed spectral/modal anchor coordinates and independent TEST2000

## What is locked
- **Exactly 720 distinct global (Mach,eta) training coordinates**; these same coordinate IDs are used for both spectral and modal references. The 50 charts may share anchor IDs where their rectangles overlap: **duplicates across experts do not create new global points**.
- **Exactly 2000 distinct and off-anchor TEST coordinates**, disjoint also from the previous 2048-point historical holdout when that file is provided.
- In Mach–eta, both sets span the historic atlas's 0.02–0.98 domain. The frozen 50 chart rectangles are in CHART_USAGE_50.csv.
- 320 anchors space-fill the full domain, plus 8 anchors seeded inside each of the 50 historic charts (400). This deliberately increases density per unit area in smaller, specialist charts. This is a transparent **geometric proxy**, not a proof that a location has larger physical error.
- TEST: 1500 globally distributed points + 10 per chart (500). Preserve `stratum`: these are not an area-uniform 2000-point sample; **never report the raw percentage as an area-uniform estimate**. Report the global and chart-stratified results separately or use prespecified sampling weights.

## NOT YET A READY-TO-TRAIN REFERENCE DATASET
The `ci_reference` and `modal_reference_file` cells in ANCHORS_720...csv are deliberately empty. To create actual spectral **and** modal anchors, compute **independent classical eigenvalues and eigenmodes at all 720 coordinates**, with a fixed branch, gauge/phase, and y-grid convention; validate every result. Modal eigenfunctions require arrays (e.g. validated NPZs) rather than just a scalar CSV. Mark failed solver points as missing; do not silently replace by interpolation or add coordinates.

The TEST2000 file has coordinates only. Its independent classical labels should be computed in a sealed evaluation workflow, not exposed to any training, anchor selection, or hyperparameter adjustment. The 2000 test labels must NEVER be used as 2000 more training anchors.

## Training and fairness rules
1. Use **the final-stage training methodology of the 48 historical standard charts for all 50**, including N3_LOW and N3_HIGH, with the primary-stage training reconstructed separately from random initialization. No N3-only Gamma/field-freezing special refinement unless explicitly approved as a different experiment.
2. Every source of **classically supervised scalar eigenvalues or eigenfunctions** must be restricted to the 720 anchor IDs. No historical additional local spectral grids, modal banks outside this list, N3 dense additions, or implicit supervised additional points.
3. Ordinary physics collocation and boundary sampling are NOT labeled spectral/modal anchors; record them separately and keep the collocation protocol fixed across ablations.
4. Fail closed if any model requests a classically supervised coordinate not in ANCHORS_720...csv, or if spectral/modal reference data are incomplete or unverified. Do not launch full training until the label generation and audit are finished.
5. Copy the two CSVs and MANIFEST unchanged into the eventual frozen experiment. Do not regenerate TEST to improve results and do not use the sealed TEST to tune the model.

## Explicit limitations
The existing historical numerical reference 2021/2048 was obtained using other local anchor coordinates and N3-specific treatment. This new C50/N720 experiment may have different accuracy; no 98% result is guaranteed. The chart-based density allocation is a deliberate new design that needs scientific validation independently of the held-out TEST.
''')
    print(json.dumps(manifest,indent=2))
    print('PER CHART anchor count range',min(chart_anchor_counts.values()),max(chart_anchor_counts.values()))
    print('PER CHART test count range',min(chart_test_counts.values()),max(chart_test_counts.values()))
    print('[PASS] Output created and original sources not modified:',a.out)

if __name__=='__main__':
    main()

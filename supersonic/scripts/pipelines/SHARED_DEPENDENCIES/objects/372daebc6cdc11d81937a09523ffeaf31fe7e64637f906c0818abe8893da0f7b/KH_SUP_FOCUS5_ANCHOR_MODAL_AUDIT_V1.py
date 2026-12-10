#!/usr/bin/env python3
"""Read-only anchor-proximity & modal-component diagnostic for five KH supersonic experts.

Reads the reconciled S8 pointwise and frozen task training anchor CSVs.
Outputs only a new diagnostic directory; never modifies sources/checkpoints.
All nearest-anchor distances use the selected model's normalized parameter domain.
Distances are descriptive correlations, not a proof of lack of coverage.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import Counter
from pathlib import Path

SELECTION = {
    'PINN_01': ('L01_N160_C', 'new', 38, 24),
    'PINN_02': ('L02_H2A_A', 'old', 32, 22),
    'PINN_07': ('D_PINN_07', 'old', 178, 18),
    'PINN_04': ('L04_N120_A', 'new', 27, 12),
    'PINN_05': ('D_PINN_05', 'old', 49, 9),
}


def require(ok, msg):
    if not ok:
        raise RuntimeError('STOP: ' + msg)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def loadjson(path):
    return json.loads(Path(path).read_text())


def csvread(path):
    with Path(path).open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def csvtext(rows):
    import io
    require(rows, 'cannot write empty table')
    buff = io.StringIO()
    w = csv.DictWriter(buff, fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(rows)
    return buff.getvalue()


def anchors_for_task(root, taskname, historical=False):
    task = loadjson(root / 'tasks' / taskname / 'TASK.json')
    cfgpath = Path(task['inputs']['config']['path'])
    require(cfgpath.is_file() and sha(cfgpath) == task['inputs']['config']['sha256'],
            'config source SHA invalid: ' + taskname)
    cfg = loadjson(cfgpath)
    if historical:
        info = task['source']
        ds = Path(info['dataset'])
        require(ds.is_file() and sha(ds) == info['hashes']['dataset'],
                'historical source dataset SHA invalid: ' + taskname)
        n = int(task['n_anchors']) - int(task['n_added_full'])
    else:
        info = task['inputs']['dataset']
        ds = Path(info['path'])
        require(ds.is_file() and sha(ds) == info['sha256'],
                'selected task dataset SHA invalid: ' + taskname)
        n = int(task['n_anchors'])
    rows = csvread(ds)
    require(rows and all('Mach' in z and 'alpha' in z for z in rows),
            'missing coordinate in ' + str(ds))
    require(all('mach_split' in z and 'usable_as_training_anchor' in z for z in rows),
            'cannot certify active classical anchors in ' + str(ds))
    truth = lambda s: str(s).strip().lower() in ('true','1','yes')
    used = [z for z in rows if z['mach_split'].strip().lower() == 'train'
            and truth(z['usable_as_training_anchor'])]
    coords = [(float(z['Mach']), float(z['alpha'])) for z in used]
    require(len(coords) == n, f'{taskname} expected {n} active training anchors, got {len(coords)}')
    require(len(set((round(M, 8), round(a, 8)) for M, a in coords)) == n,
            'duplicate classical coordinates ' + taskname)
    require(int(cfg['n_modal_anchors']) == int(task['n_anchors']) and
            int(cfg['n_spectral_anchors']) == int(task['n_anchors']),
            'task has mismatched spectral/modal supervision ' + taskname)
    return coords, cfg, ds


def closest(M, a, anchors, cfg):
    dm = float(cfg['mach_max']) - float(cfg['mach_min'])
    da = float(cfg['alpha_max']) - float(cfg['alpha_min'])
    require(dm > 0 and da > 0, 'bad model coordinate domain')
    return min(math.hypot((M-x)/dm, (a-y)/da) for x, y in anchors)


def optional_float(value):
    try:
        x = float(value)
        return x if math.isfinite(x) else None
    except (ValueError, TypeError):
        return None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--s8', type=Path, required=True)
    p.add_argument('--mega', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    source_dir = a.s8.resolve() / 'REPORT_RECONCILED_V1'
    datafile = source_dir / 'S8_POINTWISE_ALL_CANDIDATES.csv'
    summaryfile = source_dir / 'REPORT_S8.json'
    require(datafile.is_file() and summaryfile.is_file(), 'reconciled report unavailable')
    report = loadjson(summaryfile)
    require(sha(datafile) == report['pointwise_sha256'], 'reconciled S8 pointwise SHA drift')
    rows = csvread(datafile)
    require(len(rows) >= 2000, 'incomplete candidate pointwise table')
    require(not a.out.exists(), 'output already exists: ' + str(a.out))

    task_cache = {}
    def get(taskname, historical=False):
        key = (taskname, historical)
        if key not in task_cache:
            task_cache[key] = anchors_for_task(a.mega, taskname, historical=historical)
        return task_cache[key]

    outrows=[]; modrows=[]; summary=[]
    for parent, (candidate, version, n_expected, failed_expected) in SELECTION.items():
        local = [r for r in rows if r['parent'] == parent and r['candidate'] == candidate]
        require(len(local) == n_expected, f'{parent} expected {n_expected} points got {len(local)}')
        require(len({int(r['target_id']) for r in local}) == n_expected,
                'duplicate IDs for ' + parent)
        counts=Counter(r[f'{version}_modal_class'] for r in local)
        require(n_expected - counts['JOINT_PASS'] == failed_expected,
                'joint class count mismatch for ' + parent)
        for r in local:
            if parent == 'PINN_02':
                # Historical H2 split source code selects A for M<=1.1, B otherwise.
                selected_task = 'L02_H2A_A' if float(r['Mach']) <= 1.1+1e-12 else 'L02_H2A_B'
                historical = False
            elif parent in ('PINN_07', 'PINN_05'):
                selected_task = candidate
                historical = True
            else:
                selected_task = candidate
                historical = False
            anchors, cfg, dataset = get(selected_task, historical=historical)
            cls = r[f'{version}_modal_class']
            require(cls in {'JOINT_PASS','SPECTRAL_ONLY_FAIL','MODAL_ONLY_FAIL',
                            'BOTH_FAIL','MODAL_NOT_EVALUATED'},
                    f'unknown class {cls}')
            dist = closest(float(r['Mach']), float(r['alpha']), anchors, cfg)
            rec = {'parent':parent,'target_id':r['target_id'],'Mach':r['Mach'],'alpha':r['alpha'],
                   'selected_model':candidate if version=='new' else 'BASELINE',
                   'anchored_task':selected_task,
                   'anchor_dataset_sha256':sha(dataset),
                   'anchor_count':len(anchors),
                   'normalized_nearest_anchor_distance':f'{dist:.12g}',
                   'joint_class':cls,'joint_success':int(cls=='JOINT_PASS'),
                   'modal_l2':r[f'{version}_p_rel_l2'],
                   'p_overlap':r[f'{version}_p_overlap'],
                   'dp_overlap':r[f'{version}_dp_overlap']}
            outrows.append(rec)
            if parent=='PINN_02' and cls=='MODAL_ONLY_FAIL':
                l2=optional_float(rec['modal_l2'])
                op=optional_float(rec['p_overlap'])
                dp=optional_float(rec['dp_overlap'])
                require(l2 is not None and op is not None and dp is not None,
                        'modal component missing for evaluated modal failure '+r['target_id'])
                modrows.append({'target_id':r['target_id'], 'Mach':r['Mach'], 'alpha':r['alpha'],
                    'p_rel_l2':l2,'p_overlap':op,'dp_overlap':dp,
                    'fails_l2_035':int(l2 > .35),
                    'fails_p_overlap_090':int(op < .9),
                    'fails_dp_overlap_080':int(dp < .8)})

        faild = [float(x['normalized_nearest_anchor_distance']) for x in outrows
                 if x['parent']==parent and x['joint_class'] not in ('JOINT_PASS','MODAL_NOT_EVALUATED')]
        passd = [float(x['normalized_nearest_anchor_distance']) for x in outrows
                 if x['parent']==parent and x['joint_class']=='JOINT_PASS']
        unknown = counts['MODAL_NOT_EVALUATED']
        summary.append({'parent':parent, 'n':n_expected, 'fail_classified':len(faild),
            'unknown_modal':unknown,'pass':len(passd),
            'median_nearest_anchor_fail':statistics.median(faild) if faild else '',
            'median_nearest_anchor_pass':statistics.median(passd) if passd else '',
            'ratio_fail_pass':statistics.median(faild)/statistics.median(passd) if passd and
                                statistics.median(passd)>0 else ''})
        print('ANCHOR_PROXIMITY',parent,'CLASSIFIED_FAIL',len(faild),
              'PASS',len(passd),'UNKNOWN',unknown,
              'MEDIAN_FAIL',summary[-1]['median_nearest_anchor_fail'],
              'MEDIAN_PASS',summary[-1]['median_nearest_anchor_pass'],flush=True)
    require(len(outrows)==324 and len(modrows)==8, 'expected 324 routed points and 8 PINN02 modal-only fails')
    outfiles = {
        'POINTWISE_ANCHOR_PROXIMITY_V1.csv':csvtext(outrows),
        'ANCHOR_PROXIMITY_SUMMARY_V1.csv':csvtext(summary),
        'PINN02_MODAL_FAILURE_COMPONENTS_V1.csv':csvtext(modrows),
    }
    a.out.mkdir(parents=True, exist_ok=False)
    for name, content in outfiles.items():
        (a.out / name).write_text(content)
    print('FOCUS5_ANCHOR_MODAL_AUDIT_PASS','324 POINTS', '8 PINN02 MODAL-ONLY',flush=True)
    print('PINN02_MODAL_THRESHOLD_COUNTS',
        {k:sum(r[k] for r in modrows) for k in ('fails_l2_035','fails_p_overlap_090','fails_dp_overlap_080')},flush=True)
    print('OUTPUT',a.out,flush=True)


if __name__ == '__main__':
    main()

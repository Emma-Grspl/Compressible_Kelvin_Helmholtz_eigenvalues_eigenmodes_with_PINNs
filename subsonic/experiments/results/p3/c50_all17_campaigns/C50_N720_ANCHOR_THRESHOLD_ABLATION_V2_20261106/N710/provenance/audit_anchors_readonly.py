#!/usr/bin/env python3
"""Independently audit the fixed C50/N720 chart/anchor geometry.

Read-only against data inputs. Writes only to --out (new directory).
No labels, models, or external datasets are read.
"""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

EXPECTED = {
    'ANCHORS_720_SPECTRAL_MODAL_COORDINATES.csv': 'f457bbceba8f908a4676d365423db3e82aee89d18c9cad93efd4ff742b32b787',
    'CHART_USAGE_50.csv': '259f14997d0432281a27f228876709218819ef410e9907e05295da206f098df0',
    'TEST_2000_SEALED_COORDINATES.csv': '2d9d334d9a166ba4bc4ca1d1320e054ee5d2123bf1350a8525969bddb347c2f5',
}


def rows(path):
    with path.open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def xy(row):
    return float(row['Mach']), float(row['eta'])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--train', type=Path, required=True)
    ap.add_argument('--test', type=Path, required=True)
    ap.add_argument('--charts', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--skip-known-sha', action='store_true', help='Skip comparison with originally frozen artifact SHA256 values')
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit('[STOP] Output directory already exists; refusing overwrite')
    paths = {'ANCHORS_720_SPECTRAL_MODAL_COORDINATES.csv': args.train,
             'TEST_2000_SEALED_COORDINATES.csv': args.test,
             'CHART_USAGE_50.csv': args.charts}
    for name, path in paths.items():
        if not path.is_file():
            raise SystemExit(f'[STOP] File missing: {path}')
        digest = sha(path)
        if not args.skip_known_sha and digest != EXPECTED[name]:
            raise SystemExit(f'[STOP] SHA256 mismatch: {path}\nexpected {EXPECTED[name]}\nactual   {digest}')

    train = rows(args.train)
    test = rows(args.test)
    charts = rows(args.charts)
    if (len(train), len(test), len(charts)) != (720, 2000, 50):
        raise SystemExit('[STOP] Expected 720 unique train rows, 2000 test rows, 50 charts')
    train_points = [xy(p) for p in train]
    test_points = [xy(p) for p in test]
    if len(set(train_points)) != 720 or len(set(test_points)) != 2000:
        raise SystemExit('[STOP] Duplicate within TRAIN or TEST')
    if set(train_points) & set(test_points):
        raise SystemExit('[STOP] TRAIN and TEST have overlapping coordinates')
    if len(set(p['anchor_id'] for p in train)) != 720 or len(set(p['test_id'] for p in test)) != 2000:
        raise SystemExit('[STOP] Duplicate IDs')

    report = []
    mismatches = []
    for c in charts:
        cid = c['chart_id']
        mlo, mhi, elo, ehi = (float(c[k]) for k in ['mach_min','mach_max','eta_min','eta_max'])
        selected = [p for p in train if mlo <= float(p['Mach']) <= mhi
                    and elo <= float(p['eta']) <= ehi]
        selected_test = [p for p in test if mlo <= float(p['Mach']) <= mhi
                         and elo <= float(p['eta']) <= ehi]
        for p in selected:
            if cid not in p['eligible_charts'].split(';'):
                mismatches.append(f'{cid}: anchor {p["anchor_id"]} not marked eligible')
        for p in selected_test:
            if cid not in p['eligible_charts'].split(';'):
                mismatches.append(f'{cid}: test {p["test_id"]} not marked eligible')
        if len(selected) != int(c['n_global_anchors_in_chart']):
            mismatches.append(f'{cid}: train count mismatch')
        if len(selected_test) != int(c['n_test_points_in_chart']):
            mismatches.append(f'{cid}: test count mismatch')
        if len(selected) < 2:
            mismatches.append(f'{cid}: fewer than 2 TRAIN anchors')
        report.append(dict(chart_id=cid, family=c['family'],
                           mach_min=c['mach_min'], mach_max=c['mach_max'],
                           eta_min=c['eta_min'], eta_max=c['eta_max'],
                           n_train_unique_global_anchors=len(selected),
                           train_anchor_ids=';'.join(p['anchor_id'] for p in selected),
                           n_test_geometric_coverage=len(selected_test),
                           meets_min_2_anchors=str(len(selected) >= 2).lower()))
    if mismatches:
        raise SystemExit('[STOP] Audit discrepancies: '+repr(mismatches[:15]))

    per_chart = Counter(int(r['n_train_unique_global_anchors']) for r in report)
    summary = dict(status='PASS_GEOMETRY_ONLY',
                   charts=50, unique_train=720, unique_test=2000,
                   common_train_test=0,
                   all_charts_have_at_least_2_anchors=True,
                   min_train_anchors_per_chart=min(per_chart),
                   max_train_anchors_per_chart=max(per_chart),
                   total_local_train_uses=sum(int(r['n_train_unique_global_anchors']) for r in report),
                   total_local_test_geometric_coverage=sum(int(r['n_test_geometric_coverage']) for r in report),
                   train_counts_distribution=dict(sorted(per_chart.items())),
                   sha256={k:sha(v) for k,v in paths.items()},
                   label_validation='NOT_CHECKED: requires classical output inspection',
                   disclaimer='A chart uses the global set restricted to its rectangle; overlap does not add supervised coordinates')
    args.out.mkdir(parents=True)
    with (args.out / 'CHART_TRAIN_ANCHOR_AUDIT_50.tsv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(report[0]), delimiter='\t')
        writer.writeheader()
        writer.writerows(report)
    (args.out / 'AUDIT_SUMMARY.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    print(json.dumps(summary, indent=2, ensure_ascii=False))

if __name__ == '__main__':
    main()

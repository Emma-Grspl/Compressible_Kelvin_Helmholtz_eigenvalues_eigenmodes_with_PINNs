#!/usr/bin/env python3
"""Read-only independent operational review of the sealed TEST reference *quality*.

No PINN inference, training, selection, automatic scientific acceptance, or
classical reference recalculation. Does not change source/adapted references.
"""
import argparse
import collections
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def read_json(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def fmt(x):
    return None if x is None or not math.isfinite(x) else float(x)


def row_check(e, bundle, source):
    pid = e['test_id']
    # Path traversal protections, independent of adapter code.
    def safe(root, relative):
        rel = Path(relative)
        if rel.is_absolute() or '..' in rel.parts:
            raise ValueError('Unsafe path in manifest')
        p = (root / rel).resolve()
        if not p.is_relative_to(root.resolve()):
            raise ValueError('Symlink/path escaped reference root')
        return p

    converted_json = safe(bundle, e['json'])
    converted_npz = safe(bundle, e['npz'])
    if digest(converted_json) != e['json_sha256'] or digest(converted_npz) != e['npz_sha256']:
        raise ValueError('Converted file SHA256 changed')
    meta = read_json(converted_json)
    origin = meta['adapter']
    if origin['purpose'] != 'SEALED_FINAL_EVALUATION':
        raise ValueError('Unexpected source purpose')
    src_json = safe(source, origin['source_json'])
    src_npz = safe(source, origin['source_npz'])
    if (digest(src_json) != e['source_json_sha256'] or
        digest(src_npz) != e['source_npz_sha256']):
        raise ValueError('Original source SHA256 changed')
    if meta['test_id'] != pid or meta['point_id'] != pid:
        raise ValueError('Mismatching point ID')
    if meta['original_status'] != e['original_status'] or meta['status'] != e['original_status']:
        raise ValueError('Original status modified')
    c = float(meta['ci_modal_solver'])
    cs = float(meta['ci_robust_shooting'])
    diff = float(meta['ci_solver_difference'])
    pm = meta.get('robust_primary_mismatch')
    pm = None if pm is None else float(pm)
    success = bool(meta.get('robust_shooting_success'))
    p_success = meta.get('robust_primary_success')
    s_success = meta.get('robust_secondary_success')
    if (not all(math.isfinite(x) for x in (c, cs, diff)) or
        abs(abs(c-cs)-diff) > 1e-11):
        raise ValueError('Invalid spectral metadata')
    if pm is not None and not math.isfinite(pm):
        raise ValueError('Nonfinite primary mismatch')
    with np.load(converted_npz, allow_pickle=False) as z:
        y = z['y'].astype(np.float64, copy=False)
        p = z['p'].astype(np.complex128, copy=False)
        q = z['q'].astype(np.complex128, copy=False)
        if (y.ndim != 1 or y.size < 100 or p.shape != y.shape or
            q.shape != y.shape or not np.isfinite(y).all() or
            not np.isfinite(p).all() or not np.isfinite(q).all() or
            not np.all(np.diff(y) > 0)):
            raise ValueError('Invalid modal arrays')
        d_p = np.gradient(p, y, edge_order=2)
        support = (np.abs(y) <= 12.0) & (np.abs(p) >= 0.02 * max(float(np.max(np.abs(p))), 1e-300))
        if support.sum() < 3:
            raise ValueError('Insufficient modal derivative support')
        # Since the masked set can have gaps, use simple discrete L2, not trapezoid across gaps.
        dq_rel = float(np.linalg.norm((q-d_p)[support]) / max(np.linalg.norm(q[support]), 1e-300))
    reasons = []
    if not success:
        reasons.append('ROBUST_SOLVER_FAILED')
    if p_success is False:
        reasons.append('PRIMARY_SHOOTING_FAILED')
    if s_success is False:
        reasons.append('SECONDARY_SHOOTING_FAILED')
    if diff > 1e-4:
        reasons.append('SPECTRAL_DISAGREEMENT_GT_1E-4')
    if pm is None:
        reasons.append('PRIMARY_MISMATCH_UNREPORTED')
    elif pm > 1e-4:
        reasons.append('PRIMARY_MISMATCH_GT_1E-4')
    if not math.isfinite(dq_rel) or dq_rel > 1e-3:
        reasons.append('MODAL_Q_DPDY_GT_1E-3')
    return {
        'test_id': pid, 'Mach': float(meta['Mach']), 'eta': float(meta['eta']),
        'original_status': e['original_status'],
        'ci_modal': c, 'ci_robust': cs,
        'ci_solver_difference': diff,
        'robust_success': success,
        'robust_primary_success': p_success,
        'robust_secondary_success': s_success,
        'robust_primary_mismatch': pm,
        'q_dpdy_relative_discrete_L2': dq_rel,
        'modal_support_n': int(support.sum()),
        'operational_screen_pass': not reasons,
        'review_reasons': ';'.join(reasons),
        'source_json_sha256': e['source_json_sha256'],
        'source_npz_sha256': e['source_npz_sha256'],
    }


def summary_stats(arr):
    if not arr:
        return {}
    return dict(n=len(arr), mean=float(np.mean(arr)), median=float(np.median(arr)),
                p95=float(np.percentile(arr, 95)), max=float(np.max(arr)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', type=Path, required=True)
    ap.add_argument('--campaign', required=True)
    ap.add_argument('--snapshot', default='sealed_test2000_v1')
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    root = (args.base / 'runs' / args.campaign).resolve()
    bundle = (root / 'sealed_references' / args.snapshot).resolve()
    work = __import__('os').environ['WORK']
    source = (Path(work) / 'KH_C50_N720_DATASETS_v1/TEST/classical/SEALED_TEST_2000').resolve()
    coords = (Path(work) / 'KH_C50_N720_DATASETS_v1/TEST/TEST_2000_SEALED_COORDINATES.csv').resolve()
    atlas = root / 'atlas/ATLAS.json'
    if not atlas.is_file():
        raise SystemExit('[STOP] Atlas missing')
    atlas_sha = digest(atlas)
    frozen_sha = '2d9d334d9a166ba4bc4ca1d1320e054ee5d2123bf1350a8525969bddb347c2f5'
    if digest(coords) != frozen_sha:
        raise SystemExit('[STOP] Frozen TEST coordinates SHA256 mismatch')
    manifest_file = bundle / 'PROVISIONAL_LABELS.json'
    manifest = read_json(manifest_file)
    if (manifest['purpose'] != 'SEALED_FINAL_EVALUATION' or
        manifest['status'] != 'PROVISIONAL_NOT_FOR_TRAINING' or
        manifest['coordinate_sha256'] != frozen_sha or
        manifest['expected_count'] != 2000 or
        manifest['converted_count'] != 2000 or
        len(manifest['labels']) != 2000 or
        manifest['discovery_errors'] or manifest['orphan_npz'] or
        manifest['source_mutations_during_adaptation']):
        raise SystemExit('[STOP] TEST provisional manifest has unexpected status/coverage/integrity')
    ids = [e['test_id'] for e in manifest['labels']]
    if len(set(ids)) != 2000:
        raise SystemExit('[STOP] Duplicate TEST point IDs')
    with open(coords, newline='') as f:
        points = list(csv.DictReader(f))
    if {p['test_id'] for p in points} != set(ids):
        raise SystemExit('[STOP] TEST manifest IDs differ from frozen coordinates')
    xy = {p['test_id']: (float(p['Mach']), float(p['eta'])) for p in points}
    rows = []
    failures = []
    for i, e in enumerate(manifest['labels'], 1):
        try:
            r = row_check(e, bundle, source)
            if (abs(r['Mach']-xy[r['test_id']][0]) > 1e-12 or
                abs(r['eta']-xy[r['test_id']][1]) > 1e-12):
                raise ValueError('Frozen coordinate mismatch')
            rows.append(r)
        except Exception as exc:
            failures.append({'test_id': e['test_id'], 'error': str(exc)})
        if i % 200 == 0:
            print(f'REVIEW_INPUTS {i}/2000', flush=True)
    out = args.out
    if out.exists():
        raise SystemExit('[STOP] Review output already exists (no overwrite)')
    out.mkdir(parents=True)
    keys = list(rows[0]) if rows else []
    with open(out / 'POINTWISE_REVIEW.csv', 'x', newline='') as f:
        if keys:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
    flagged = [r for r in rows if not r['operational_screen_pass']]
    summary = dict(
        status='REFERENCE_OPERATIONAL_SCREEN_ONLY_NOT_SCIENTIFIC_ACCEPTANCE',
        expected=2000, examined=len(rows), input_errors=failures,
        operational_pass=len(rows)-len(flagged), flagged=len(flagged),
        original_status_counts=dict(collections.Counter(r['original_status'] for r in rows)),
        reasons=dict(collections.Counter(reason for r in flagged for reason in r['review_reasons'].split(';') if reason)),
        ci_solver_difference=summary_stats([r['ci_solver_difference'] for r in rows]),
        robust_primary_mismatch=summary_stats([r['robust_primary_mismatch'] for r in rows if r['robust_primary_mismatch'] is not None]),
        modal_q_dpdy_relative_discrete_L2=summary_stats([r['q_dpdy_relative_discrete_L2'] for r in rows]),
        top_spectral_disagreements=sorted([{'test_id':r['test_id'],'delta':r['ci_solver_difference']} for r in rows],key=lambda r:-r['delta'])[:20],
        top_modal_derivative_disagreements=sorted([{'test_id':r['test_id'],'relative':r['q_dpdy_relative_discrete_L2']} for r in rows],key=lambda r:-r['relative'])[:20],
        frozen_atlas_sha256=atlas_sha,
        frozen_test_coordinates_sha256=frozen_sha,
        provisional_manifest_sha256=digest(manifest_file),
        review_thresholds={'spectral_absolute':1e-4,'shooting_primary_mismatch':1e-4,'q_dpdy_discrete_relative_L2':1e-3},
        disclaimer=('Numerical agreement and a finite-difference q≈dp/dy screen are NOT a modal grid-convergence '
                    'or correct-branch certification. Original producer status is unchanged. Every reference '
                    'requires a separate explicit scientific review before FINAL evaluation.'),
    )
    with open(out / 'SCREENING_REPORT.json','x') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write('\n')
    print('SCREENING REPORT', out / 'SCREENING_REPORT.json')
    print(f'Examined {len(rows)}/2000; operational pass {len(rows)-len(flagged)}; flagged {len(flagged)}; input errors {len(failures)}')
    print('Status counts:', summary['original_status_counts'])
    print('Flags:', summary['reasons'])
    print('ci_delta:', summary['ci_solver_difference'])
    print('q_dpdy:', summary['modal_q_dpdy_relative_discrete_L2'])
    if len(rows) != 2000 or failures:
        raise SystemExit('[STOP] Review inputs incomplete or invalid; do not scientifically accept or run TEST inference')
    print('[PASS] Read-only input-quality screen finished; NO SCIENTIFIC ACCEPTANCE RECORDED')


if __name__=='__main__':
    main()

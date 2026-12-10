#!/usr/bin/env python3
"""Read-only source selection / SHA256 on Jean Zay, and post-transfer audit on Mac.

Jean Zay: python -B kh_sub_prepare_transfer_v2.py prepare
Mac: python3 kh_sub_prepare_transfer_v2.py verify --manifest ... --stage ...

Does not change frozen scientific directories, does not delete or overwrite any
existing Mac scientific files. Prepares file-lists for rsync transfer.
"""
import argparse
import csv
import datetime
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path
from collections import defaultdict
import zipfile

VERSION = 'KH_SUB_TRANSFER_MANIFEST_V2'
RUNNAME = 'KH_SUB_FINAL_V1_wBqD1X9g'
P3_RUN = 'C50_N720_BASELINE_FULL_MODAL_RELEASE_v1/runs/C50_N720_SPECTRAL_MODAL_FULL_01'
SCRIPTS = (
    'KH_CLASSICAL_CONTINUITY_AUDIT_V1.py',
    'KH_CLASSICAL_CONVERGENCE_TEST_P12_V1.py',
    'KH_SUB_FINAL_UNCERTAINTY_V1.py',
    'KH_SUB_FINAL_UNCERTAINTY_V2.py',
    'KH_SUB_FINAL_UNCERTAINTY_V3.py',
    'build_KH_SUB_FINAL_UNCERTAINTY_V2.py',
    'build_KH_SUB_FINAL_UNCERTAINTY_V3.py',
)


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def is_within(path, root):
    try:
        path.resolve(strict=True).relative_to(root.resolve(strict=True))
        return True
    except (ValueError, OSError):
        return False


def prep():
    work = Path(os.environ['WORK'])
    scratch = Path(os.environ['SCRATCH'])
    home = Path.home()
    out = home / 'KH_SUB_TRANSFER_V2_20261120'
    if out.exists():
        raise RuntimeError('STOP: output already exists; leaving it intact: ' + str(out))
    p3 = work / P3_RUN
    classical = work / 'KH_C50_N720_DATASETS_v1'
    source_roots = {
        'SCRATCH_FINAL': scratch / RUNNAME,
        'P12_BEST_MODELS': work / 'These_PINN_KH_RT',
        'P3_ATLAS_WEIGHTS': p3,
        'CLASSICAL_NPZ': classical,
        'P3_METADATA': p3,
        'HOME_SCRIPTS': home,
    }
    for label, root in source_roots.items():
        if not root.is_dir():
            raise RuntimeError('STOP: missing root ' + label + ': ' + str(root))

    chosen = defaultdict(list)
    expected = {}  # key: (group, relative_path), value: expected hash if source froze it
    notes = []

    # All 169 files in the final SCRATCH run, including V3 evidence and all P0/P1/P2 audits.
    chosen['SCRATCH_FINAL'] = sorted(
        p.relative_to(source_roots['SCRATCH_FINAL']).as_posix()
        for p in source_roots['SCRATCH_FINAL'].rglob('*') if p.is_file()
    )
    if not any(r.startswith('FINAL_UNCERTAINTY_V3/') for r in chosen['SCRATCH_FINAL']):
        raise RuntimeError('STOP: V3 output missing from final SCRATCH run')

    # P1/P2: absolutely no terminal checkpoints; only selected 15 model_best.
    manifest = scratch / RUNNAME / 'p12_best/P12_BEST_CHECKPOINT_MANIFEST.csv'
    with manifest.open(newline='', encoding='utf-8-sig') as f:
        models = list(csv.DictReader(f))
    if len(models) != 15:
        raise RuntimeError('STOP: expected 15 P1/P2 models, found ' + str(len(models)))
    for rec in models:
        p = Path(rec['checkpoint'])
        if not is_within(p, source_roots['P12_BEST_MODELS']) or p.name != 'model_best.pt':
            raise RuntimeError('STOP: unexpected P1/P2 checkpoint: ' + str(p))
        rel = p.relative_to(source_roots['P12_BEST_MODELS']).as_posix()
        chosen['P12_BEST_MODELS'].append(rel)
        expected[('P12_BEST_MODELS', rel)] = rec['checkpoint_sha256']
    if len(set(chosen['P12_BEST_MODELS'])) != 15:
        raise RuntimeError('STOP: duplicate P1/P2 checkpoint')

    # P3: use the 50 filenames explicitly selected by ATLAS.json; NOT model_best.pt.
    atlas = p3 / 'atlas/ATLAS.json'
    at = json.loads(atlas.read_text())
    ms = at.get('models')
    if not isinstance(ms, list) or len(ms) != 50:
        raise RuntimeError('STOP: atlas does not contain exactly 50 models')
    for m in ms:
        if not isinstance(m, dict) or not isinstance(m.get('checkpoint'), str):
            raise RuntimeError('STOP: invalid atlas model entry')
        s = m['checkpoint']
        relpath = Path(s)
        if relpath.is_absolute() or '..' in relpath.parts or relpath.parts[-2:] != ('joint', 'model_state.pt'):
            raise RuntimeError('STOP: unexpected atlas checkpoint: ' + s)
        p = p3 / relpath
        if not p.is_file() or not is_within(p, p3):
            raise RuntimeError('STOP: atlas checkpoint not found: ' + str(p))
        chosen['P3_ATLAS_WEIGHTS'].append(relpath.as_posix())
    if len(set(chosen['P3_ATLAS_WEIGHTS'])) != 50:
        raise RuntimeError('STOP: atlas duplicate checkpoint reference')

    # Only canonical TRAIN720 + SEALED_TEST2000 NPZ (not alternative budgets).
    for label, rel, n in (
        ('TRAIN720', 'TRAIN/classical/TRAIN_720', 720),
        ('SEALED_TEST2000', 'TEST/classical/SEALED_TEST_2000', 2000),
    ):
        files = sorted((classical / rel).glob('*.npz'))
        if len(files) != n:
            raise RuntimeError(f'STOP: {label}: {len(files)} profiles, expected {n}')
        for p in files:
            chosen['CLASSICAL_NPZ'].append(p.relative_to(classical).as_posix())
    # Compare internal NPZ member names, uncompressed byte lengths and CRCs, not
    # just total archive sizes. This is a screening test, NOT scientific proof.
    p3_labels = p3 / 'sealed_references/sealed_test2000_v1/labels'
    test_labels = classical / 'TEST/classical/SEALED_TEST_2000'
    pairs_present = 0
    zip_metadata_equal = 0
    sample_diff = []
    for k in range(2000):
        q = p3_labels / f'T2000_{k:04d}.npz'
        r = test_labels / f'{k:04d}_T2000_{k:04d}.npz'
        if not (q.is_file() and r.is_file()):
            continue
        pairs_present += 1
        try:
            with zipfile.ZipFile(q) as zq, zipfile.ZipFile(r) as zr:
                aq = sorted((x.filename, x.file_size, x.CRC) for x in zq.infolist())
                ar = sorted((x.filename, x.file_size, x.CRC) for x in zr.infolist())
            if aq == ar:
                zip_metadata_equal += 1
            elif len(sample_diff) < 3:
                sample_diff.append({'index': k, 'p3': aq[:8], 'classical': ar[:8]})
        except (zipfile.BadZipFile, OSError) as exc:
            if len(sample_diff) < 3:
                sample_diff.append({'index': k, 'error': str(exc)})
    print('P3_VS_CLASSICAL_TEST_ZIP_SCREEN',
          'pairs=', pairs_present, 'member_metadata_equal=', zip_metadata_equal)
    for difference in sample_diff:
        print('P3_VS_CLASSICAL_ZIP_DIFFERENCE', json.dumps(difference, ensure_ascii=False)[:1600])
    notes.append('P3 sealed_references/labels 2000 NPZ withheld pending scientific equivalence assessment; archive member CRC/size screening is not a substitute for a scientific equality test.')

    # These specific P3 TSV are absent from the Mac inventory of 20 November.
    chosen['P3_METADATA'] = [
        'atlas/EXPERT_SUMMARY_50.tsv',
        'sealed_references/sealed_test2000_v1/REFERENCE_INVENTORY.tsv',
    ]
    chosen['HOME_SCRIPTS'] = list(SCRIPTS)

    groups = []
    records = []
    print('========== PREPARE / SHA256 SOURCE FILES ==========')
    for label, root in source_roots.items():
        paths = sorted(set(chosen[label]))
        if not paths:
            continue
        bytes_total = 0
        for rel in paths:
            r = Path(rel)
            if r.is_absolute() or '..' in r.parts:
                raise RuntimeError('STOP: unsafe relative path: ' + rel)
            p = root / r
            if not p.is_file() or not is_within(p, root):
                raise RuntimeError('STOP: source file missing or external link: ' + str(p))
            if p.is_symlink():
                raise RuntimeError('STOP: symbolic link in input: ' + str(p))
            n = p.stat().st_size
            dig = sha256(p)
            frozen = expected.get((label, rel))
            if frozen is not None and dig != frozen:
                raise RuntimeError('STOP: frozen SHA mismatch: ' + str(p))
            bytes_total += n
            records.append({
                'group': label, 'relative': rel, 'bytes': n, 'sha256': dig,
                'destination': label + '/' + rel,
            })
        groups.append({'group': label, 'source_root': str(root), 'file_count': len(paths), 'bytes': bytes_total})
        print(f'SOURCE_SHA_PASS {label} {len(paths)} files {bytes_total} bytes')

    # Output manifests only after all frozen scientific inputs have passed checks.
    out.mkdir(parents=False)
    payload = {
        'format': VERSION,
        'generated_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'stage_name': 'incoming_JZ_20261120_V2',
        'groups': groups, 'files': records, 'notes': notes,
        'verification': 'SHA256 must be rechecked on Mac after transfer',
    }
    (out / 'TRANSFER_MANIFEST.json').write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n')
    for label, root in source_roots.items():
        paths = sorted(set(chosen[label]))
        if paths:
            (out / (label + '.lst')).write_text('\n'.join(paths) + '\n')
    with (out / 'TRANSFER_MANIFEST.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=('group', 'relative', 'bytes', 'sha256', 'destination'))
        writer.writeheader()
        writer.writerows(records)
    print('========== PLAN COMPLETE ==========')
    print('FILES', len(records), 'BYTES', sum(r['bytes'] for r in records))
    print('P3_INFERENCE_ATLAS_WEIGHTS', len(chosen['P3_ATLAS_WEIGHTS']))
    print('P12_FROZEN_MODELS', len(chosen['P12_BEST_MODELS']))
    print('P3_SEALED_PROFILE_DUPLICATION_STATUS', 'UNDETERMINED_NOT_TRANSFERRED')
    print('MANIFEST_DIR', out)
    print('KH_SUB_TRANSFER_V2_SOURCE_SHA_PASS')



def transfer(manifest, stage, host, dry_run=False):
    """Run rsync on Mac using the exact precomputed file lists, never overwrite."""
    planfile = Path(manifest)
    payload = json.loads(planfile.read_text())
    if payload.get('format') != VERSION:
        raise RuntimeError('STOP: unsupported transfer manifest')
    if Path(stage).name != payload.get('stage_name'):
        raise RuntimeError('STOP: wrong stage directory name')
    if not re.fullmatch(r'[A-Za-z0-9._@-]+', host):
        raise RuntimeError('STOP: invalid SSH hostname')
    for group in payload['groups']:
        label = group['group']
        source = group['source_root']
        listed = planfile.parent / (label + '.lst')
        if not listed.is_file():
            raise RuntimeError('STOP: missing file list: ' + str(listed))
        # Cross-check manifest and corresponding rsync file-list before copying.
        wanted = sorted(r['relative'] for r in payload['files'] if r['group'] == label)
        actual = sorted(listed.read_text().splitlines())
        if actual != wanted:
            raise RuntimeError('STOP: file-list does not match manifest: ' + label)
        dest = Path(stage) / label
        if not dry_run:
            dest.mkdir(parents=True, exist_ok=True)
        args = [
            'rsync', '-a', '--ignore-existing', '--stats',
            '--files-from=' + str(listed),
        ]
        if dry_run:
            args.append('--dry-run')
        args += [f'{host}:{source.rstrip("/")}/', str(dest) + '/']
        print(('DRY_RUN' if dry_run else 'TRANSFERRING'), label,
              group['file_count'], 'files', group['bytes'], 'bytes', flush=True)
        p = subprocess.run(args)
        if p.returncode != 0:
            raise RuntimeError(f'STOP: rsync failed for {label}, code={p.returncode}; no source files changed')
    print('TRANSFER_DRY_RUN_COMPLETE' if dry_run else 'TRANSFER_COMMANDS_COMPLETE_RUN_VERIFY_NEXT')


def verify(manifest, stage):
    payload = json.loads(Path(manifest).read_text())
    if payload.get('format') != VERSION:
        raise RuntimeError('STOP: unsupported transfer manifest')
    if Path(stage).name != payload.get('stage_name'):
        raise RuntimeError('STOP: wrong destination stage directory name')
    by_group = defaultdict(lambda: [0, 0])
    problems = []
    for rec in payload['files']:
        p = Path(stage) / rec['destination']
        if not p.is_file():
            problems.append(('MISSING', rec['destination']))
        elif p.stat().st_size != rec['bytes']:
            problems.append(('SIZE_MISMATCH', rec['destination']))
        elif sha256(p) != rec['sha256']:
            problems.append(('SHA_MISMATCH', rec['destination']))
        else:
            by_group[rec['group']][0] += 1
            by_group[rec['group']][1] += rec['bytes']
    for group, values in sorted(by_group.items()):
        print('MAC_SHA_PASS', group, values[0], 'files', values[1], 'bytes')
    for kind, dest in problems[:20]:
        print(kind, dest)
    if problems:
        raise RuntimeError(f'STOP: {len(problems)} missing or invalid files (first 20 above)')
    print('KH_SUB_TRANSFER_V2_MAC_SHA_PASS', len(payload['files']), 'files')
    print('VERIFY_NOTE: P3 sealed 2000 NPZ remain pending equivalence review; not in transfer.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='command', required=True)
    subs.add_parser('prepare', help='Run on Jean Zay')
    t = subs.add_parser('transfer', help='Run non-overwriting rsync on Mac')
    t.add_argument('--manifest', required=True)
    t.add_argument('--stage', required=True)
    t.add_argument('--host', default='usv13rn@jean-zay.idris.fr')
    t.add_argument('--dry-run', action='store_true')
    v = subs.add_parser('verify', help='Run on Mac after rsync')
    v.add_argument('--manifest', required=True)
    v.add_argument('--stage', required=True)
    args = parser.parse_args()
    if args.command == 'prepare':
        prep()
    elif args.command == 'transfer':
        transfer(args.manifest, args.stage, args.host, args.dry_run)
    else:
        verify(args.manifest, args.stage)


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Read-only input preflight for a NEW supersonic KH reference campaign.

No solver, training, modal reconstruction, subsonic file access, or edits to
existing repository contents. Standard-library-only. Produces an independent
versioned planning/report directory outside the repository.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
from collections import Counter, defaultdict
from datetime import datetime, timezone
from zipfile import ZipFile, ZIP_DEFLATED

SOURCE_FILES = {
    "dense_campaign_solver": "Part_II/code/scripts/evaluation/run_dense_supersonic_campaign.py",
    "convergence_audit": "Part_II/code/scripts/evaluation/run_dense_supersonic_convergence_audit.py",
    "modal_reconstruction": "Part_II/code/scripts/shooting/solve_reconstruct_dense_supersonic_modes.py",
    "asymptotic_conventions": "Part_II/code/scripts/evaluation/test_kappa_q_modulus_reconstruction.py",
    "production_configuration": "Part_II/code/configs/production/classical/dense_supersonic_campaign_config.json",
    "historical_freeze": "Part_II/assets/classic_supersonic/json/pinn_direct/dense_kappa_q_campaign_v1_FINAL_FREEZE/freeze_metadata.json",
    "historical_convergence": "Part_II/assets/classic_supersonic/json/modal_reconstruction/provenance/convergence_summary.json",
    "spectral_csv": "Part_II/assets/classic_supersonic/csv/supersonic_general/dense_kappa_q_campaign_v1_FINAL_FULL_BRANCH_ASSETS/table_classical_supersonic_final_spectral_reference.csv",
    "final_reference_csv": "Part_II/assets/classic_supersonic/csv/modal_reconstruction/dense_kappa_q_campaign_v1_FINAL_FULL_BRANCH_ASSETS/table_classical_supersonic_final_reference.csv",
    "final_modes_index_csv": "Part_II/assets/classic_supersonic/csv/modal_reconstruction/dense_kappa_q_campaign_v1_FINAL_FULL_BRANCH_ASSETS/table_classical_supersonic_final_modes_index.csv",
}
BLOCKED_HISTORY = [(1.50, .270), (1.60, .255), (1.75, .235)]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open('r', newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def csv_write(path: Path, fields: list[str], rows: list[dict]) -> None:
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', required=True, type=Path)
    ap.add_argument('--out-root', required=True, type=Path)
    args = ap.parse_args()
    root = args.root.expanduser().resolve()
    out_root = args.out_root.expanduser().resolve()
    if not (root / 'Part_II' / 'code').is_dir():
        raise SystemExit('[ERREUR] --root ne pointe pas vers le dépôt Part_II attendu.')
    if out_root == root or root in out_root.parents:
        raise SystemExit('[ERREUR] La sortie doit rester HORS du dépôt scientifique.')
    # Subsonic is intentionally excluded by a fixed allowlist.
    paths = {k: root / v for k, v in SOURCE_FILES.items()}
    missing = [(k, str(p)) for k, p in paths.items() if not p.is_file()]
    if missing:
        print('Fichiers attendus absents :')
        for k, p in missing: print(' -', k, p)
        raise SystemExit('[ERREUR] Préflight non exécuté ; aucun calcul lancé.')

    now = datetime.now(timezone.utc)
    stamp = now.strftime('%Y%m%d_%H%M%S')
    output = out_root / f'KH_SUP_REF2000_PREFLIGHT_V1_{stamp}'
    output.mkdir(parents=True, exist_ok=False)

    config = json.loads(paths['production_configuration'].read_text(encoding='utf-8'))
    historic = json.loads(paths['historical_convergence'].read_text(encoding='utf-8'))
    existing = read_csv(paths['final_reference_csv'])
    spectral = read_csv(paths['spectral_csv'])
    modal_index = read_csv(paths['final_modes_index_csv'])
    fail_msgs = []
    if len(existing) != 895: fail_msgs.append(f'Expected historical 895 rows; found {len(existing)}')
    if len(spectral) != len(existing): fail_msgs.append('Spectral/reference count mismatch')
    if len(modal_index) != len(existing): fail_msgs.append('Modal index/reference count mismatch')

    coords, by_mach, filtered = set(), defaultdict(list), []
    invalid = 0
    for row in existing:
        try:
            M = float(row['Mach']); a = float(row['alpha'])
            cr = float(row['cr']); ci = float(row['ci'])
            residual = float(row['residual_norm'])
            if not all(math.isfinite(v) for v in (M, a, cr, ci, residual)):
                raise ValueError('nonfinite')
        except (ValueError, KeyError):
            invalid += 1; continue
        key = (round(M, 11), round(a, 11))
        if key in coords: fail_msgs.append(f'Duplicate coordinate: {key}')
        coords.add(key)
        by_mach[round(M, 6)].append((a, ci, residual))
        filtered.append(dict(
            Mach=f'{M:.10g}', alpha=f'{a:.12g}', cr=f'{cr:.16g}',
            ci=f'{ci:.16g}', residual_norm=f'{residual:.9g}',
            reference_subset=row.get('reference_subset',''),
            mode_status=row.get('mode_status',''),
            mode_available=row.get('mode_available',''),
            near_historical_convergence_failure=str(any(abs(M-m)<1e-10 and abs(a-x)<1e-10 for m,x in BLOCKED_HISTORY)),
            preliminary_only='TRUE',
        ))
    if invalid: fail_msgs.append(f'{invalid} invalid historical rows')
    csv_write(output/'02_HISTORICAL_REFERENCE_POINTS.csv',
              ['Mach','alpha','cr','ci','residual_norm','reference_subset','mode_status',
               'mode_available','near_historical_convergence_failure','preliminary_only'], filtered)

    levels = []
    for i in range(41):
        # 41 equally spaced levels, exactly 2000 slots: 32*49 + 9*48.
        M = 1.0 + i * 0.025
        nslots = 48 if i % 5 == 0 else 49
        vals = by_mach.get(round(M, 6), [])
        levels.append(dict(
            mach_index=i, Mach=f'{M:.3f}', planned_quota=nslots,
            historical_points=len(vals),
            historical_alpha_min=(f'{min(v[0] for v in vals):.8g}' if vals else ''),
            historical_alpha_max=(f'{max(v[0] for v in vals):.8g}' if vals else ''),
            neutral_alpha_to_determine='YES',
            status='GEOMETRY_NOT_FROZEN',
            note=('SONIC_ENDPOINT_REQUIRES_SEPARATE_VALIDATION' if i==0 else
                  'M2_ENDPOINT_REQUIRES_BRANCH_DISCOVERY' if i==40 else ''),
        ))
    assert sum(r['planned_quota'] for r in levels)==2000
    csv_write(output/'01_MACH_QUOTAS_DRAFT.csv',
              ['mach_index','Mach','planned_quota','historical_points',
               'historical_alpha_min','historical_alpha_max',
               'neutral_alpha_to_determine','status','note'], levels)

    checksums = []
    for label, path in paths.items():
        checksums.append(dict(role=label, relative_path=SOURCE_FILES[label],
                              sha256=sha256(path), bytes=path.stat().st_size))
    with (output/'03_READ_ONLY_INPUT_SHA256.tsv').open('w', encoding='utf-8') as f:
        f.write('role\trelative_path\tsha256\tbytes\n')
        for r in checksums:
            f.write(f"{r['role']}\t{r['relative_path']}\t{r['sha256']}\t{r['bytes']}\n")

    try:
        git = subprocess.run(['git','-C',str(root),'rev-parse','HEAD'],
                             capture_output=True, text=True, timeout=5)
        commit=git.stdout.strip() if git.returncode == 0 else 'unknown'
    except Exception:
        commit='unknown'

    summary = {
        'date_utc': now.isoformat(), 'root_read_only': str(root),
        'git_HEAD': commit, 'n_existing_reference_rows':len(existing),
        'n_existing_coords':len(coords), 'n_spectral_rows':len(spectral),
        'n_modal_index_rows':len(modal_index),
        'historical_subset_counts':dict(Counter(r.get('reference_subset','') for r in existing)),
        'historical_audit_status':historic.get('audit_status'),
        'historical_thresholds_and_passes':historic.get('criteria',{}),
        'planned_n_M':len(levels), 'planned_nominal_slots':2000,
        'planned_M_min':1.0, 'planned_M_max':2.0, 'planned_M_step':0.025,
        'geometry_frozen':False, 'solver_runs':0, 'modal_runs':0,
        'sources_modified':False, 'all_checks_passed':not fail_msgs,
        'preflight_issues':fail_msgs,
    }
    (output/'00_SUMMARY.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n', encoding='utf-8')
    (output/'04_GATES_AND_NEXT_STEPS.md').write_text(
        '# KH supersonic reference 2000 — certification gates\n\n'
        '**READ-ONLY PREFLIGHT; NO COMPUTATION WAS RUN.**\n\n'
        '## Blocker 1 — geometry\n'
        '- Mach levels are a **draft**: 41 levels from M=1.000 to M=2.000, step 0.025.\n'
        '- Quotas total exactly 2000; NOT 2000 certified eigenpairs.\n'
        '- Alpha coordinates remain unset pending per-M neutral-boundary and branch discovery.\n'
        '- Exact M=1 is the sonic boundary and needs special validation; M=2 must be checked.\n'
        '- Select only physically admissible eigenpairs on the selected continued branch.\n'
        '- If a layer cannot support its quota, redistribute only under a documented rule.\n\n'
        '## Gate A — spectral on EVERY retained coordinate\n'
        '- Independently rerun the 8 historical spectral settings (box: L20,L30,L40,L50;\n'
        '  integration: coarse/nominal/strict; matching: y=0.5,1,1.5).\n'
        '- For every rerun, require successful integration/optimization AND residual <= 1e-8.\n'
        '- |c(L40)-c(L50)| <= 1e-5; |c(nominal)-c(strict)| <= 1e-5;\n'
        '  max matching-location complex delta <= 1e-5.\n'
        '- Do not exclude failed reruns when computing maxima or acceptance fractions.\n'
        '- Record all 8 results, numerical configuration, status, and branch ID per point.\n'
        '- Check c_i>0 for unstable branch, plus neutral boundary separately.\n'
        '- Cross-check branch continuation in alpha and M, including eigenmode overlap.\n'
        '- Historical 51-point audit FAILED; no grandfathering of 770 results.\n\n'
        '## Gate B — modal on EVERY spectral-certified coordinate\n'
        '- After ALL target spectra are certified, reconstruct phase-gauged p and gamma on\n'
        '  coarse/nominal/strict spatial resolutions.\n'
        '- Reuse historic modal nominal-vs-strict aligned p relative L2 <= 0.005.\n'
        '- Independently check p,p\' matching, the ODE residual, far-field decay,\n'
        '  phase/gauge, finiteness and branch identity; freeze numeric thresholds\n'
        '  for these *additional* tests before large-scale production.\n'
        '- Only then form paired (M,alpha,cr,ci,mode) records.\n\n'
        '## Gate C — data hygiene\n'
        '- Read historical data only; create NEW versioned workspaces and outputs.\n'
        '- Preserve sealed test and all subsonic campaigns without reads or writes.\n'
        '- No PINN training until exactly 2000 distinct certified pairs and splits frozen.\n'
        '- Never silently relax a failing threshold; use documented targeted repair.\n\n'
        '## Reuse plan\n'
        f'- Historical rows found: {len(existing)} (spectral); subsets: '
        f"{dict(Counter(r.get('reference_subset','') for r in existing))}.\n"
        '- Reuse existing values as initial guesses, not as automatically accepted certificates.\n'
        '- Start with 3 known problem coordinates: M=1.50,a=0.270; '
        'M=1.60,a=0.255; M=1.75,a=0.235.\n'
        '- Calibration and repair can run locally first; production parallel per Mach on Jean Zay.\n',
        encoding='utf-8'
    )
    zpath = output.with_suffix('.zip')
    with ZipFile(zpath,'w',compression=ZIP_DEFLATED) as z:
        for item in sorted(output.iterdir()): z.write(item,arcname=item.name)
    print('READ-ONLY PREFLIGHT COMPLETE' if not fail_msgs else 'PREFLIGHT COMPLETED WITH WARNINGS')
    print('  legacy references:',len(existing),'unique coordinates:',len(coords))
    print('  historical audit status:',historic.get('audit_status'))
    print('  Mach levels:',len(levels),'planned slots:',sum(r['planned_quota'] for r in levels))
    print('  alpha geometry: NOT FROZEN')
    print('  failed checks:',len(fail_msgs))
    print('  report:',output)
    print('  UPLOAD THIS ZIP:',zpath)
    if fail_msgs: print('  problems:',fail_msgs)

if __name__=='__main__':
    main()

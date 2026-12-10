#!/usr/bin/env python3
"""Audit des isolignes de Blumen à M=1.1, sans interpolation ni extrapolation.

Entrée : CSV issu de la continuation V4 avec colonnes obligatoires alpha, cr, ci
         et optionnellement M. Une ligne doit exister à chaque alpha cible.
Ce seul audit ne certifie ni la branche ni la convergence spectrale/modale.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import sys

TARGETS = [
    {"alpha": 0.17363014, "component": "cr", "expected": 0.15, "required": True},
    {"alpha": 0.21760771, "component": "ci", "expected": 0.07, "required": True},
    {"alpha": 0.25334445, "component": "ci", "expected": 0.05, "required": True},
    {"alpha": 0.28808859, "component": "ci", "expected": 0.03, "required": False},
]

def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--csv', required=True, help='CSV V4: alpha,cr,ci[,M]')
    p.add_argument('--output', required=True, help='Nouveau rapport JSON, jamais écrasé')
    p.add_argument('--alpha-atol', type=float, default=1e-8, help='Tolérance de localisation alpha (aucune interpolation)')
    p.add_argument('--value-atol', type=float, default=1e-2, help='Tolérance stricte : erreur < value-atol')
    p.add_argument('--mach-atol', type=float, default=1e-8)
    p.add_argument('--check-optional', action='store_true', help='Exige aussi ci=0.03 à alpha=0.28808859')
    p.add_argument('--abs-cr-symmetry', action='store_true', help='Comparer |cr| aux isolignes positives UNIQUEMENT si la symétrie a été validée')
    return p.parse_args()

def finite_float(row, key, line):
    try:
        x = float(row[key])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f'Ligne CSV {line}: colonne {key!r} manquante ou invalide') from exc
    if not math.isfinite(x):
        raise ValueError(f'Ligne CSV {line}: {key} non fini')
    return x

def main():
    args = parse_args()
    if args.alpha_atol <= 0 or args.value_atol <= 0 or args.mach_atol <= 0:
        raise ValueError('Les tolérances doivent être strictement positives')
    infile = Path(args.csv)
    outfile = Path(args.output)
    if not infile.is_file():
        raise FileNotFoundError(infile)
    if outfile.exists():
        raise FileExistsError(f'Rapport existant : {outfile}; utiliser un chemin nouveau')
    points = []
    with infile.open(newline='', encoding='utf-8-sig') as file:
        reader = csv.DictReader(file)
        if not {'alpha','cr','ci'}.issubset(set(reader.fieldnames or [])):
            raise ValueError('Le CSV doit avoir les colonnes exactes : alpha, cr, ci (M facultatif)')
        for lineno,row in enumerate(reader,start=2):
            p = {key:finite_float(row,key,lineno) for key in ('alpha','cr','ci')}
            if 'M' in reader.fieldnames:
                p['M']=finite_float(row,'M',lineno)
                if abs(p['M'] - 1.1)>args.mach_atol:
                    raise ValueError(f'Ligne {lineno}: M={p["M"]}, hors M=1.1')
            p['line'] = lineno
            points.append(p)
    checks = []
    for target in TARGETS:
        required = target['required'] or args.check_optional
        near = [p for p in points if abs(p['alpha'] - target['alpha']) <= args.alpha_atol]
        check = dict(target)
        check['required'] = required
        check['matching_rows'] = len(near)
        if len(near)!=1:
            check['status'] = 'MISSING' if len(near)==0 else 'AMBIGUOUS_DUPLICATE'
            checks.append(check)
            continue
        pt = near[0]
        raw = pt[target['component']]
        evaluated = abs(raw) if target['component']=='cr' and args.abs_cr_symmetry else raw
        error=abs(evaluated - target['expected'])
        check.update({
            'measured': raw,
            'compared_value': evaluated,
            'absolute_error': error,
            'alpha_actual': pt['alpha'],
            'csv_line':pt['line'],
            'status': 'PASS' if error < args.value_atol else 'FAIL',
        })
        checks.append(check)
    success=all((not check['required']) or check['status']=='PASS' for check in checks)
    report={
        'audit':'BLUMEN_SUPERSONIC_CONTOUR_GEOMETRIC_V4',
        'mach':1.1,
        'input_csv':str(infile.resolve()),
        'n_csv_points':len(points),
        'alpha_tolerance':args.alpha_atol,
        'contour_absolute_tolerance':args.value_atol,
        'cr_comparison':'absolute value of cr (symmetry explicitly enabled)' if args.abs_cr_symmetry else 'signed cr',
        'checks':checks,
        'required_checks_pass':success,
        'scope':'CONTOUR AGREEMENT ONLY: spectral convergence, modal continuity, reverse continuation, and global branch identity must be audited separately',
    }
    outfile.parent.mkdir(parents=True,exist_ok=True)
    with outfile.open('x',encoding='utf-8') as f:
        json.dump(report,f,indent=2,ensure_ascii=False)
        f.write('\n')
    for c in checks:
        print(f"{c['status']:20s} {c['component']}={c['expected']:.3f} alpha={c['alpha']:.8f} "
              + (f"observed={c['measured']:.10f} error={c['absolute_error']:.8f}" if 'measured' in c else 'NO UNIQUE TARGET POINT'))
    print('Contours obligatoires:', 'PASS' if success else 'FAIL')
    print('Rapport :',outfile)
    return 0 if success else 2

if __name__=='__main__':
    try:
        sys.exit(main())
    except (OSError, ValueError) as exc:
        print('AUDIT ERROR:',exc,file=sys.stderr)
        sys.exit(3)

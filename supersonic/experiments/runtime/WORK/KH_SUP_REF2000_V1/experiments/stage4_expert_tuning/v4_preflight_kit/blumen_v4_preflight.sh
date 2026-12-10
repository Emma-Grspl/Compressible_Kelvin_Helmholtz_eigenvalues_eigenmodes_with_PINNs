#!/usr/bin/env bash
# Collecte non destructive des interfaces V1-V3 pour construire V4 sur Jean Zay.
# À lancer avec: bash blumen_v4_preflight.sh
# Ne soumet aucun job et ne modifie aucune baseline ni REF2000.

if [ -z "${WORK:-}" ]; then
  echo 'ERREUR: la variable $WORK est absente. Chargez votre environnement Jean Zay.' >&2
  exit 2
fi
ROOT="$WORK/KH_SUP_REF2000_V1"
S4="$ROOT/experiments/stage4_expert_tuning"
SRC="$S4/tools"
DEST="$S4/classical_A2_Blumen_extension_v4"
STAMP="$(date +%Y%m%dT%H%M%S)_$$"
RUN="$DEST/preflight_$STAMP"
BUNDLE="$DEST/V4_INPUTS_$STAMP.tar.gz"

for d in "$ROOT" "$S4" "$SRC"; do
  if [ ! -d "$d" ]; then
    echo "ERREUR: répertoire requis absent : $d" >&2
    exit 2
  fi
done

for s in blumen_continuation_v1.py blumen_reverse_sym_v2.py blumen_modal_continuity_v3.py; do
  if [ ! -f "$SRC/$s" ]; then
    echo "ERREUR: script requis absent : $SRC/$s" >&2
    exit 2
  fi
done

if [ -e "$RUN" ] || [ -e "$BUNDLE" ]; then
  echo "ERREUR: cible déjà existante ; aucun écrasement : $RUN" >&2
  exit 2
fi
mkdir -p "$RUN/scripts" "$RUN/reports" "$RUN/validation" || { echo 'ERREUR: mkdir impossible' >&2; exit 2; }

cat > "$RUN/V4_SCIENTIFIC_CONTRACT.json" <<'JSON'
{
  "experiment": "classical_A2_Blumen_extension_v4",
  "mach": 1.1,
  "start_alpha_nominal": 0.160064027807,
  "start_complex_eigenvalue": "READ EXACT FULL PRECISION FROM 01_CONTINUATION.json; DO NOT USE ROUNDED HANDOFF VALUES",
  "start_source": "classical_A2_Blumen_continuation_v1/01_CONTINUATION.json",
  "direction": "strictly increasing alpha",
  "required_contour_checks": [
    {"alpha": 0.17363014, "component": "cr", "contour_value": 0.15},
    {"alpha": 0.21760771, "component": "ci", "contour_value": 0.07},
    {"alpha": 0.25334445, "component": "ci", "contour_value": 0.05}
  ],
  "optional_contour_check": {"alpha": 0.28808859, "component": "ci", "contour_value": 0.03},
  "contour_absolute_tolerance": 0.01,
  "requirements": [
    "Use exact V1 eigenvalue as starting value",
    "Never initialize from REF2000",
    "Preserve strict historical spectral and modal tolerances",
    "Adaptive continuation and independent resolution convergence",
    "Reconstruct modes and compare consecutive phase-invariant overlaps",
    "Validate reverse continuation; apply c -> -conj(c) symmetry only if justified",
    "Stop and report unresolved branch changes",
    "SHA256 original scripts, copies, inputs and outputs",
    "Never mutate frozen baselines, original REF2000, or sealed test",
    "No new PINN GPU training before branch qualification"
  ],
  "status": "PREPARATION ONLY; NOT A NUMERICAL CONTINUATION OR BRANCH CERTIFICATION"
}
JSON

printf 'Source original | copied file | SHA256 original | bytes\n' > "$RUN/SOURCE_MANIFEST.txt"
for s in blumen_continuation_v1.py blumen_reverse_sym_v2.py blumen_modal_continuity_v3.py; do
  f="$SRC/$s"
  if ! cp -p "$f" "$RUN/scripts/$s"; then
    echo "ERREUR: copie impossible : $f" >&2
    exit 3
  fi
  printf '%s | %s | %s | %s\n' "$f" "scripts/$s" "$(sha256sum "$f" | awk '{print $1}')" "$(stat -c %s "$f" 2>/dev/null)" >> "$RUN/SOURCE_MANIFEST.txt"
done

REPORTS=(
  'classical_A2_Blumen_continuation_v1/01_CONTINUATION.json'
  'classical_A2_Blumen_continuation_v1/02_BRANCH_COMPARISON.json'
  'classical_A2_Blumen_reverse_sym_v2/01_REVERSE_CHECK.json'
  'classical_A2_Blumen_reverse_sym_v2/02_VERDICT.json'
  'classical_A2_Blumen_modal_continuity_v3/01_MODAL_CONTINUITY.json'
  'classical_A2_criticalC00_v1/03_REPORT.json'
)
for rel in "${REPORTS[@]}"; do
  f="$S4/$rel"
  if [ ! -f "$f" ]; then
    printf 'ABSENT: %s\n' "$f" >> "$RUN/SOURCE_MANIFEST.txt"
    continue
  fi
  bytes="$(stat -c %s "$f" 2>/dev/null)"
  if [ "${bytes:-0}" -gt 104857600 ]; then
    printf 'NON COPIÉ (>100MiB): %s, %s octets, SHA256 %s\n' "$f" "$bytes" "$(sha256sum "$f" | awk '{print $1}')" >> "$RUN/SOURCE_MANIFEST.txt"
    continue
  fi
  out="$RUN/reports/${rel//\//__}"
  if cp -p "$f" "$out"; then
    printf '%s | %s | %s | %s\n' "$f" "reports/$(basename "$out")" "$(sha256sum "$f" | awk '{print $1}')" "$bytes" >> "$RUN/SOURCE_MANIFEST.txt"
  else
    printf 'COPIE ÉCHOUÉE: %s\n' "$f" >> "$RUN/SOURCE_MANIFEST.txt"
  fi
done


# Conserver également le validateur géométrique V4 s’il est dans le même dossier.
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [ -f "$HERE/blumen_v4_contour_audit.py" ]; then
  cp -p "$HERE/blumen_v4_contour_audit.py" "$RUN/validation/blumen_v4_contour_audit.py" || \
    printf 'COPIE VALIDATEUR ÉCHOUÉE: %s\n' "$HERE/blumen_v4_contour_audit.py" >> "$RUN/SOURCE_MANIFEST.txt"
else
  printf 'VALIDATEUR NON PRÉSENT À CÔTÉ DU SCRIPT: %s\n' "$HERE/blumen_v4_contour_audit.py" >> "$RUN/SOURCE_MANIFEST.txt"
fi

python3 - "$RUN" <<'PY' > "$RUN/INTERFACES_AND_JSON_STRUCTURE.txt" 2>&1
from pathlib import Path
import ast, json, sys
p=Path(sys.argv[1])
print('=== V1 V2 V3: SOURCE INTERFACES ===')
for f in sorted((p/'scripts').glob('*.py')):
    print('\n###',f.name)
    try:
        src=f.read_text(encoding='utf-8')
        tree=ast.parse(src)
    except Exception as e:
        print('Cannot parse:',repr(e));continue
    print('Lines:',len(src.splitlines()))
    for node in tree.body:
        if isinstance(node,(ast.Import,ast.ImportFrom)):
            print('IMPORT',ast.get_source_segment(src,node) or type(node).__name__)
        elif isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)):
            h=ast.get_source_segment(src,node)
            head=h.splitlines()[0] if h else node.name
            print('TOP',node.lineno,head[:240])
        elif isinstance(node,ast.If):
            expr=ast.get_source_segment(src,node.test)
            if expr and '__name__' in expr:
                print('MAIN_GUARD',node.lineno,expr)
    for node in ast.walk(tree):
        if isinstance(node,ast.Call):
            fn=ast.get_source_segment(src,node.func) or ''
            if fn.endswith('.add_argument'):
                arg=ast.get_source_segment(src,node) or ''
                print('ARG',node.lineno, arg.replace('\n',' ')[:320])
print('\n=== JSON STRUCTURE (bounded preview) ===')
def brief(o,depth=0):
    if depth>3:return f'<{type(o).__name__}>'
    if isinstance(o,dict):
        return {k:brief(v,depth+1) for k,v in list(o.items())[:35]}
    if isinstance(o,list):
        return {'type':'list','len':len(o),'first':brief(o[0],depth+1) if o else None,'last':brief(o[-1],depth+1) if len(o)>1 else None}
    if isinstance(o,str):return o[:120]+' ...' if len(o)>120 else o
    return o
for f in sorted((p/'reports').glob('*.json')):
    print('\n###',f.name)
    try:
        data=json.loads(f.read_text(encoding='utf-8'))
        s=json.dumps(brief(data),ensure_ascii=False,indent=2,default=str)
        print(s[:16000])
    except Exception as e:print('Could not parse:',repr(e))
PY

# Inventaire local informatif (aucun lancement de solveur).
{
  echo '=== LOCAL S4 PYTHON FILES ==='
  find "$SRC" -maxdepth 1 -type f -name '*.py' -printf '%f\n' | sort
  echo '=== ENVIRONMENT ==='
  python3 --version 2>&1
  echo '=== PWD and paths ==='
  pwd
  printf 'ROOT=%s\nS4=%s\n' "$ROOT" "$S4"
} > "$RUN/ENVIRONMENT.txt" 2>&1

(
  cd "$RUN" || exit 1
  find . -type f ! -name 'SNAPSHOT_SHA256.txt' -print0 | sort -z | xargs -0 -r sha256sum > "SNAPSHOT_SHA256.txt"
)
chmod a-w "$RUN/scripts/"*.py 2>/dev/null || true
if ! tar -C "$RUN" -czf "$BUNDLE" .; then
  echo 'ERREUR: création de archive impossible' >&2
  exit 4
fi

printf '\n=== PRÉFLIGHT V4 PRÉPARÉ ===\n'
printf 'Dossier : %s\nArchive à transférer et joindre à la conversation : %s\n' "$RUN" "$BUNDLE"
printf 'SHA256 archive : %s\n' "$(sha256sum "$BUNDLE")"
printf '\nAucun job soumis. Aucune référence figée modifiée.\n'

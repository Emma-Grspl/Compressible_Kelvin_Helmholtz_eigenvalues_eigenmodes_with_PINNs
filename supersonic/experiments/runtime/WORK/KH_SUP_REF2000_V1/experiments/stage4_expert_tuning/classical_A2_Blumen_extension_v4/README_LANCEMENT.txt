KIT V4 — PROLONGEMENT CLASSIQUE SUR JEAN ZAY
==========================================

Ce kit est une experience CPU, NON un entrainement PINN/GPU.
Source technique : V1/V2/V3 verifies par SHA256; seul le code V4 est nouveau.
Baseline Stage3, donnees Blumen et REF2000 restes inchanges.

1. MAC : uploader
-----------------
scp "$HOME/Downloads/blumen_v4_execution_kit.zip" jeanzay:~/
ssh jeanzay

2. JEAN ZAY, SHELL INTERACTIF : installer sans ecraser
------------------------------------------------------
echo "WORK=$WORK"
S4="$WORK/KH_SUP_REF2000_V1/experiments/stage4_expert_tuning"
EXP="$S4/classical_A2_Blumen_extension_v4"
OUT="$EXP/run_required_v4_20261022_01"
if [ -z "$WORK" ] || [ ! -d "$S4" ]; then
    echo '[STOP] WORK ou stage4 introuvable'
else
    mkdir -p "$EXP" &&
    unzip -n "$HOME/blumen_v4_execution_kit.zip" -d "$EXP" &&
    python "$EXP/blumen_extension_v4.py" --s4 "$S4" --out "$OUT" --prepare &&
    python "$EXP/blumen_extension_v4.py" --s4 "$S4" --out "$OUT" --preflight
fi

3. JEAN ZAY : soumission APRES que la preparation est OK
-------------------------------------------------------
mkdir -p "$OUT/logs"
JOB=$(sbatch --parsable \
    --output="$OUT/logs/%x-%j.out" \
    --error="$OUT/logs/%x-%j.err" \
    --export=ALL,V4_S4="$S4",V4_OUT="$OUT",V4_SCRIPT="$EXP/blumen_extension_v4.py" \
    "$EXP/submit_blumen_v4_cpu.sbatch")
if [ -n "$JOB" ]; then
    echo "JOB=$JOB"; printf '%s\n' "$JOB" > "$OUT/SLURM_JOB_ID.txt"
fi

4. SUIVI
--------
JOB=$(cat "$OUT/SLURM_JOB_ID.txt")
squeue -j "$JOB" -o '%.18i %.12P %.20j %.2t %.12M %.40R'
sacct -X -j "$JOB" --format=JobID,JobName,State,ExitCode,Elapsed
ls -lh "$OUT/logs"
tail -n 80 "$OUT"/logs/*.out
tail -n 60 "$OUT"/logs/*.err

5. RESULTATS
------------
python - "$OUT" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1])
for fn in ('01_FORWARD.json','02_REVERSE.json','03_FINAL_AUDIT.json'):
    f=p/fn
    if f.exists():
        d=json.loads(f.read_text())
        print(fn,'status=',d.get('status'))
        if fn=='03_FINAL_AUDIT.json':
            for x in d['comparisons']:
                print(' ',x['id'],x['status'],'alpha',x['alpha'],'erreur',x.get('absolute_error'))
    else: print(fn,'ABSENT')
PY
cat "$OUT/04_SHA256_PROVENANCE.txt" | tail -20

6. AUDIT GEOMETRIQUE INDEPENDANT
--------------------------------
# Sans extrapolation, necessite la presence des cibles alpha dans le CSV.
python "$EXP/blumen_v4_contour_audit.py" \
    --csv "$OUT/01_FORWARD.csv" \
    --output "$OUT/05_CONTOUR_AUDIT_MANUEL.json"

Le job produit deja automatiquement 05_CONTOUR_AUDIT_INDEPENDENT.json.

7. RAPATRIER LES RESULTATS POUR ANALYSE
---------------------------------------
# Sur MAC, dans un nouveau terminal :
# Remplacer cette commande par le chemin effectif (display: echo "$OUT") :
scp -r jeanzay:/lustre/fswork/projects/rech/fdb/usv13rn/KH_SUP_REF2000_V1/experiments/stage4_expert_tuning/classical_A2_Blumen_extension_v4/run_required_v4_20261022_01 "$HOME/Downloads/"

IMPORTANT
---------
- Chaque action produit des fichiers exclusifs (pas d'ecrasement).
- Les racines historiques V1 sont lues, jamais recalculees.
- Le bilan fournit accord Blumen et convergence numerique SEPAREMENT.
- L'audit des isolignes ne suffit pas a certifier globalement Blumen.
- REF2000 original, Stage 3 figee et test scelle ne sont ni ecrits ni modifies.
- Pour une version optionnelle ci=0.03, utiliser un NOUVEAU OUT et --include-optional --prepare.

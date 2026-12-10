#!/bin/bash
#SBATCH --job-name=N720_FINAL_TEST2000
#SBATCH --account=fdb@cpu
#SBATCH --partition=cpu_p1
#SBATCH --cpus-per-task=8
#SBATCH --time=20:00:00

module load pytorch-gpu/py3/2.1.1 || exit 1

export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export MKL_NUM_THREADS=8

BASE="$WORK/C50_N720_BASELINE_FULL_MODAL_RELEASE_v1"
CAMPAIGN="C50_N720_SPECTRAL_MODAL_FULL_01"

cd "$BASE" || exit 1

echo "========== PREFLIGHT =========="
python -B scripts/preflight.py || exit 1

echo "========== CHECKS AVANT OUVERTURE TEST =========="

python -B - <<'PY' || exit 1
import hashlib
import json
from pathlib import Path

base = Path.cwd()
root = base / "runs/C50_N720_SPECTRAL_MODAL_FULL_01"
atlas = json.loads((root / "atlas/ATLAS.json").read_text())
manifest_path = (
    root / "sealed_references/sealed_test2000_v1/ACCEPTED_LABELS.json"
)

expected = (
    "99469ae5cbd89fc223769599585b647"
    "f7a1882ce22221e76ccd0bfba5b704683"
)

actual = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
assert actual == expected, "Accepted TEST SHA256 mismatch"

manifest = json.loads(manifest_path.read_text())
assert manifest["status"] == "EXPLICITLY_REVIEWED_ACCEPTANCE"
assert manifest["purpose"] == "SEALED_FINAL_EVALUATION"
assert len(manifest["labels"]) == 2000
assert len({x["test_id"] for x in manifest["labels"]}) == 2000
assert all("scientific_approval" in x for x in manifest["labels"])

assert len(atlas["models"]) == 50
assert len({x["chart"] for x in atlas["models"]}) == 50
assert all(x.get("sha256") for x in atlas["models"])

assert not (root / "final_evaluation").exists()

print("[PASS] 50 experts figés")
print("[PASS] 2000 références explicitement acceptées")
print("[PASS] Aucune évaluation finale précédente")
print("ACCEPTED_TEST_SHA256:", actual)
PY

echo "========== EVALUATION FINALE TEST 2000 =========="

python -B scripts/evaluate_final.py \
    --campaign "$CAMPAIGN" \
    --reference-snapshot sealed_test2000_v1 \
    --accepted-test-manifest-sha256 \
    99469ae5cbd89fc223769599585b647f7a1882ce22221e76ccd0bfba5b704683 \
    || exit 1

echo "========== RESULTATS =========="

cat "$BASE/runs/$CAMPAIGN/final_evaluation/SUMMARY.json" || exit 1

echo "[PASS] FINAL TEST 2000 EVALUATION FINISHED"

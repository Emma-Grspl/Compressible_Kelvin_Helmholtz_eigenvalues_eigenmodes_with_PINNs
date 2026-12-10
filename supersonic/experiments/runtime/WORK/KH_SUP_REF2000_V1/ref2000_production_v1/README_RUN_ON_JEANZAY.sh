# Readable convenience block. Execute these commands on Jean Zay, not on the Mac.
ROOT="$WORK/KH_SUP_REF2000_V1"
P1="$ROOT/p1_calibration_v1"
V5="$ROOT/p1_robust_reaudit_v5"
P2="$ROOT/p2_domain_scout_v1"
BLUMEN="$WORK/These_PINN_KH_RT/KH_RT_Blumen/supersonic"
REF="$ROOT/ref2000_production_v1"
SCRIPT="$REF/scripts/kh_sup_ref2000_production_v1.py"
export PYTHONDONTWRITEBYTECODE=1
python "$SCRIPT" --p1 "$P1" --v5 "$V5" --p2 "$P2" --blumen "$BLUMEN" --out "$REF" --prepare
python "$SCRIPT" --p1 "$P1" --v5 "$V5" --p2 "$P2" --blumen "$BLUMEN" --out "$REF" --preflight

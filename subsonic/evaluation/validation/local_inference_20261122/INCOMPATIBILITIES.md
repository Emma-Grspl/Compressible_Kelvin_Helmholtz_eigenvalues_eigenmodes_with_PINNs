# Incompatibilités et limites restantes

- `PASS` — Les 65 checkpoints sont lisibles, compatibles strictement avec leur architecture locale et produisent des sorties CPU finies.
- `PASS` — Les trois familles P3 sont routées par la règle réelle de l'atlas et reproduisent la décision figée des six seuils.
- `NOT_TESTED` — MPS n'est pas disponible dans ce processus (`is_built=True`, `is_available=False`) ; aucune conclusion de compatibilité MPS n'est formulée.
- `NOT_TESTED` — Les métriques modales P1/P2 ne sont pas recalculées : le fichier source historique `reconstruction_v2/kh_subsonic_pinn.py` requis par le validateur figé manque localement. Le canari spectral `ci` P1 utilise uniquement l'adaptation documentée du cas dégénéré vers l'alpha normalisé zéro, vérifiée par égalité exacte à la prédiction figée.
- `FAIL` — La suite native P1/P2 compte 7 tests réussis, 1 échec et 3 ignorés : le smoke test de backward demande implicitement la branche hybride sans fournir les ancres certifiées désormais obligatoires.
- `FAIL` — La suite native du snapshot P3 compte 12 tests réussis et 18 échecs : ses tests d'empaquetage attendent trois fichiers absents du snapshot (`configs/INDEX.tsv`, `data/ANCHORS_720_SPECTRAL_MODAL_COORDINATES.csv`, `provenance/EXTRACTED_SYMBOLS.tsv`). Cela n'empêche pas les 50 chargements stricts ni les trois inférences P3 portables.
- `PASS` — Les chemins Jean Zay relevés sont conservés comme provenance ; le validateur portable ne les utilise pas.
- Aucune inférence P3 complète, évaluation P4, classification, métrique figée, donnée ou checkpoint n'a été régénéré ou modifié.

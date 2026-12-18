# Audit des certificateurs numériques P4

**Date :** 2026-12-12  
**Racine :** `/Users/emma.grospellier/Documents/ARTICLE_KH`

## Conclusion

La certification **spectrale** C1 subsonique et la certification de racine supersonique partagent le même cœur et le même seuil de résidu. La certification **modale numérique** subsonique est une adaptation fixed-root à deux résolutions. Le score scientifique commun (S5/S8) reste une couche distincte. Il est donc justifié de dire « noyau de shooting harmonisé », mais pas « certificateurs intégralement identiques ».

## 1. Trois niveaux à ne pas confondre

| Niveau | Subsonique C1 | Supersonique nearest-anchor | Relation |
|---|---|---|---|
| racine numérique | résidu Riccati, borne non active, `c_r=0`, `c_i>floor` | même résidu, borne non active, `c_r>=0`, `c_i>floor` | même cœur, dimension adaptée |
| mode numérique | nominal/strict, 8 checks sans référence | reconstruction certifiée puis statut `EVALUATED` | reconstructeur apparenté, règles différentes |
| score scientifique | erreurs `c_i`, `alpha c_i`, pression/dérivée | S5 sur `(c_r,c_i)` puis S8 | seuils modaux harmonisés, score spectral différent par dimension |

## 2. Racine C1

Source subsonique : `subsonic/provenance/KH_SUB_P4_PROVENANCE_20261212_V1/extracted/code/kh_sub_shooting_1d.py`, SHA `d4e51272fa5eb70e4cd828c2b959e72c7f687435a3978474174ebed03bc1bad0`, lignes 106–215.

Une racine est certifiée si : résidu fini et `<=1e-8`, `c_i>1e-12`, `c_i<=1`, aucune borne locale active, `c_r==0`. `optimizer_success` est archivé mais n'est pas à lui seul la règle d'acceptation. Le résidu est réévalué après TRF.

Source supersonique commune : `supersonic/benchmarks/shooting/PIPELINE/p1_riccati_physical_v1.py`, SHA `655695d1fe44b2fd6094292cc587371674a7fc9029751d94943135d93fcad8cf`, lignes 287–415. La règle analogue exige le même seuil, `c_i>floor`, `c_r>=0` et bornes `c_i` inactives. La borne globale y vaut `0.20`.

## 3. Huit checks modaux C1

Source : `subsonic/provenance/KH_SUB_P4_PROVENANCE_20261212_V1/extracted/code/kh_sub_modal_fixedroot_v1_1.py`, SHA `b7345620b58ed9a14c3bf07a7238897e5bf6afaf06539b4f804638bbc48e2118`, lignes 72–120.

1. `fixed_cr_zero` ;
2. `spectral_norm_le_1e-8` ;
3. mismatch gamma nominal `<=1e-6` ;
4. mismatch gamma strict `<=1e-6` ;
5. écart relatif L2 pression nominal/strict aligné `<=1e-3` ;
6. quatre exposants de décroissance positifs ;
7. amplitudes far-field nominales `<=1e-5` ;
8. amplitudes far-field strictes `<=1e-5`.

`provisional_modal_pass=all(checks)`. Les noms `provisional` et `v2_full_historical_certification=None` sont explicites dans la source : ces checks certifient la reconstruction C1, pas une identité avec tout le certificateur modal supersonique historique.

Le rapport `subsonic/experiments/results/p4/KH_SUB_P4_HARMONIZED_20261212_V1/02_P4/P4_FINAL_THREE_CHECKS_V1_20261210/FINAL_CHECKS_REPORT.json`, SHA `23e0ad667629eb423390935dec4c9d1427d4aad3177892a1e6fa99e22cb5f246`, a réconcilié les 22 581 enregistrements modaux C1 et leurs huit booléens. Les valeurs brutes de mismatch ont été revérifiées ; certaines valeurs far-field n'étaient conservées que sous forme de booléens pour la population complète. Le témoin `subsonic/provenance/KH_SUB_P4_PROVENANCE_20261212_V1/extracted/code/witness.py`, SHA `7319cd1b1e8722bb1a80ab5338b9653014ad7816f324dcec711f736806e4b8f2`, lignes 68–123, réintègre un échantillon déterministe à racines figées, pas les 22 581 cas.

## 4. Score scientifique modal

### Historique subsonique natif

`subsonic/experiments/results/p3/c50_all17_campaigns/C50_N680_N720_N800_SEED_REPRO_V1_20261107/N720/seed_3456/source/runtime/metrics.py`, SHA `5af966e80c8efc500bc62c822b949c3338088786aa6099ce1feedea8e5ae309f`, lignes 116–138 : masque natif à 2 % dans `|y|<=12`, et `20` déclenche des fallbacks. Le fichier voisin `scripts/evaluation_core.py`, SHA `b2215e0a322b0651c46d4d6f626313b7c1097f75ead44b66f885623b98615958`, lignes 26–41, applique un facteur complexe unique à `p` et à la dérivée physique.

### Grille commune

`closeout.py`, SHA `f2de1da6c863e0aedc8cf7eca5944070fbf13d74224b109f4879e9f070faf8a5`, lignes 144–164 : 241 points `[-12,12]`, seuil 2 % du maximum natif, minimum dur 32, `p_rel<=.35`, `p_overlap>=.9`, `q_overlap>=.8`. Aucune règle `20` n'est appliquée dans ce post-traitement.

`shooting_modal_fix1.py`, SHA `fe7d181e35e47cc1e6852f5dba0a4a8fd9377b6bd352c08c74d4963cdff196e7`, lignes 439–539, emploie la même grille et les mêmes seuils. Les overlaps de dérivée sont invariants à un facteur complexe commun ; l'écriture n'applique pas explicitement le facteur de pression à la dérivée, mais cela ne change pas la valeur absolue de l'overlap normalisé.

## 5. Score spectral

Le subsonique, avec `c_r=0`, exige pour `c_i` : erreur absolue `<=.01`, erreur relative régularisée par `.05` `<=.1`, et `alpha|Delta c_i|<=.002`.

Le supersonique S5 ajoute les deux contraintes correspondantes sur `c_r`. Source : `supersonic/benchmarks/shooting/PIPELINE/score_roots_fix1.py`, SHA `7dd8f586f1f01544dedef0e56342ac1ade82dec90c91fa1caee9fa091343c417`, lignes 207–230.

## 6. Séparation numérique / scientifique

La racine et le mode sont produits sans référence. Le score scientifique est calculé ensuite. Côté subsonique, `closeout.py:181-214` classe d'abord `NO_CERTIFIED_ROOT`, charge le mode par hash, puis la référence. Côté supersonique, `shooting_modal_fix1.py:618-658` arrête le chronomètre de reconstruction avant de charger la référence.

## Décisions

| Affirmation | Décision |
|---|---|
| Même ODE, DOP853 et résidu complexe | **VALIDÉ** |
| Même TRF et même Jacobienne numérique | **VALIDÉ AVEC RÉSERVES** — dimension 1 contre 2 |
| Même seuil de racine `1e-8` | **VALIDÉ** |
| Huit checks C1 inspectables | **VALIDÉ** |
| Parité complète C1/S8 | **NON DÉMONTRÉE** |
| `min_count=20` contradictoire avec `32` | **INCOHÉRENT** comme affirmation : ce sont deux versions et rôles distincts |
| Absence de référence dans le solveur | **VALIDÉ** |

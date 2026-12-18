# Audit des 10 257 cas P4 initialement non scorables

**Date :** 2026-12-12  
**Conclusion :** la réserve est levée sur leur nature et leur dénominateur ; elle demeure sur la disponibilité locale de tous les profils bruts historiques.

## Réponse exacte

Les 10 257 lignes portent exclusivement le statut `REF_WINDOW_NOT_COVERED`. Elles possèdent une racine numériquement certifiée et une reconstruction modale C1. Elles n'étaient pas évaluables par le post-traitement commun initial parce que la grille native de la **référence classique** ne couvrait pas entièrement `[-12,12]`. Ce statut est testé avant le masque à 2 % et avant `n>=32` dans `closeout.py:144-154`.

Il n'existe dans cette population ni `MASK_LT32`, ni mode dégénéré, ni échec de reconstruction. Les 10 257 occurrences correspondent à 890 cibles TEST distinctes répétées dans les configurations concernées.

## Décomposition des 24 000 shootings

| État initial | Nombre | Interprétation |
|---|---:|---|
| `SCORED` | 12 324 | référence native couvre la grille commune |
| `REF_WINDOW_NOT_COVERED` | 10 257 | mode numérique présent, support de référence insuffisant |
| `NO_CERTIFIED_ROOT` | 1 419 | aucun mode C1 à scorer |
| **Total** | **24 000** | exhaustif |

Par méthode : PINN-seeded possède 18 000 racines/modes ; random en possède 4 581 sur 6 000. Total : 22 581 racines et reconstructions C1.

Parmi les 12 324 immédiatement scorables, 12 314 sont des succès conjoints et 10 échouent le critère spectral. Les 10 257 cas initialement non scorables ont ensuite été rescored grâce à 890 références dérivées fixed-root et passent tous sans changement. Résultat final : `12 314 + 10 257 = 22 571` succès ; `1 419 + 10 = 1 429` non-succès.

## Sources vérifiées

- `subsonic/experiments/results/p4/KH_SUB_P4_HARMONIZED_20261212_V1/02_P4/P4_PROTOCOL_CLOSEOUT_V1_20261211/02_MODAL_COMMON/COMMON_MODE_METRICS_24000.csv`, SHA `83a38c1bad505d62c1ec576f8bc8554d6197f0ed626afd45999845c7763d98c7` ;
- `subsonic/experiments/results/p4/KH_SUB_P4_HARMONIZED_20261212_V1/02_P4/P4_PROTOCOL_CLOSEOUT_V1_20261211/02_MODAL_COMMON/UNSCORABLE_MODES.csv`, SHA `eccff1e8bd715440176eb3c68b486fb549b70fe26101db9c13c4db501aa16d4c`, 10 257 lignes, une raison unique ;
- `subsonic/experiments/results/p4/KH_SUB_P4_HARMONIZED_20261212_V1/02_P4/P4_PROTOCOL_CLOSEOUT_V1_20261211/02_MODAL_COMMON/REPORT.json`, SHA `d5433ea2a63fea6bea80dfd4d96173ecf6e718c91e7b01a246772ce16655d6c9` ;
- source exécutée `subsonic/provenance/KH_SUB_P4_PROVENANCE_20261212_V1/extracted/code/closeout.py`, SHA `f2de1da6c863e0aedc8cf7eca5944070fbf13d74224b109f4879e9f070faf8a5`, lignes 144–239 ;
- `subsonic/experiments/results/p4/KH_SUB_P4_HARMONIZED_20261212_V1/02_P4/P4_REFERENCE_FIXEDROOT_EXTEND_V1_20261211/FULL/REFERENCE_EXTENSION_REPORT.json`, SHA `56326db05dfd5c43bfd635463ae3aedb2fdfe98502039ec0ca91062ca14fb871` : 890/890 PASS ;
- `subsonic/experiments/results/p4/KH_SUB_P4_HARMONIZED_20261212_V1/02_P4/P4_REFERENCE_FIXEDROOT_EXTEND_V1_20261211/FULL/SCORING_REPORT.json`, SHA `c5e2e1635d132eeaddd8f439c2011f23200d85eae5d2fe9c73eef5101177451d` ;
- `subsonic/experiments/results/p4/KH_SUB_P4_HARMONIZED_20261212_V1/02_P4/P4_REFERENCE_FIXEDROOT_EXTEND_V1_20261211/FULL/DERIVED_FULLGRID_SCORING_10257.csv`, SHA `b639b9bf1dbb455b3a13d2ed9834555636ff2dba7f4ab42ae7e23ef59fb92e38`, 10 257 lignes, zéro `joint_changed`.

## `20` contre `32`

`20` est un seuil de fallback de l'évaluation historique sur grille native. Si le masque à 2 % contient moins de 20 points, ce protocole élargit le masque à tous les points de `|y|<=12`, puis à tous les points finis. Source : `source/runtime/metrics.py:116-138`, SHA `5af966e80c8efc500bc62c822b949c3338088786aa6099ce1feedea8e5ae309f`.

`32` est une exigence dure du post-traitement commun sur 241 points, sans fallback. Source : `closeout.py:144-164`. Dans les 10 257 cas, le code retourne à la ligne 149, avant même de compter le masque : la cause n'est donc pas `n<32`.

## Dénominateurs et absence de biais identifié

Les taux historiques `17 991/18 000` et `4 580/6 000` n'ont pas retiré les 10 257 cas du dénominateur. Leur classification antérieure a été conservée au closeout initial lorsque `joint_common=None`, puis vérifiée après extension. Le rescoring ultérieur couvre les 10 257 occurrences et ne produit aucun changement. Aucun gonflement du taux par exclusion de ces cas n'est observé.

Ce contrôle ne transforme pas les 890 références dérivées en références natives : elles doivent rester identifiées comme intégrations modales à valeur propre figée. Il ne prouve pas non plus une frontière physique de stabilité.

## Données brutes

Les 22 581 profils étaient accessibles lors du closeout et ont été rehashés. La copie locale harmonisée ne contient pas un paquet autonome de ces 22 581 modes ; plusieurs chemins `/lustre` restent rompus. Les métriques finales et l'archive des 890 références dérivées sont locales. Il faut donc distinguer :

- **échec numérique** : 1 419 cas sans racine ;
- **support de référence initial insuffisant** : 10 257 cas ensuite rescored ;
- **champ brut local aujourd'hui** : non garanti pour toute la population.

## Verdict

| Question | Décision |
|---|---|
| Nature des 10 257 cas | **VALIDÉ** |
| Cohérence des dénominateurs | **VALIDÉ** |
| Rescoring final | **VALIDÉ** |
| Erreur due à `min_count=32` | **INCOHÉRENT** — le retour se produit avant le masque |
| Présence locale de tous les champs bruts | **NON DÉMONTRÉE** |

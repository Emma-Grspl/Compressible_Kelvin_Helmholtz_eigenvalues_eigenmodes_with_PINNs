# Audit de scorabilité modale P4

**Date :** 2026-12-12  
**Racine canonique :** `/Users/emma.grospellier/Documents/ARTICLE_KH`  
**Méthode :** lecture des artefacts archivés, recomptage des CSV et contrôle SHA-256. Aucun shooting, calcul classique, benchmark, entraînement ou reconstruction nouvelle n'a été exécuté.

## 1. Conclusion

La mention historique de **10 257 shootings non scorables** ne décrit ni 10 257 échecs numériques ni 10 257 champs absents au moment du closeout. Elle signifie `REF_WINDOW_NOT_COVERED` : une racine C1 et un champ numérique existaient, mais la référence classique native ne couvrait pas la grille commune de 241 points sur `[-12,12]` selon la règle `2 %`, `n>=32`.

Une étape postérieure a produit **890 références dérivées** par intégration à valeur propre figée, sans nouvelle recherche spectrale. Elle a rescored les **10 257** occurrences concernées : toutes passent le critère modal, toutes conservent leur classification conjointe, et aucun `joint_changed` n'est observé.

## 2. Décomposition exhaustive des 24 000 tentatives

| Population | Nombre | Racine C1 | Mode C1 | Score commun initial | Score commun final | Succès conjoint final |
|---|---:|---:|---:|---:|---:|---:|
| PINN-seeded | 18 000 | 18 000 | 18 000 | 9 990 | 18 000 | 17 991 |
| Random, trois seeds | 6 000 | 4 581 | 4 581 | 2 334 | 4 581 | 4 580 |
| **Total** | **24 000** | **22 581** | **22 581** | **12 324** | **22 581** | **22 571** |

Décomposition mutuellement exclusive finale :

- 1 419 `NO_CERTIFIED_ROOT` : véritable absence de racine certifiée ; aucun mode C1 à scorer ;
- 12 324 immédiatement scorables sur la grille commune : 12 314 succès conjoints et 10 échecs spectraux ;
- 10 257 initialement `REF_WINDOW_NOT_COVERED`, puis rescored avec les références dérivées : 10 257 succès conjoints, zéro changement ;
- total final : `12 314 + 10 257 = 22 571` succès, et `1 419 + 10 = 1 429` non-succès.

Les résultats publiés restent donc cohérents : PINN-seeded `17 991/18 000`, random `4 580/6 000`, soit `22 571/24 000`.

## 3. Preuves et champs porteurs

Le fichier initial `02_MODAL_COMMON/COMMON_MODE_METRICS_24000.csv` contient :

- 12 324 lignes `SCORED` ;
- 10 257 lignes `REF_WINDOW_NOT_COVERED` ;
- 1 419 lignes `NO_CERTIFIED_ROOT`.

Son SHA-256 est `83a38c1bad505d62c1ec576f8bc8554d6197f0ed626afd45999845c7763d98c7`. Le sous-ensemble `UNSCORABLE_MODES.csv`, SHA-256 `eccff1e8bd715440176eb3c68b486fb549b70fe26101db9c13c4db501aa16d4c`, contient exactement 10 257 lignes et une seule raison : `REF_WINDOW_NOT_COVERED`.

Chemins exacts :

- `subsonic/experiments/results/p4/KH_SUB_P4_HARMONIZED_20261212_V1/02_P4/P4_PROTOCOL_CLOSEOUT_V1_20261211/02_MODAL_COMMON/COMMON_MODE_METRICS_24000.csv` ;
- `subsonic/experiments/results/p4/KH_SUB_P4_HARMONIZED_20261212_V1/02_P4/P4_PROTOCOL_CLOSEOUT_V1_20261211/02_MODAL_COMMON/UNSCORABLE_MODES.csv` ;
- `subsonic/experiments/results/p4/KH_SUB_P4_HARMONIZED_20261212_V1/02_P4/P4_PROTOCOL_CLOSEOUT_V1_20261211/02_MODAL_COMMON/REPORT.json`, SHA-256 `d5433ea2a63fea6bea80dfd4d96173ecf6e718c91e7b01a246772ce16655d6c9`.

Le rescoring ultérieur est porté par :

- `subsonic/experiments/results/p4/KH_SUB_P4_HARMONIZED_20261212_V1/02_P4/P4_REFERENCE_FIXEDROOT_EXTEND_V1_20261211/FULL/REFERENCE_EXTENSION_REPORT.json`, SHA-256 `56326db05dfd5c43bfd635463ae3aedb2fdfe98502039ec0ca91062ca14fb871`, statut `890/890 PASS` ;
- `subsonic/experiments/results/p4/KH_SUB_P4_HARMONIZED_20261212_V1/02_P4/P4_REFERENCE_FIXEDROOT_EXTEND_V1_20261211/FULL/SCORING_REPORT.json`, SHA-256 `c5e2e1635d132eeaddd8f439c2011f23200d85eae5d2fe9c73eef5101177451d` ;
- `subsonic/experiments/results/p4/KH_SUB_P4_HARMONIZED_20261212_V1/02_P4/P4_REFERENCE_FIXEDROOT_EXTEND_V1_20261211/FULL/DERIVED_FULLGRID_SCORING_10257.csv`, SHA-256 `b639b9bf1dbb455b3a13d2ed9834555636ff2dba7f4ab42ae7e23ef59fb92e38`, 10 257 lignes, `joint_changed=0` partout.

**Statut : vérifié directement.**

## 4. Masque initial `20` et masque commun `32`

Il ne s'agit pas de deux valeurs concurrentes dans un même protocole.

### 4.1 Évaluation historique native

`subsonic/experiments/results/p3/c50_all17_campaigns/C50_N680_N720_N800_SEED_REPRO_V1_20261107/N720/seed_3456/source/runtime/metrics.py`, SHA-256 `5af966e80c8efc500bc62c822b949c3338088786aa6099ce1feedea8e5ae309f`, lignes 116–138 :

1. masque natif `|y|<=12` et `|p_ref| >= 0.02 max(|p_ref|)` ;
2. si moins de 20 points, fallback vers tous les points `|y|<=12` ;
3. si encore moins de 20, fallback vers tous les `y` finis.

Ainsi, **20 est un seuil de déclenchement de fallback**, pas un rejet dur. `evaluation_core.py`, SHA-256 `b2215e0a322b0651c46d4d6f626313b7c1097f75ead44b66f885623b98615958`, lignes 26–41, évalue sur la grille native de chaque référence, calcule l'alignement depuis `p`, puis applique le même facteur à `p` et à la dérivée physique nommée `q` dans ces jeux.

### 4.2 Évaluation commune harmonisée

`subsonic/experiments/results/p4/KH_SUB_P4_HARMONIZED_20261212_V1/KH_SUB_P4_INFERENCE_REPRISE_V4/direct_common_actual_loader.py`, SHA-256 `730676fd22b74a20268c0584057da274cd4d4883772ed10be190d3b206982766`, lignes 14 et 31–44, impose une grille fixe de 241 points sur `[-12,12]`, interpole les références, applique le masque à 2 % et rejette si `n<32`, sans fallback.

Le code calcule le facteur complexe pour l'erreur relative de pression. L'overlap de la dérivée y est écrit sans multiplication explicite par ce facteur ; sa valeur absolue normalisée est toutefois invariant par multiplication complexe commune non nulle. Il ne faut donc pas prétendre que l'écriture du code est identique à la version historique, seulement que la métrique `q_overlap` est numériquement invariante à cet alignement.

**Statut : vérifié directement ; identité d'implémentation exclue.**

## 5. Comparaison avec le protocole supersonique

`supersonic/benchmarks/shooting/PIPELINE/shooting_modal_fix1.py`, SHA-256 `fe7d181e35e47cc1e6852f5dba0a4a8fd9377b6bd352c08c74d4963cdff196e7` :

- lignes 439–454 : reconstruction puis interpolation sur 241 points `[-12,12]` ;
- lignes 460–499 : interpolation de la référence et masque `|p_ref,interp| >= 0.02 max(|p_ref,natif|)`, avec `n>=32` ;
- lignes 501–538 : `p_rel_l2<=0.35`, `p_overlap>=0.90`, `dp_overlap>=0.80` ;
- lignes 618–658 : la référence est chargée après la reconstruction ; le chronomètre modal s'arrête avant le scoring de référence.

La grille et les seuils finaux sont harmonisés. La provenance du maximum du masque reste légèrement différente : maximum natif explicite côté supersonique, maximum de la référence déjà interpolée dans le loader commun subsonique. Les certificateurs numériques ne sont pas prouvés identiques.

Les huit checks C1 subsoniques archivés sont : `fixed_cr_zero`, norme spectrale `<=1e-8`, deux mismatches gamma `<=1e-6`, écart de pression nominal/strict `<=1e-3`, exposants décroissants positifs, et amplitudes far-field nominale/stricte `<=1e-5`. `subsonic/experiments/results/p4/KH_SUB_P4_HARMONIZED_20261212_V1/02_P4/P4_FINAL_THREE_CHECKS_V1_20261210/FINAL_CHECKS_REPORT.json`, SHA-256 `23e0ad667629eb423390935dec4c9d1427d4aad3177892a1e6fa99e22cb5f246`, a réconcilié ces booléens pour 22 581 cas, mais ne permet pas de rejouer toutes les valeurs far-field brutes. Ce jeu n'est pas le certificateur S8 supersonique et ne doit pas être déclaré équivalent.

## 6. Disponibilité des champs bruts

- Au moment du closeout, les 22 581 champs shooting C1 étaient accessibles : le contrôle final les a rehashés et a recalculé les métriques.
- Dans la copie locale actuelle, la majorité des chemins de modes historiques sont des liens `/lustre` rompus. L'import contient 133 sauvegardes modales partielles et l'archive dérivée des 890 références, pas un paquet local autonome des 22 581 profils.
- Pour les 10 257 cas, les métriques finales et références dérivées nécessaires à la classification sont présentes ; une réévaluation locale intégrale des champs shooting n'est pas reproductible sans récupérer les fichiers de modes exacts.
- Les 18 000 modes directs ont été inférés et scorés lors du closeout direct final, mais le rapport précise qu'ils n'ont pas été persistés.

**Distinction importante :** « disponible pendant l'exécution historique » n'implique pas « présent aujourd'hui dans le dépôt local ».

## 7. Verdict de rédaction

Il est correct d'écrire que le protocole commun final classe `22 571/24 000` shootings comme succès conjoints, après extension de 890 références à valeur propre figée. Il est incorrect d'écrire que 10 257 shootings ont échoué, qu'ils n'avaient pas de mode numérique, ou qu'ils restent non scorables. Il faut qualifier les extensions comme **références dérivées pour le rescoring modal**, et non comme données classiques natives ni comme nouvelles racines.

# Rapport d'intégrité du repository commun Kelvin–Helmholtz

**Date :** 2026-12-12  
**Portée :** contrôles non destructifs de l'import P4 et audit de disponibilité des preuves nécessaires à l'article.

## 1. Résultat global

| Bloc | Statut | Résultat |
|---|---|---|
| Dépôt canonique | PASS | Unique `/Users/emma.grospellier/Documents/ARTICLE_KH` identifié. |
| TAR P4 | PASS | SHA-256 `eb6a5d785a14353967d1c56b916ff2e8bf5c720f3baa8b12d07eb12bbbf400da`; sidecar validé. |
| Copie P4 | PASS | 3 781 fichiers, 98 208 017 octets, 8 liens, zéro collision et zéro divergence. |
| Nombres pointwise P4 | PASS | 17 878/18 000, 17 991/18 000, 4 580/6 000 recomptés. |
| Nombres pointwise supersoniques | PASS | Direct 1 924/1 858/1 877 ; shooting PINN 5 854/6 000 ; random 3 079/6 000. |
| Reproductibilité P4 autonome | FAIL/RESERVE | Sources exactes C1, checkpoints de neuf atlas et cibles `/lustre` non toutes présentes. |
| Parité stricte du certificateur | REVIEW | Contradictions `min_count=20/32`, 10 257 shooting non scorables, certificateur complet non rejoué. |
| Timings inter-régimes | REVIEW | Périmètres différents ; aucun end-to-end homogène. |

## 2. Contrôle de migration

Le manifeste exhaustif est `documentation/cross_regime_audit/KH_P4_IMPORT_MANIFEST.json`. Chaque entrée enregistre source, destination, type, taille, SHA-256 ou cible de lien et verdict de copie. La destination a été créée via staging puis renommage atomique ; aucun fichier existant n'a été écrasé.

Le manifeste sous `documentation/migration/KH_P4_IMPORT_MANIFEST.json` et celui de cette section ont le même SHA-256 `9d331ea07878940af7cdeb10d43d0ae992328eef544829c1cceea3319de7e2ee` au moment de la copie.

## 3. Dépendances externes conservées

Huit liens symboliques importés pointent vers des chemins Jean Zay absents du Mac :

- `02_P4/KH_SUB_P4_C1_GRID_V1_20261210` ;
- `02_P4/KH_SUB_P4_C1_PILOT_20261210_V1` ;
- `02_P4/KH_SUB_P4_HARMONIZED_SHOOTING_C1_V1` ;
- `02_P4/KH_SUB_P4_PINN_STARTS_V1_20261210` ;
- `02_P4/KH_SUB_P4_PINN_TRF_MODAL_V1_20261210` ;
- `02_P4/KH_SUB_P4_RANDOM_LOG_INPUTS_V1_20261210` ;
- `02_P4/KH_SUB_P4_RANDOM_LOG_MODAL_V1_1_20261210` ;
- `02_P4/KH_SUB_P4_RANDOM_LOG_TRF_V1_20261210`.

Ils sont volontairement préservés, pas réparés. Les CSV/JSON copiés permettent l'audit des résultats ; les cibles externes seraient nécessaires à certaines reproductions brutes.

## 4. Sources P4 manquantes

`02_P4/P4_PROTOCOL_CLOSEOUT_V1_20261211/01_PREFLIGHT/INPUT_CODE_SHA256.json` fixe neuf sources. Disponibilité locale :

| Source exécutée | SHA attendu | État Mac |
|---|---|---|
| `kh_sub_shooting_1d.py` | `d4e51272...bc1bad0` | ABSENT |
| `kh_sub_modal_fixedroot_v1_1.py` | `b7345620...48e2118` | ABSENT |
| `p1_riccati_physical_v1.py` | `655695d1...ad8cf` | PRÉSENT, hash exact |
| `ROOT_PLAN_V1.json` | `468cd0bd...c250f` | PRÉSENT, hash exact |
| `MODAL_PLAN_V1.json` | `232bb5e3...e2d58` | PRÉSENT, hash exact |
| `solve_reconstruct_dense_supersonic_modes.py` | `ce5713e6...945c2` | PRÉSENT, hash exact |
| `closeout.py` | `f2de1da6...af8a5` | ABSENT |
| `witness.py` | `7319cd1b...b8f2` | ABSENT |
| `discover_direct.py` | `81e3e1c1...862fe` | ABSENT |

Conséquence : les résultats et leur provenance sont auditables, mais le solveur C1 subsonique exact et le closeout ne sont pas inspectables au niveau fonction/ligne. Les solveurs historiques `shooting_subsonic.py` et `mstab17_subsonic_solver.py` ne sont pas des substituts : ils utilisent RK45/minimisation bornée et un protocole différent.

## 5. Checkpoints

- Subsonique : 50 checkpoints canoniques de base existent sous `subsonic/atlas/models/p3_atlas/checkpoints/`. L'import P4 contient zéro fichier `.pt`; `PROTOCOL_STATUS.txt` indique que l'archive P3 originale demeure sur STORE. Les neuf atlas budget/seed ne sont donc pas tous reproductibles depuis l'import seul.
- Supersonique : les checkpoints des trois réalisations sont présents dans les arbres de runtime/pipeline et leurs SHA sont figés dans les registres de modèles. Le dépôt commun contient 177 fichiers `.pt`, dont 68 checkpoints dans la campagne de robustesse 17 experts ; les manifests déterminent lesquels sont sélectionnés.
- Anomalie connue : pour PINN_16 REFERENCE, une pièce historique cite `best_joint_checkpoint.pt`, tandis que le registre final sélectionne `final_checkpoint.pt`. L'identité opérationnelle est le SHA final du registre (`SECTION_04_NEURAL_METHODOLOGY_AUDIT.md:184`).

## 6. Références classiques et données TEST

- Subsonique P3 : les 2 000 bundles P3 pointent explicitement vers les sources P0 ; 12 000 champs communs ont été vérifiés byte-for-byte (`subsonic/reports/documentation/limitations/P3_TEST_PROFILE_EQUIVALENCE.md`). Les schémas restent distincts.
- Extension P4 : 890 références ont été prolongées à valeur propre figée pour la grille commune. Les fichiers d'audit et métriques sont présents ; cette opération n'est pas une nouvelle recherche spectrale.
- Supersonique FIX1 : 2 000 eigenpaires instables et modes de référence sont présents. FIX1 ne contient pas de points stables et ne certifie pas une frontière de stabilité.

## 7. Intégrité des résultats pointwise

### P4 subsonique

| Fichier | Lignes | Succès | SHA-256 |
|---|---:|---:|---|
| `PINN_DIRECT_FROZEN_BY_POINT.csv` | 18 000 | 17 878 | `a5e750df38af5a13ba21f47a5f811dad0e3d14fbe48204963c43b339291587e7` |
| `PINN_SEEDED_SHOOTING_BY_POINT.csv` | 18 000 | 17 991 | `e7fc9f68dc42b50667dea956c3b2f9679d9a05a9865eb7c8040ce06b325c4e6c` |
| `RANDOM_SEEDED_SHOOTING_BY_POINT.csv` | 6 000 | 4 580 | `555e596e0e9bd8a9b1cd65f48cdd103ee492621a6eafd0e485345713702d460f` |

Les neuf CSV `P4_DIRECT_MODAL_COMMON_FINAL.../N*_seed*.csv` ont chacun 2 000 lignes/IDs uniques, des hashes conformes au consolidé, et zéro classification modifiée.

### Supersonique

- `MODAL_RESULTS_FIX1_V1/full/ALL_POINTWISE.csv` : 12 000 lignes, SHA `29ce4a6ff336dc5b46cc300bd62782442614c82f4f94e71bb2eda58914e335c9`.
- Direct REFERENCE/2345/3456 : 2 000 lignes et 2 000 IDs uniques chacun ; SHA listés dans le rapport principal.
- Multistart : 36 000 lignes ; recomposition de la première certification numérique concordante pour la seed, le nombre de tentatives et le flag sur toutes les lignes. Le script générateur n'est cependant pas archivé.

## 8. Anomalies et contradictions documentaires

1. **Masque P4 :** `min_count=20` dans le scoring C1 initial, `>=32` dans le closeout commun.
2. **Chronologie P4 :** `06_VERDICT/REPORT.json` dit que le direct n'a pas été rescored ; une étape ultérieure `P4_DIRECT_MODAL_COMMON_FINAL` a rescored les 18 000 cas, sans persister les champs.
3. **Certificateur P4 :** huit checks C1 ne sont pas présentés comme équivalents au certificateur historique complet.
4. **Multistart P4 :** OR post-hoc des labels TEST, pas arrêt séquentiel ; incompatible avec une formulation commune au supersonique.
5. **Routage supersonique :** table FIX1 post-hoc, non routeur géométrique autonome.
6. **PINN_02/PINN_16 :** schedules historiques REFERENCE incomplets ; ne pas imputer les defaults des retrainings.
7. **Timings :** `solve_total_s` P4 désigne la phase spectrale ; son nom ne prouve pas un pipeline complet.
8. **Champs bruts directs :** métriques disponibles, 18 000 profils non archivés.

## 9. Fichiers scientifiques non modifiés

Aucun checkpoint, CSV/JSON historique, référence, script scientifique, figure ou release existante n'a été modifié. Les seules additions sont l'import non destructif P4 et les nouveaux documents sous `documentation/cross_regime_audit/` et `documentation/migration/`.

## 10. Actions de restauration recommandées

Sans lancer de nouvelle expérience :

1. récupérer par hash les cinq sources P4 absentes et les archiver dans une zone de provenance immuable ;
2. récupérer les checkpoints P3 des neuf configurations ou documenter explicitement leur stockage externe ;
3. archiver le générateur du multistart supersonique ;
4. fournir un lock logiciel historique ou un lock reconstruit clairement étiqueté ;
5. ne pas « réparer » les liens `/lustre` en pointant vers des fichiers approximatifs.

Une nouvelle expérience ne serait nécessaire que pour établir une parité intégrale du certificateur ou republier les 18 000 champs directs bruts ; elle n'est pas nécessaire pour conserver et rapporter les nombres historiques avec leurs réserves.

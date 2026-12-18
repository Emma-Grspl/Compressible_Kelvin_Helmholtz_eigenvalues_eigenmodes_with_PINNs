# Audit inter-régimes Kelvin–Helmholtz — V2 corrigée

**Date :** 2026-12-12  
**Racine canonique :** `/Users/emma.grospellier/Documents/ARTICLE_KH`  
**Statut :** remplace les conclusions scientifiques de V1 sans supprimer ni modifier V1.  
**Méthode :** inspection statique, SHA-256 et agrégations de tables existantes. Aucun entraînement, shooting, benchmark de production, optimisation ou nouveau calcul classique.

## 1. Corrections principales

1. La release supersonique canonique est **nearest-anchor**, pas la release FIX1 à routage historique.
2. Les cinq sources C1 d'abord absentes ont été restaurées et leurs SHA correspondent au preflight.
3. Les 400 checkpoints variants ont été restaurés ; avec les 50 canoniques, 450/450 sont présents et vérifiés.
4. Les 10 257 cas « non scorables » sont des cas `REF_WINDOW_NOT_COVERED`, ensuite tous rescored sans changement ; ils ne sont pas des échecs numériques.
5. Une politique random subsonique séquentielle, arrêtée à la première certification numérique, a été recomposée à partir des 6 000 tentatives archivées, sans utiliser les labels TEST pour la décision.

Les preuves post-restauration sont détaillées dans `documentation/cross_regime_audit/PHASE_2_PROVENANCE/`.

## 2. Release supersonique canonique

### 2.1 Mapping de migration

`documentation/migration/SOURCE_TO_DESTINATION_MAPPING.csv`, SHA `3e452e68621a5a8a7a35ae838aaa0c11f5ad67d57407cc984f9a6ac3957f710e`, établit les destinations :

- `09_ARTICLE_ASSETS/NEAREST_ANCHOR_RELEASE_V1` → `supersonic/figures/historical/NEAREST_ANCHOR_RELEASE_V1` ;
- `09_ARTICLE_ASSETS/NEAREST_ANCHOR_ASSETS_V1` → release de publication et provenance canonique ;
- `07_SHOOTING_BENCHMARK/NEAREST_ANCHOR_V1` → `supersonic/benchmarks/shooting/NEAREST_ANCHOR_V1`.

### 2.2 Comptages directs

| Atlas | Spectral | Modal | Joint | Source SHA-256 |
|---|---:|---:|---:|---|
| REFERENCE | 1 880 | 1 991 | 1 879 | `56861d36035bcdb2da7721d91b85be3d133961d57185cb1fb0812eb356b1fbb1` |
| SEED_2345 | 1 841 | 1 991 | 1 837 | `70f6de7db829f3b664f5531f297df0c84c69d5ec4430e2bbdf9d9da313adc1db` |
| SEED_3456 | 1 890 | 1 991 | 1 886 | `742e7ffc143b00c947fda3a9ed3a8a78ecb465b6555ab0f36a76fccee8913761` |
| **Total** | **5 611** | **5 973** | **5 602** | — |

Sources exactes : `supersonic/figures/historical/NEAREST_ANCHOR_RELEASE_V1/POINTWISE_REFERENCE_2000.csv`, `POINTWISE_SEED_2345_2000.csv`, `POINTWISE_SEED_3456_2000.csv`.

### 2.3 Shooting

`supersonic/benchmarks/shooting/NEAREST_ANCHOR_V1/MODAL_RESULTS_FIX1_V1/full/ALL_POINTWISE.csv`, SHA `e92b80bc2ff3454d76703426ecbcf14151299fa1829e4416790b0b52b3aea59d`, contient 12 000 lignes :

- PINN-seeded : 1 949, 1 947, 1 951, total **5 847/6 000** ;
- random : 1 077, 1 010, 992, total **3 079/6 000**.

Les nombres 5 659 direct et 5 854 PINN-seeded restent ceux de la release historique : SHA pointwise shooting `29ce4a6ff336dc5b46cc300bd62782442614c82f4f94e71bb2eda58914e335c9`. Ils ne sont ni effacés ni présentés comme canoniques.

## 3. Routeur nearest-anchor

Source : `supersonic/figures/historical/NEAREST_ANCHOR_RELEASE_V1/PROVENANCE/kh_test_two_routers_v2.py`, SHA `cdec562056f3f35729793cdc0a8a1a9804c1e5e7f017fa52f249db92bf21518b`.

- domaines éligibles : lignes 83–85 ;
- distance centre normalisée par demi-largeurs locales : 88–90 ;
- distance à l'ancre normalisée par les étendues globales : 98–100 et 284–291 ;
- sélection `anchor distance, center distance, parent` : 103–111 ;
- seules les ancres `train` et `usable_as_training_anchor` sont admises : 184–216 ;
- 358 allocations, 246 ancres uniques, aucun overlap avec REF2000 ;
- les routes sont calculées et écrites avant les nouveaux scores : 299–320 ;
- les labels de référence n'entrent pas dans `select`.

Entrées : `MODEL_REGISTRY.csv` SHA `41d1b0f709531302f572ff48ca9fbd8bb1817becf5981787fa86166c2e692333`, `ANCHOR_COORDINATES.csv` SHA `e4716fdf0922f447de8e4311705752fcf8dab98c57217b76b9fc2df54256dc80`, `ROUTING_2000.csv` SHA `58db8dd9bb2b30e99a5eafe5eae0b3a47122a4b4c8d9fa3fc3a23d70626d009d`.

Une recomposition indépendante retrouve 2 000/2 000 décisions, leurs parents, nombres d'experts éligibles et distances. La règle est autonome **à l'exécution**. Son développement a néanmoins suivi des analyses de REF2000 ; FIX1 ne doit pas être qualifié de holdout vierge de tout développement.

Les 485 routes modifiées produisent 1 455 starts PINN-seeded modifiés : `PINN_SEEDED_CHANGED_1455.csv`, SHA `bceb1cafd0d47b18d049a70840d7f8556c929bec33602c2ae8d2c61ff2d08940`. Les 495 « nouvelles inférences » du `SUMMARY.json`, SHA `3a42265dafa4c7a14e60bb73a98c06a0b59edf5f882cf8150440905c75e02a1e`, comptent des entrées de cache, pas des cibles routées.

## 4. Sources subsoniques C1 restaurées

Archive : `subsonic/provenance/KH_SUB_P4_PROVENANCE_20261212_V1/` ; TAR SHA `b30841cb6a9549502c58192366b32837f0b9a85f00da2b5354644eb040f8a874`.

Les cinq sources demandées sont présentes avec les SHA historiques :

- `kh_sub_shooting_1d.py` : `d4e51272fa5eb70e4cd828c2b959e72c7f687435a3978474174ebed03bc1bad0` ;
- `kh_sub_modal_fixedroot_v1_1.py` : `b7345620b58ed9a14c3bf07a7238897e5bf6afaf06539b4f804638bbc48e2118` ;
- `closeout.py` : `f2de1da6c863e0aedc8cf7eca5944070fbf13d74224b109f4879e9f070faf8a5` ;
- `witness.py` : `7319cd1b1e8722bb1a80ab5338b9653014ad7816f324dcec711f736806e4b8f2` ;
- `discover_direct.py` : `81e3e1c12895f1e91a92ed8d51d88d3a198ea4a66f14b58b9f9968f9e02862fe`.

Le cœur `p1_riccati_physical_v1.py` est byte-identique au cœur supersonique, SHA `655695d1fe44b2fd6094292cc587371674a7fc9029751d94943135d93fcad8cf`.

### 4.1 Ce qui est commun

- ODE de Riccati et conditions asymptotiques ;
- DOP853 ;
- résidu brut `[Delta kappa,Delta q]` ;
- `least_squares`, TRF, Jacobienne `3-point`, tolérances `1e-11`, `max_nfev=100` ;
- seuil de racine `1e-8` ;
- cinq fallbacks identiques et arrêt au premier succès ;
- reconstruction modale par le même cœur, sans référence TEST.

### 4.2 Adaptations réelles

- `c_r=0` imposé dans l'objectif ;
- optimisation scalaire de `c_i` ;
- `c_i,max=1.0` au lieu de `0.20` ;
- `x_scale=1` en dimension un ;
- huit checks C1 nominal/strict spécifiques, qui ne sont pas identiques au certificateur S8.

Verdict : **noyau commun validé ; identité intégrale non démontrée et non revendiquée**.

## 5. Scorabilité P4

Le closeout initial contient 24 000 tentatives :

- 12 324 `SCORED` ;
- 10 257 `REF_WINDOW_NOT_COVERED` ;
- 1 419 `NO_CERTIFIED_ROOT`.

Source : `subsonic/experiments/results/p4/KH_SUB_P4_HARMONIZED_20261212_V1/02_P4/P4_PROTOCOL_CLOSEOUT_V1_20261211/02_MODAL_COMMON/COMMON_MODE_METRICS_24000.csv`, SHA `83a38c1bad505d62c1ec576f8bc8554d6197f0ed626afd45999845c7763d98c7`. Le fichier voisin `UNSCORABLE_MODES.csv`, SHA `eccff1e8bd715440176eb3c68b486fb549b70fe26101db9c13c4db501aa16d4c`, ne contient que la raison de couverture.

Les 10 257 cas possèdent donc racine et mode C1. Ils sont ensuite rescored à partir de 890 références fixed-root dérivées : 10 257/10 257, tous succès, zéro changement. `SCORING_REPORT.json` SHA `c5e2e1635d132eeaddd8f439c2011f23200d85eae5d2fe9c73eef5101177451d`.

Décomposition finale : 22 581 racines/modes, 22 571 succès conjoints, 1 419 sans racine et 10 échecs spectraux. Les taux `17 991/18 000` et `4 580/6 000` gardent leurs dénominateurs complets.

`min_count=20` est un déclencheur de fallback historique sur grille native (`metrics.py:116-138`, SHA `5af966e80c8efc500bc62c822b949c3338088786aa6099ce1feedea8e5ae309f`). `n>=32` est une condition dure du rescoring commun sur 241 points (`closeout.py:144-164`). Les 10 257 cas échouent avant le masque, à la couverture de fenêtre.

## 6. Checkpoints

`MISSING_CANONICAL_CHECKPOINTS.csv`, SHA `c17574d4dddaead08b8884689c7a5352d79f3b67794372d95ac4cbf32bd8a32f`, vérifie :

- 50/50 checkpoints N720/1234 canoniques ;
- 400/400 checkpoints des huit variants dans l'archive de provenance ;
- 450/450 configurations et reçus correspondants ;
- aucune récupération supplémentaire nécessaire.

La réserve de poids manquants est levée. L'environnement exact et les imports historiques nécessitent encore un assemblage documenté pour un replay autonome.

## 7. Random multistart

Le protocole historique subsonique est un OR post-hoc des labels TEST. Le post-traitement V2 ne le remplace pas : il crée une nouvelle release analytique avec arrêt au premier `root_certified && modal_numeric_C1_pass`, puis utilise le label scientifique uniquement pour scorer le choix.

Résultats des six ordres, non indépendants :

- 1 954 racines/modes acceptés et 1 953 succès conjoints pour chaque ordre ;
- 2 589 à 2 664 tentatives utilisées ;
- gain sur le premier start : +405 à +455 succès selon l'ordre ;
- coût disponible : somme de `solve_total_s` spectral seulement, pas end-to-end.

Sources : `P4_RANDOM_MULTISTART_NUMERIC_STOP_V2/NUMERIC_STOP_POINTWISE_12000.csv`, SHA `0a05b7d1e82404c2f6f249002890b2e1c7d639d46d38564efe841e906252e5b3`, et résumé SHA `f0cb3fafc0c6fb7d1f93f316937ab52cd3ee154ad898e79e1d5e4cb1b6451121`.

## 8. Timings

Le direct supersonique nearest-anchor est CPU warm, route déjà assignée, checkpoints préchargés et score de référence exclu : `DIRECT_TIMING_V1/REPORT.json`, SHA `112bcb4ea2bfa86ebb65407d5d1896e6737d9fea30ed7fe448b8890f5870d76e`.

Le shooting supersonique sépare initialisation, inférence, solveur spectral et reconstruction. Le chronomètre modal s'arrête avant le scoring (`shooting_modal_fix1.py:618-658`). Côté P4, `solve_total_s` est le temps spectral ; le temps modal par point et un end-to-end direct comparable manquent. La restauration des sources ne crée pas ces mesures. Aucun speedup inter-régimes end-to-end n'est établi.

## 9. Verdict scientifique

| Domaine | Verdict |
|---|---|
| release nearest-anchor et comptages | **VALIDÉ** |
| autonomie de la décision nearest-anchor | **VALIDÉ AVEC RÉSERVES** |
| sources C1 et cœur numérique | **VALIDÉ** |
| identité complète des solveurs/certificateurs | **NON DÉMONTRÉE** |
| 10 257 cas et dénominateurs | **VALIDÉ** |
| 450 checkpoints | **VALIDÉ** |
| random séquentiel post-traité | **VALIDÉ AVEC RÉSERVES** |
| timings homogènes | **NON DÉMONTRÉS** |

Les deux régimes peuvent être présentés comme partageant un problème réduit et un noyau de shooting, avec des adaptations physiques et numériques déclarées. Ils ne doivent pas être présentés comme une expérience où seul `M` change.

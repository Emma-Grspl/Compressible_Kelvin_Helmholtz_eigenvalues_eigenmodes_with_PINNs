# Réconciliation des benchmarks inter-régimes

**Date :** 2026-12-12  
**Principe :** aucun nombre historique n'est remplacé ; chaque valeur est rattachée à sa release.

## 1. Supersonique : deux releases distinctes

### Release historique FIX1 à routage historique

Direct :

| Atlas | Succès conjoints |
|---|---:|
| REFERENCE | 1 924/2 000 |
| SEED_2345 | 1 858/2 000 |
| SEED_3456 | 1 877/2 000 |
| **Total** | **5 659/6 000** |

Sources :

- `supersonic/evaluation/results/REFERENCE/POINTWISE_FIX1_2000.csv`, SHA `25a7b5fb566e2d3132cf62d287da76d39011f4582de90f0b6a5bc804a306c5a0` ;
- `supersonic/evaluation/results/SEED_2345/POINTWISE_FIX1_2000.csv`, SHA `82388931f21c2a02178825e078c98b1f14e8fd6fe0fb0c11627fae3af732f5d4` ;
- `supersonic/evaluation/results/SEED_3456/POINTWISE_FIX1_2000.csv`, SHA `8aa5033a7dad54328f13403510ccb2ca8082de43b3a62a30a5a664e04ea767f0`.

Shooting historique : `supersonic/benchmarks/shooting/MODAL_RESULTS_FIX1_V1/full/ALL_POINTWISE.csv`, SHA `29ce4a6ff336dc5b46cc300bd62782442614c82f4f94e71bb2eda58914e335c9` : PINN-seeded `1 944 + 1 952 + 1 958 = 5 854/6 000`; random `1 077 + 1 010 + 992 = 3 079/6 000`.

Ces nombres restent valides comme résultats de la release historique. Ils ne sont plus les nombres de la release de publication nearest-anchor.

### Release canonique nearest-anchor

Direct :

| Atlas | Spectral | Modal | Joint | SHA pointwise |
|---|---:|---:|---:|---|
| REFERENCE | 1 880 | 1 991 | 1 879 | `56861d36035bcdb2da7721d91b85be3d133961d57185cb1fb0812eb356b1fbb1` |
| SEED_2345 | 1 841 | 1 991 | 1 837 | `70f6de7db829f3b664f5531f297df0c84c69d5ec4430e2bbdf9d9da313adc1db` |
| SEED_3456 | 1 890 | 1 991 | 1 886 | `742e7ffc143b00c947fda3a9ed3a8a78ecb465b6555ab0f36a76fccee8913761` |
| **Total** | **5 611** | **5 973** | **5 602** | — |

Chemin : `supersonic/figures/historical/NEAREST_ANCHOR_RELEASE_V1/POINTWISE_{atlas}_2000.csv`.

Shooting nearest-anchor : `supersonic/benchmarks/shooting/NEAREST_ANCHOR_V1/MODAL_RESULTS_FIX1_V1/full/ALL_POINTWISE.csv`, SHA `e92b80bc2ff3454d76703426ecbcf14151299fa1829e4416790b0b52b3aea59d` : PINN-seeded `1 949 + 1 947 + 1 951 = 5 847/6 000`; random inchangé à `3 079/6 000`.

### Pourquoi les nombres diffèrent

Le support physique reste les mêmes 2 000 cibles FIX1 et les critères S5/S8 restent les mêmes. Le changement est le routage des experts et, par conséquent, les prédictions directes et les initialisations PINN-seeded :

- 485 cibles ont un parent nearest-anchor différent du routage historique ;
- cela produit 1 455 starts PINN-seeded modifiés sur trois atlas ;
- `PINN_SEEDED_CHANGED_1455.csv`, SHA `bceb1cafd0d47b18d049a70840d7f8556c929bec33602c2ae8d2c61ff2d08940`, contient 1 455 lignes et 485 targets uniques ;
- `PINN_SEEDED_PLAN_6000.csv`, SHA `52cbf67ef491cd07d29b8c18e4a303e3a4209edea73bab489752debc4ae4ac83`, contient le plan complet ;
- `SUMMARY.json`, SHA `3a42265dafa4c7a14e60bb73a98c06a0b59edf5f882cf8150440905c75e02a1e`, indique 495 inférences nouvelles, chiffre de cache qui ne doit pas être confondu avec les 485 changements de cibles.

Le random shooting ne dépend ni de l'atlas ni du parent et conserve exactement les mêmes trois populations. Son total est donc identique.

## 2. Autonomie du routeur nearest-anchor

Source : `supersonic/figures/historical/NEAREST_ANCHOR_RELEASE_V1/PROVENANCE/kh_test_two_routers_v2.py`, SHA `cdec562056f3f35729793cdc0a8a1a9804c1e5e7f017fa52f249db92bf21518b`.

- éligibilité par domaine local : lignes 83–85 ;
- distance aux ancres normalisée par l'étendue globale `M,alpha` : lignes 98–100 et 284–291 ;
- départage par distance centre puis parent : lignes 103–111 ;
- ancres exclusivement `mach_split=train` et `usable_as_training_anchor`, 358 allocations, 246 uniques, aucun overlap REF : lignes 184–216 ;
- les 2 000 routes sont fixées avant tout nouveau score : lignes 299–320 ;
- les labels TEST ne sont pas un argument de `select`.

Une recomposition indépendante des 2 000 décisions donne zéro différence de parent, nombre d'éligibles ou distance. **La décision est autonome.** En revanche, la règle et l'atlas ont été développés après des analyses de REF2000 ; cette histoire de développement doit rester distincte d'une revendication de validation entièrement vierge hors FIX1.

## 3. Comparabilité des trois méthodes

### PINN direct

Les résultats sont comparables descriptivement à l'intérieur de chaque support TEST. Ils ne constituent pas une expérience contrôlée inter-régimes : architectures, atlas, variables spectrales et routages diffèrent. Subsonique : `17 878/18 000`; supersonique nearest-anchor : `5 602/6 000`.

### PINN-seeded shooting

Le noyau numérique est maintenant établi : même ODE Riccati, même DOP853, même résidu complexe, même TRF à différence centrale et mêmes cinq fallbacks. L'adaptation subsonique impose `c_r=0`, optimise un scalaire et porte `c_i,max` à 1. Les taux restent descriptifs, pas causaux : subsonique `17 991/18 000`; supersonique nearest-anchor `5 847/6 000`.

### Random shooting et multistart

Les lois random ne sont pas physiquement identiques en espace spectral : le supersonique tire `(c_r,c_i)`, le subsonique seulement `c_i`. Les trois seeds de campagne sont communes, mais cela ne crée pas une expérience appariée.

Le closeout subsonique historique calcule un OR post-hoc des labels TEST. Le post-traitement V2 sous `documentation/cross_regime_audit/P4_RANDOM_MULTISTART_NUMERIC_STOP_V2/` reconstruit, sans shooting, six ordres avec arrêt au premier couple `root_certified && modal_numeric_C1_pass`. Les labels TEST ne servent qu'à scorer le résultat sélectionné. Les six ordres réutilisent les mêmes 6 000 essais et ne sont pas six expériences indépendantes.

Pour chaque ordre : 1 954/2 000 racines/modes sont acceptés et 1 953/2 000 passent conjointement. Le nombre de tentatives utilisées varie de 2 589 à 2 664. Le gain par rapport au premier start dépend de l'ordre, de +405 à +455 succès. `solve_total_s` donne seulement un coût spectral agrégé ; aucune durée modale n'est disponible.

Sources V2 : pointwise SHA `0a05b7d1e82404c2f6f249002890b2e1c7d639d46d38564efe841e906252e5b3`, résumé SHA `f0cb3fafc0c6fb7d1f93f316937ab52cd3ee154ad898e79e1d5e4cb1b6451121`.

## 4. Timings

Le direct supersonique nearest-anchor est un benchmark CPU warm, route préassignée, checkpoints préchargés, scoring de référence exclu : `DIRECT_TIMING_V1/REPORT.json`, SHA `112bcb4ea2bfa86ebb65407d5d1896e6737d9fea30ed7fe448b8890f5870d76e`.

Le shooting supersonique sépare initialisation, inférence PINN, solveur spectral et reconstruction ; `shooting_modal_fix1.py:618-658` exclut le scoring de référence du temps modal. Côté P4, `solve_total_s` est le mur de la phase spectrale, pas un end-to-end ; les temps modaux par point manquent. La restauration des sources ne crée pas les mesures absentes. Aucun speedup inter-régimes homogène n'est défendable.

## Décisions

| Sujet | Décision |
|---|---|
| 5 659 et 5 854 | **VALIDÉ** comme release FIX1 historique |
| 5 602 et 5 847 | **VALIDÉ** comme release canonique nearest-anchor |
| 3 079 identique | **VALIDÉ** — random indépendant du routage |
| Route nearest-anchor sans labels TEST dans la décision | **VALIDÉ** |
| FIX1 comme holdout vierge de tout développement | **NON DÉMONTRÉ** |
| Noyau de shooting commun | **VALIDÉ AVEC RÉSERVES** |
| Multistart séquentiel subsonique recomposable | **VALIDÉ** en post-traitement, coût spectral seulement |
| Timings end-to-end homogènes | **NON DÉMONTRÉ** |

# Audit des résultats supersoniques

**Statut :** post-traitement traçable des résultats archivés, 2026-12-10. Aucun modèle, solveur, benchmark ou reconstruction n’a été relancé. La table longue reproductible est `SUPERSONIC_RESULTS_STATISTICS.csv`; son générateur est `build_supersonic_results_statistics.py`.

## Résultats essentiels pour le corps principal

L’atlas `REFERENCE` réussit S5 sur 1 929/2 000 cas, S8 sur 1 995/2 000 et les deux sur 1 924/2 000 (96.2%). Les deux réentraînements à protocole fixé réussissent conjointement 1 858/2 000 (92.9%) et 1 877/2 000 (93.85%). Le shooting à une initialisation PINN atteint 5 854/6 000 succès conjoints (97.57%), contre 3 079/6 000 (51.32%) avec une initialisation aléatoire. Le coût CPU moyen mesuré est 0.01136 s pour l’inférence neuronale directe, 1.707 s pour le shooting initialisé par PINN et 19.557 s pour le shooting aléatoire.

Ces nombres portent sur FIX1, qui a été consulté pendant le développement. Ils ne constituent ni une validation vierge, ni une cartographie globale de l’instabilité.

## B1. Précision spectrale directe

Sources : `04_RESULTS/{REFERENCE,SEED_2345,SEED_3456}/POINTWISE_FIX1_2000.csv`; définitions S5 dans `evaluate_v3.py`.

| Atlas | métrique | moyenne | médiane | P95 | maximum |
|---|---:|---:|---:|---:|---:|
| REFERENCE | `|Delta c_r|` | 0.002277 | 0.001414 | 0.006998 | 0.039993 |
| REFERENCE | `|Delta c_i|` | 0.001323 | 0.000792 | 0.004046 | 0.020447 |
| REFERENCE | erreur relative rég. `c_r` | 0.01486 | 0.004146 | 0.04503 | 0.79985 |
| REFERENCE | erreur relative rég. `c_i` | 0.02286 | 0.01442 | 0.07249 | 0.27805 |
| REFERENCE | `|Delta(alpha c_i)|` | 0.0002410 | 0.0001154 | 0.0009676 | 0.0035839 |
| SEED_2345 | `|Delta c_r|` | 0.002687 | 0.001522 | 0.009611 | 0.040223 |
| SEED_2345 | `|Delta c_i|` | 0.001497 | 0.001016 | 0.004073 | 0.023199 |
| SEED_2345 | `|Delta(alpha c_i)|` | 0.0002578 | 0.0001380 | 0.001008 | 0.003780 |
| SEED_3456 | `|Delta c_r|` | 0.002648 | 0.001504 | 0.009161 | 0.035534 |
| SEED_3456 | `|Delta c_i|` | 0.001502 | 0.000924 | 0.004243 | 0.021048 |
| SEED_3456 | `|Delta(alpha c_i)|` | 0.0002690 | 0.0001327 | 0.001057 | 0.003988 |

Chaque ligne utilise `n=2000`. Les distributions conditionnelles sur les succès conjoints sont séparées dans la table statistique (`scope=joint_successes`); elles ne doivent pas remplacer les distributions toutes prédictions.

Pour REFERENCE, les violations non exclusives sont : `CR_ABS=34`, `CR_REG=55`, `CI_ABS=20`, `CI_REG=28`, `OMEGA=2`. Les 71 échecs S5 se partitionnent par composante en 40 `CR_ONLY`, 9 `CI_ONLY`, 22 `CR_AND_CI`. Les intersections exactes des cinq critères sont dans `section=s5_intersections`; ne pas sommer les violations non exclusives.

La concentration principale est locale : REFERENCE réussit seulement 15/38 pour PINN_01, 13/32 pour PINN_02 et 16/27 pour PINN_04; puis 44/49 pour PINN_05. Les autres taux sont au moins 96.7%, et huit experts atteignent 100% : PINN_03, PINN_09, PINN_10, PINN_11, PINN_12, PINN_14, PINN_16 et PINN_17. Les échecs couvrent néanmoins `1.0<=M<=1.75` et `0.05<=alpha<=0.35965`; leur présence ne prouve pas une frontière de stabilité. F03 représente les erreurs et signatures sur les coordonnées échantillonnées, pas une surface continue.

## B2. Précision modale directe

| Atlas | `p_rel_l2` moyenne / médiane / P95 / max | overlap `p` moyenne / P5 / min | overlap `p_y` moyenne / P5 / min |
|---|---|---|---|
| REFERENCE | 0.01386 / 0.01122 / 0.03094 / 0.07510 | 0.999857 / 0.999521 / 0.997176 | 0.996495 / 0.989563 / 0.652113 |
| SEED_2345 | 0.01391 / 0.01178 / 0.02950 / 0.06374 | 0.999866 / 0.999565 / 0.997967 | 0.997371 / 0.990581 / 0.800866 |
| SEED_3456 | 0.01266 / 0.01066 / 0.02683 / 0.06230 | 0.999890 / 0.999640 / 0.998058 | 0.996834 / 0.989353 / 0.690756 |

S8 : 1 995, 2 000 et 1 996 succès. REFERENCE présente 71 cas `S8=1,S5=0`, cinq cas `S5=1,S8=0`, aucun double échec. SEED_2345 présente 142 échecs spectraux avec mode accepté et aucun échec modal. SEED_3456 présente 119 échecs spectraux avec mode accepté et quatre doubles échecs. Les cinq échecs modaux REFERENCE sont tous des violations de l’overlap de dérivée et appartiennent à PINN_01; `p_rel_l2` et l’overlap de pression ne provoquent aucun rejet.

L’erreur relative L2 de `p_y` n’est pas archivée. Seul `dp_overlap` est disponible. La statistique demandée est donc **non établie sans nouvelle inférence**.

### Cibles F04 préfixées

Source : `09_ARTICLE_ASSETS/FIGURES/F04/data/F04_PREDECLARED_CASES_AND_EXISTING_METRICS.csv`.

| ID | expert | `(M,alpha)` | référence `(c_r,c_i)` | prédiction | `(|Delta c_r|,|Delta c_i|)` | `(p_rel, ov_p, ov_dp)` | statut |
|---:|---|---|---|---|---|---|---|
| 667 | PINN_09 | (1.325, 0.244446) | (0.323531, 0.025234) | (0.322638, 0.025205) | (8.93e-4, 2.98e-5) | (0.01100, 0.999939, 0.999899) | conjoint |
| 48 | PINN_01 | (1.025, 0.050000) | (~0, 0.013539) | (-0.002436, 0.013693) | (0.002436, 1.54e-4) | (0.02656, 0.999647, 0.652113) | S5 oui, S8 non |
| 6 | PINN_02 | (1.000, 0.062299) | (~0, 0.004070) | (0.002499, 0.007626) | (0.002499, 0.003556) | (0.01293, 0.999916, 0.968489) | conjoint |

ID 667 est le cas typique médian de `p_rel_l2` parmi les succès conjoints hors PINN_02; ID 48 est le minimum d’overlap dérivé parmi les cas S5 acceptés mais S8 refusés; ID 6 est le cas médian `p_rel_l2` parmi les succès PINN_02. F04 reste non produite : les métriques sont disponibles, mais les champs neuronaux nécessaires au tracé ne sont pas archivés et aucune inférence n’a été autorisée.

## B3. Développement et ablations

Sources préférées : `05_ABLATIONS/FIX1_COMPARABLE_RESULTS.csv`, `05_ABLATIONS/ARTICLE_TABLES_V1/`, `04_RESULTS/TARGETED_ABLATIONS/COMPARISON_REPORT.json` et `08_RUNTIME/WORK/KH_SUP_FOCUS5_ABLATIONS_V1_20261130/EVAL_REF2000_S5S8_V1/SUMMARY_6_S5S8.csv`.

Le catalogue réconcilie 234 runs non pilotes, mais les protocoles historiques ne sont pas tous FIX1-comparables. Les variations explorées comprennent densité d’ancres, rectangles locaux, largeur spectrale/modale, représentation Riccati/directe, poids spectral, learning rates et budgets d’étapes. Les tables `02_HISTORICAL_S5S8.csv` et `03_HISTORICAL_SPECTRAL_ONLY.csv` doivent rester Supplementary et ne pas être fusionnées avec FIX1.

Résultats FIX1 pertinents :

- PINN_01 : la variante sélectionnée `WIDTH_X1P5` donne 15/38 conjoints. Les variantes ciblées `P01_SPEC` et `P01_SPEC_PSCALED` donnent 11/38 et 12/38; elles ne l’améliorent pas.
- PINN_02 : `P02_SPEC` et la représentation directe finale donnent chacune 13/32 conjoints sur FIX1. L’intérêt causal du direct n’est donc pas démontré par le taux joint seul; le direct donne cependant 32/32 S8.
- PINN_04 : `P04_SPEC` combine un poids spectral 200 et des dénominateurs pointwise `clamp(|c_r^*|,0.05,0.10)` / `clamp(|c_i^*|,0.05,0.10)`; il donne 16/27 contre 15/27 pour le baseline ciblé, soit +1 avec deux récupérations et une régression. L’effet propre du poids ne peut pas être isolé de celui de la renormalisation.
- PINN_05 : la comparaison contrôlée `BASE_WIDTH_X1P5` contre son contrôle même seed donne 42/49 dans les deux cas, delta 0. Elle ne soutient pas un bénéfice de largeur.
- PINN_07 : `JOINT_LR_HALF` donne 167/178 contre 142/178 pour le contrôle même seed de cette expérience. Le modèle final `LR_075` donne 173/178; la comparaison entre `LR_HALF` et `LR_075` n’est pas un simple couple contrôlé même seed.

Les choix P01, P04, P05 et P07 sont des décisions de développement appuyées par observations, pas une démonstration générale de causalité architecturale. La sélection post hoc et les changements multiples interdisent de présenter tout le catalogue comme une ablation factorielle contrôlée.

## B4. Robustesse des trois atlas

Les huit motifs `(REFERENCE,2345,3456)` sont : `000=51`, `001=9`, `010=3`, `011=13`, `100=18`, `101=64`, `110=51`, `111=1791`. Ainsi 1 791 points réussissent dans les trois atlas, 51 échouent dans les trois et 158 dépendent de la réalisation. Les deux nouveaux entraînements échouent simultanément sur 69 points (`00`), réussissent simultanément sur 1 804, et diffèrent sur 127.

Les 51 échecs communs se concentrent sur PINN_01 (21/38), PINN_02 (13/32), PINN_04 (9/27), PINN_05 (4/49), PINN_07 (3/178), PINN_08 (1/153). Aucun échec commun n’apparaît pour les onze autres experts. Les dénominateurs très inégaux interdisent une comparaison par seuls nombres bruts.

Par rapport à REFERENCE, SEED_2345 compte 1 842 succès stables, 60 échecs stables, 16 récupérations et 82 régressions; SEED_3456 : 1 855, 54, 22, 69. Entre les deux nouveaux entraînements, `|Delta c_r|` a moyenne 0.002925, médiane 0.001821, P95 0.01002 et max 0.03407; `|Delta c_i|` : 0.0008526, 0.0006423, 0.002435, 0.005445.

Ces deux retrainings ne sont pas des réalisations IID : ils partagent données, architecture, protocole, route et cible de développement. Les différences quantifient une sensibilité observée, pas une incertitude statistique générale.

## B5. Benchmark de shooting

Source pointwise : `07_SHOOTING_BENCHMARK/MODAL_RESULTS_FIX1_V1/full/ALL_POINTWISE.csv`.

| configuration | racines convergées | S5 | modes certifiés | S8 | conjoint | non certifiés | sans racine |
|---|---:|---:|---:|---:|---:|---:|---:|
| PINN_SEEDED_REFERENCE | 1952 | 1952 | 1944 | 1944 | 1944 | 8 | 48 |
| PINN_SEEDED_SEED_2345 | 1960 | 1960 | 1952 | 1952 | 1952 | 8 | 40 |
| PINN_SEEDED_SEED_3456 | 1966 | 1966 | 1958 | 1958 | 1958 | 8 | 34 |
| RANDOM_11939 | 1082 | 1080 | 1078 | 1077 | 1077 | 4 | 918 |
| RANDOM_24471 | 1013 | 1011 | 1010 | 1010 | 1010 | 3 | 987 |
| RANDOM_39077 | 1000 | 996 | 993 | 992 | 992 | 7 | 1000 |

Agrégats : PINN-seeded 5 854/6 000 conjoints; random 3 079/6 000. Les catégories aléatoires comprennent aussi 8 racines convergées mais refusées par S5. Pour RANDOM_11939 et RANDOM_39077, un mode évalué peut échouer S8, d’où S8 inférieur d’une unité au nombre `EVALUATED`.

Transitions direct -> shooting à atlas et cible identiques :

| atlas | les deux | direct seul | shooting seul | aucun | gain net |
|---|---:|---:|---:|---:|---:|
| REFERENCE | 1894 | 30 | 50 | 26 | +20 |
| SEED_2345 | 1832 | 26 | 120 | 22 | +94 |
| SEED_3456 | 1856 | 21 | 102 | 21 | +81 |
| **Total** | **5582** | **77** | **272** | **69** | **+195** |

Le codage de la table statistique est `10 = direct seul` et `01 = shooting seul`; le gain net est donc `shooting seul - direct seul`. Le shooting améliore la précision des solutions qu’il converge vers : sur les modes certifiés, les erreurs spectrales et `p_rel_l2` sont proches de la tolérance classique, avec overlaps pratiquement unitaires. Il augmente également la couverture conjointe single-start pour chacun des trois atlas, de +20, +94 et +81 succès, soit +195 au total (5 854 contre 5 659). Cette comparaison reste limitée aux mêmes 6 000 cibles FIX1 et au protocole figé.

Les 38 `RECONSTRUCTION_NOT_CERTIFIED` proviennent du contrôle strict de cohérence de la reconstruction modale. Elles se répartissent 24 PINN-seeded et 14 random. Elles ne doivent pas être comptées comme S8/joint, mais ne démontrent pas que la racine est physiquement erronée.

## B6. Analyse multi-start rétrospective

Trois campagnes aléatoires existantes sont réordonnées selon six permutations. À budget 1, 2 ou 3, l’algorithme s’arrête au premier mode **numériquement certifié**, sans consultation de FIX1. Les six ordres réutilisent les mêmes runs et ne sont pas indépendants.

| budget | succès joint min–max | taux | essais moyens | temps moyen | médiane | P95 | coût/succès |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 992–1077 | 49.60–53.85% | 1.000 | 18.72–20.06 s | 8.08–18.54 s | 61.74–64.65 s | 34.77–40.10 s |
| 2 | 1458–1515 | 72.90–75.75% | 1.461–1.504 | 28.33–30.43 s | 9.84–22.58 s | 94.48–96.53 s | 37.53–41.74 s |
| 3 | 1714–1715 | 85.70–85.75% | 1.703–1.774 | 33.69–35.82 s | 9.84–22.58 s | 123.63–124.28 s | 39.29–41.80 s |

Les 18 lignes individuelles sont dans `section=random_multistart` de la table statistique et dans `RANDOM_MULTISTART_SUMMARY.csv`. Même à trois starts, la couverture reste sous celle du PINN-seeded single-start (97.57%) et le coût reste très supérieur.

## B7. Performances computationnelles

Matériel : Intel Xeon Gold 6248 à 2.50 GHz, un thread CPU. Pour le direct, checkpoints préchargés, route préassignée, exécution warm; chargement des checkpoints et scoring référence exclus. Pour le shooting, `total_pipeline_seconds=spectral_pipeline_seconds+modal_seconds`; la composante modale est nulle lorsqu’aucune reconstruction n’est exécutée, donc le total n’est pas une mesure monolithique.

| méthode, 6000 cas | spectral moyen / médiane / P95 | modal | total | cumulé | coût/succès |
|---|---|---|---|---:|---:|
| Direct PINN | 0.000406 / 0.000401 / 0.000454 s | 0.010950 / 0.010920 / 0.011500 s | 0.011356 / 0.011321 / 0.011942 s | 68.134 s | 0.012040 s |
| PINN-seeded shooting | voir table statistique | voir table statistique | 1.7072 / 1.2357 / 1.9243 s | 10 243.19 s | 1.7498 s |
| Random shooting | voir table statistique | voir table statistique | 19.5573 / 17.1818 / 62.7360 s | 117 343.89 s | 38.1110 s |

Accélérations de total direct/shooting exprimées comme ratio shooting/direct : PINN-seeded 150.3× moyenne, 109.2× médiane, 161.1× P95; random 1 722×, 1 518×, 5 253×. Par coût par succès conjoint : 145.3× et 3 165×. Les statistiques conditionnelles sur succès et les appels au résidu (`n_objective_calls`) sont dans `sections=shooting_method_timing,direct_timing`.

## C. Interprétation et limites

| Proposition | Statut | Preuve / limite |
|---|---|---|
| Les erreurs directes sont localement concentrées | démontrée | taux faibles P01/P02/P04 et motifs pointwise |
| Les sorties dépendent de l’initialisation d’entraînement | observation quantitative | 158 motifs variables; dispersion inter-seeds |
| Le shooting est sensible à son initialisation | démontrée | 97.57% PINN-seeded contre 51.32% random, réglages identiques |
| Plusieurs bassins/racines influencent le benchmark | soutenue, non identifiée exhaustivement | transitions et sensibilité aux starts; pas de catalogue global de racines |
| Le routeur généralise hors FIX1 | non établie | route finale choisie pointwise sur REF2000 |
| Les 38 modes non certifiés sont faux | non établie | arrêt de certification, pas preuve physique |
| Les faibles `c_i` causent tous les échecs | non établie | échecs dans plusieurs régimes; seuils régularisés |
| Les difficultés viennent du manque d’ancres | hypothèse plausible non testée proprement | pas d’ablation contrôlée globale |
| La branche est globalement celle de Blumen | non établie | aucune preuve globale d’identité/continuation |
| FIX1 décrit une frontière de stabilité | faux / à éviter | FIX1 est un support instable échantillonné |

## D. Audit des assets F02–F07 et T01–T03

Les captions validées sont conservées séparément dans `09_ARTICLE_ASSETS`. Leur texte complet fait autorité; résumé de contrôle :

- **F02** (`F02_CAPTION.md`) : 17 domaines, 246 coordonnées uniques, 358 allocations, collocations et route fixe. Précaution : rectangles ≠ propriété du routeur. Données et caption cohérentes.
- **F03** (`F03_CAPTION.md`) : erreurs absolues REFERENCE, 2 000 points, signatures S5. Précaution : REFERENCE sélectionné pendant le développement; aucune interpolation de stabilité. Cohérent avec les statistiques B1.
- **F04** : non générée. Le manifeste `BLOCKED_NO_NEURAL_FIELDS` est cohérent; les trois cas préfixés restent valides.
- **F05** (`F05_CAPTION.md`) : S5/S8/joint, résultats par expert, persistance pointwise. Ajouter dans le texte d’accompagnement les huit motifs 000–111 et leurs dénominateurs. Pas d’incohérence de données.
- **F06** (`F06_CAPTION.md`) : six campagnes single-start et multi-start rétrospectif. La figure et sa caption utilisent les agrégats de succès par campagne, pas les catégories de transition `direct seul`/`shooting seul`; l’inversion de B5 ne les affecte donc pas. La caption distingue correctement convergence, certification et succès. Toujours qualifier les 38 cas de « non certifiés ».
- **F07** (`F07_CAPTION.md`) : timings warm direct et shooting. La caption précise correctement les exclusions; le texte doit signaler que le total shooting additionne deux composantes enregistrées.
- **T01** (`T01_CAPTION.md`) : configurations et ancres. Ajouter éventuellement le statut de schedule non récupéré pour PINN_02/PINN_16 en note, pas une valeur imputée.
- **T02** (`T02_CAPTION.md`) : 1924/1858/1877 conjoints. La ligne pooled doit rester descriptive, car les atlas ne sont pas IID.
- **T03** (`T03_CAPTION.md`) : couverture et coût. Les totaux archivés 5 659/6 000 pour le direct et 5 854/6 000 pour le shooting PINN-seeded sont cohérents avec le gain net +195. Les échecs participent au temps « all attempts » et au coût par succès. Cohérent avec B5 et B7; aucune correction du tableau ou de sa caption n’est requise.

Les assets existants n’ont pas été régénérés. Les données supplémentaires maintenant disponibles sont la table longue de 2 499 lignes et son script de génération. Elles suffisent à construire ultérieurement des tables Supplementary d’hyperparamètres, d’ablations, de résultats par expert et de shooting sans nouveau calcul scientifique.

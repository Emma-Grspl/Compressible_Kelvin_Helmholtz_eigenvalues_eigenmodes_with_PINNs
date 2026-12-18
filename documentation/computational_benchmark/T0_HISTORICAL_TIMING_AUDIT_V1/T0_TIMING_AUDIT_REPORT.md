# T0 — Audit exhaustif des timings historiques

**Version :** V1 — 2026-12-14  
**Périmètre :** inventaire documentaire et agrégations légères uniquement  
**Repository audité :** `/Users/emma.grospellier/Documents/ARTICLE_KH`  
**Exécutions interdites et non réalisées :** benchmark, inférence, shooting, reconstruction modale, chargement de modèle, entraînement, job Slurm.

## 1. Décision principale

Les archives permettent de réutiliser exactement les timings directs et spectral/modaux de la release supersonique `NEAREST_ANCHOR_V1`, et de réutiliser avec qualification les timings directs et spectraux subsoniques. Elles ne permettent pas de fermer un benchmark computationnel inter-régimes : la durée de reconstruction modale subsonique n'a jamais été persistée, le direct subsonique a été mesuré sur une grille native d'environ 4 848 points avec quatre threads alors que le direct supersonique final emploie 241 points et un thread, et le modèle CPU subsonique n'est pas prouvé.

Le statut du benchmark computationnel reste donc **NOT_CLOSED**. Aucune valeur historique n'est réinterprétée comme une mesure qu'elle n'est pas.

## 2. Contrat de coût retenu

- **Direct PINN** : `T_direct = T_routing + T_neural_spectral + T_neural_modal`, modèles préchargés, CPU, grille physique commune de 241 points, scoring scientifique exclu. Le temps de chargement est rapporté séparément.
- **PINN-seeded shooting** : `T_hybrid = T_routing + T_neural_spectral + T_shooting + T_modal_reconstruction + T_numeric_certification`, mais seulement si chaque terme est effectivement exécuté. Une archive de seed déjà produite ne doit pas être recomptée comme une inférence.
- **Random shooting** : `T_random = T_random_initialization + T_shooting + T_modal_reconstruction + T_numeric_certification`.
- **Multistart séquentiel** : cumul jusqu'au premier certificat numérique, jamais jusqu'à un succès scientifique `TEST` dépendant d'une référence.
- **Coût amorti futur** : somme de toutes les durées des évaluations, succès et échecs inclus, divisée par le nombre de succès conjoints. Une médiane de latences réussies n'est pas ce coût.

## 3. Résidu de raccordement et solveur effectivement appelés

Le cœur Riccati physique partagé intègre `gamma = p'/p` depuis les deux bords jusqu'au point de raccordement. L'objectif renvoie le vecteur brut

`r = [kappa_left - kappa_right, q_left - q_right]`,

et la certification utilise sa norme euclidienne après une nouvelle évaluation. Il n'existe pas de dénominateur de normalisation composante par composante dans ce résidu. Le mot « normalisé » ne peut décrire ici que l'invariance d'amplitude de `gamma=p'/p`, pas une renormalisation de `delta_kappa` ou `delta_q`.

Les deux régimes partagent le noyau DOP853, l'optimisation `least_squares(method="trf", jac="3-point")`, cinq fallbacks ordonnés et la sélection du premier candidat certifié. Les adaptations physiques ne sont pas interchangeables : le sous-sonique impose `c_r=0` et paramètre `c_i` jusqu'à 1 ; le supersonique conserve `c_r>=0` et borne `c_i` à 0,2 dans la campagne auditée. Les certificateurs modaux ne sont pas identiques par simple identité de code.

## 4. Timings directs

### 4.1 Sous-sonique historique

La table `LATENCY_BY_POINT.csv` contient 18 000 points, soit 2 000 points pour chacune des neuf configurations `(budget, seed)`. `bench.py` charge un prédicteur une fois par chart, exécute cinq warmups sur le premier point, puis trois répétitions chronométrées par point avec `perf_counter_ns`. `torch.set_num_threads(4)` et l'interop est fixé à un thread.

- grille native : 4 772 à 4 969 points, moyenne 4 848,1715, médiane 4 832 ;
- spectral, médiane des 18 000 médianes de trois répétitions : 0,388668 ms ; moyenne 0,410528 ms ; p95 0,526403 ms ;
- total direct, médiane : 55,065038 ms ; moyenne 73,048784 ms ; p95 120,918544 ms ;
- périmètre spectral : routage + sortie spectrale ;
- périmètre complet : routage + sortie spectrale + reconstruction neuronale sur la grille native ;
- chargement et scoring exclus ; le chargement est imprimé mais non persisté.

Le wrapper Slurm déclare `fdb@cpu`, `cpu_p1`, quatre CPU et `OMP/MKL=4`. Les hôtes sont persistés dans les fichiers bruts, mais pas le modèle CPU. La preuve matérielle est donc **cluster/partition déclaré, CPU inconnu**.

### 4.2 Supersonique nearest-anchor définitif

La table finale contient 6 000 points, trois atlas de 2 000. Le modèle CPU `Intel Xeon Gold 6248 @ 2.50 GHz` est persisté pour chaque ligne. Le manifeste impose un thread, cinq warmups, 241 points sur `[-12,12]`, route préassignée, checkpoint préchargé, chargement et scoring exclus.

- spectral : somme 2,28978505 s ; moyenne 0,381631 ms ; médiane 0,383542 ms ; p95 0,429037 ms ;
- modal : somme 63,725853 s ; moyenne 10,620976 ms ; médiane 10,713851 ms ; p95 11,224536 ms ;
- total : somme 66,015638 s ; moyenne 11,002606 ms ; médiane 11,103860 ms ; p95 11,636751 ms.

Le manifeste pointe toutefois vers un wrapper Lustre de SHA-256 déclaré `fefbf474…` absent de la copie locale. Le contrat et les résultats sont vérifiés, mais l'appel final ne peut pas être redérivé ligne par ligne depuis ce wrapper localement. `PIPELINE/time_direct_pinn.py` est une base historique analogue, non une preuve d'identité binaire.

### 4.3 Comparabilité

Les deux expériences ne sont pas directement comparables : 241 versus environ 4 848 points, un versus quatre threads, CPU prouvé versus inconnu, une répétition pointwise finale versus médiane de trois. Les comparaisons historiques directes entre régimes doivent rester descriptives. T1 est nécessaire pour une mesure commune.

## 5. Shooting spectral et fallbacks

### 5.1 Sous-sonique PINN-seeded, final C1

Les 18 000 lignes possèdent toutes `solve_total_s`, `objective_calls`, `n_fallback_optimizations` et `integration_failures`.

- racines certifiées : 18 000 ; modes C1 : 18 000 ; succès conjoints : 17 991 ;
- somme `solve_total_s` : 5 633,845840 s ; moyenne 0,312991 s ; médiane 0,286928 s ; p95 0,438648 s ;
- 186 883 appels objectif, médiane 10 ;
- 18 198 optimisations/fallbacks, maximum 2 par point ;
- échecs d'intégration persistés : 0.

`solve_total_s` entoure seulement la recherche de racine et les fallbacks. Il exclut l'inférence PINN qui a produit le seed, la reconstruction modale et le scoring scientifique.

### 5.2 Sous-sonique random, final C1

Les 6 000 lignes possèdent les mêmes champs de timing.

- racines certifiées : 4 581 ; modes C1 : 4 581 ; succès conjoints : 4 580 ;
- somme `solve_total_s` : 37 201,530327 s ; moyenne 6,200255 s ; médiane 0,687156 s ; p95 26,988126 s ;
- 523 252 appels objectif, médiane 22, p95 340, maximum 892 ;
- 15 851 optimisations/fallbacks, médiane 1, p95 et maximum 10 ;
- échecs d'intégration persistés : 0.

Les RNG seeds 11939, 24471 et 39077 et chaque `seed_ci` sont archivés. La source exacte ayant généré la loi finale n'a pas été retrouvée. L'intervalle empirique ne suffit pas à certifier une distribution. Le helper `random_plan` restauré se déclare proposé et ne doit pas être assimilé à la loi finale.

### 5.3 Supersonique nearest-anchor

`ALL_POINTWISE.csv` contient 12 000 lignes : trois atlas PINN-seeded et trois réalisations random. Les colonnes séparent initialisation, inférence PINN, solve, pipeline spectral, modal et total. Le même Xeon Gold 6248 est prouvé dans les lignes.

PINN-seeded : 5 871 racines certifiées, 5 847 succès conjoints. Les sommes totales par atlas sont 3 448,624 s, 3 386,847 s et 3 315,296 s. Random : 3 095 racines certifiées, 3 079 succès conjoints ; sommes totales 37 442,499 s, 40 120,020 s et 39 781,367 s.

Dans `shooting_roots.py`, `initialization_seconds` mesure seulement la préparation/projection random ; l'inférence PINN est persistée séparément lorsque réellement exécutée. `spectral_pipeline_seconds = initialization + pinn_inference + solve`. Dans `shooting_modal_fix1.py`, le chronomètre modal s'arrête avant le chargement de la référence et le scoring. Les points sans racine ont un modal nul et ne doivent pas entrer comme reconstructions instantanées.

La release pré-nearest `FIX1` existe encore mais est **INCOMPATIBLE** avec la comparaison canonique ; elle n'est pas fusionnée avec les résultats nearest-anchor.

## 6. Certification, multistart et branchement

- seuil spectral documenté : norme du résidu frais <= `1e-8` ;
- cinq fallbacks ordonnés ; arrêt au premier candidat numériquement certifié ;
- aucune référence classique n'est transmise au solveur ;
- les relectures multistart sont rétrospectives et réutilisent des sorties single-start ;
- leurs permutations sont corrélées et ne constituent pas des campagnes indépendantes ;
- le critère d'arrêt admissible est `root_certified && modal_numeric_C1_pass`, jamais un label `TEST`.

Les six ordres subsoniques aboutissent chacun à 1 954 racines/modes certifiés et 1 953 succès conjoints, avec 2 589 à 2 664 tentatives. Le temps modal y est nul parce qu'il est indisponible, pas parce que la reconstruction serait gratuite.

## 7. Reconstruction modale subsonique : manque irréductible de T0

Sur 24 000 tentatives single-start :

- 22 581 racines et modes numériquement certifiés ;
- 22 571 succès conjoints ;
- 10 échecs spectraux parmi les racines certifiées ;
- 1 419 cas sans racine certifiée ;
- 12 324 initialement `SCORED` ;
- 10 257 initialement `REF_WINDOW_NOT_COVERED`, ensuite rescored sur support étendu sans changement de racine ;
- 1 419 `NO_CERTIFIED_ROOT`.

Les 10 257 cas hors fenêtre de référence ne sont pas des échecs numériques. Le close-out confirme la revalidation des 22 581 modes mais ne contient aucune durée modale. La majorité des chemins historiques vers les modes sont cassés dans la copie locale ; 133 backups partiels et un dérivé de 890 références ne remplacent pas le paquet racines exhaustif. Un replay exhaustif exact doit donc attendre le préflight Jean Zay ou un paquet de racines autonome validé.

## 8. Matériel, logiciels et preuve

La classification utilisée est stricte : matériel **prouvé** seulement lorsqu'il est persisté dans les sorties ; **déclaré** pour les directives Slurm ; **probable** n'est jamais utilisé comme preuve ; **inconnu** sinon. Les versions Python/NumPy/SciPy/Torch et les modèles CPU doivent être capturés par la future campagne. Aucun environnement historique incomplet n'est extrapolé.

## 9. Contradictions et limites documentaires

1. Certaines synthèses antérieures parlaient d'un résidu « normalisé » ; l'implémentation renvoie les deux écarts bruts. Seule la variable logarithmique est amplitude-invariante.
2. Des anciens jobs random subsoniques `MSTAB17/1234` ne sont pas la campagne C1 finale et ne prouvent pas sa loi random.
3. Le wrapper exact nearest-anchor direct est hashé dans le manifeste mais absent localement ; la base `time_direct_pinn.py` ne doit pas être substituée silencieusement.
4. Les zéros modaux des lignes sans racine supersonique sont des non-exécutions, pas des latences.
5. Les 10 257 cas subsoniques hors support historique sont des limites de référence, non des failures de reconstruction.
6. La release V2 maintient explicitement le benchmark computationnel ouvert ; les timings historiques ne permettent pas de rétablir la figure retirée.

## 10. Conclusion T0

Les archives suffisent à publier des statistiques intra-régime correctement qualifiées et à préparer T1/T2. Elles ne suffisent pas à une affirmation de supériorité computationnelle inter-régimes. T1 doit harmoniser le direct sur CPU, un thread et 241 points. T2 doit d'abord restaurer ou valider les métadonnées de racines subsoniques, puis chronométrer la reconstruction fixed-root séparément ; un rerun spectral complet n'est nécessaire que si une comparaison end-to-end sur matériel identique est exigée.

# Audit scientifique et numérique croisé Kelvin–Helmholtz

**Date :** 2026-12-12  
**Périmètre :** dépôts Mac `KH_ARTICLE_SUBSONIC`, `KH_ARTICLE_SUPERSONIC` et dépôt commun canonique `ARTICLE_KH`.  
**Mode opératoire :** inspection statique, SHA-256, lecture de CSV/JSON et agrégations légères. Aucun entraînement, shooting, optimiseur, reconstruction modale coûteuse ou job Slurm n'a été exécuté.

## 1. Résumé et vocabulaire de preuve

Les deux projets résolvent le même problème réduit de pression autour de `U(y)=tanh(y)` et utilisent les mêmes grandeurs physiques `p`, `p_y` et `omega_i=alpha c_i`. Ils ne constituent toutefois pas une expérience où seul `M` change : domaines, variables spectrales libres, atlas, populations TEST, architectures, routage, entraînement et certificateurs historiques diffèrent.

Trois niveaux de preuve sont employés :

- **preuve directe** : code, configuration, résultat pointwise ou empreinte disponible localement ;
- **métadonnée déclarative** : manifeste ou rapport décrivant une exécution, sans source exécutée complète disponible ;
- **inférence auditée** : conclusion recomposée à partir d'artefacts concordants, explicitement limitée.

Verdict court : l'intégrité de l'import P4 et les nombres pointwise finaux sont vérifiés ; la comparabilité physique et les critères scientifiques sont suffisamment documentés pour l'article avec réserves ; la parité stricte du solveur/certificateur et les accélérations end-to-end entre régimes ne sont pas démontrées.

## 2. Inventaire canonique et intégration P4

### 2.1 Dépôt commun

Un unique dossier canonique existait à `/Users/emma.grospellier/Documents/ARTICLE_KH`. Il contenait déjà des sections `subsonic/`, `supersonic/` et `documentation/`; aucun second homonyme candidat n'a été retenu. L'arborescence scientifique existante n'a pas été réorganisée.

### 2.2 Archive importée

Source : `/Users/emma.grospellier/Documents/KH_ARTICLE_SUBSONIC/imports/KH_SUB_P4_HARMONIZED_20261212_V1/`.

- TAR : `KH_SUB_P4_HARMONIZED_20261212_V1.tar` ; SHA-256 `eb6a5d785a14353967d1c56b916ff2e8bf5c720f3baa8b12d07eb12bbbf400da` ; contrôle `shasum -a 256 -c` réussi.
- Destination : `subsonic/experiments/results/p4/KH_SUB_P4_HARMONIZED_20261212_V1/`.
- Procédure : copie vers un dossier de staging, comparaison exhaustive type/taille/SHA-256/cible de lien, puis renommage atomique ; aucune collision.
- Contenu : 3 781 fichiers réguliers, 98 208 017 octets, 8 liens symboliques, 1 105 répertoires ; zéro divergence source–destination.
- Preuve : `documentation/cross_regime_audit/KH_P4_IMPORT_MANIFEST.json`, une entrée par objet, et copie identique sous `documentation/migration/`.

Les huit liens symboliques ont été conservés à l'identique. Ils pointent vers `/lustre/fswork/...` et sont donc rompus sur ce Mac. Ce choix préserve la provenance mais l'import n'est pas autonome pour rejouer P4.

## 3. Problème physique commun

### 3.1 Équation et conventions

**Preuve directe.** Les deux régimes utilisent

`p_yy - 2 U_y/(U-c) p_y - alpha^2 [1-M^2(U-c)^2] p = 0`, avec `U=tanh(y)`.

La variable de Riccati est `gamma=p_y/p=kappa+i q`. Les exposants de décroissance sont construits avec `alpha sqrt(1-M^2(U_±-c)^2)` et la racine principale rendue de partie réelle positive. La convention modale supersonique explicite est `exp[i alpha (x-c t)]`, donc `omega_i=alpha c_i`.

Sources :

- `supersonic/benchmarks/shooting/PIPELINE/p1_riccati_physical_v1.py`, `flow` lignes 166–168, `gamma_rhs` 171–184, `endpoint_gamma` 187–217 ;
- `subsonic/classical/source/subsonic/shooting_subsonic.py`, `phase_speed`, `asymptotic_decay_rates`, `riccati_rhs` lignes 96–153 ;
- `supersonic/reports/documentation/MANUSCRIPT_AUDITS/SECTION_02_PHYSICAL_MODEL_AUDIT.md`, lignes 15–25 et 184–227.

**Équivalence mathématique.** Le subsonique impose `c=i c_i` et donc `c_r=0`; le supersonique optimise `c_r` et `c_i`. La forme de l'ODE n'est pas différente.

**Limite.** L'échelle primitive définissant précisément le nombre de Mach n'est pas documentée ; seul son rôle algébrique dans `1-M^2(U-c)^2` est vérifié. Le manuscrit ne doit pas inventer une définition dimensionnelle.

### 3.2 Champs reconstruits et collision de notation

Les deux projets emploient `p_y=(kappa+i q_Riccati)p`. Dans les jeux subsoniques, le nom `q` désigne souvent directement `p_y`; ce n'est pas le `q_Riccati=Im(gamma)` supersonique. Les relations primitives compatibles dans les deux dépôts sont `rho'=M^2 p`, `v'=-p_y/[i alpha (U-c)]` et `u'=-(U_y v'+i alpha p)/[i alpha(U-c)]`.

Source détaillée : audit Section 2, lignes 229–267. L'article doit employer deux symboles distincts pour éviter l'ambiguïté.

## 4. Audit des atlas subsoniques

### 4.1 P1 et P2 ne sont pas P3

P1 est une expérience à point fixe et P2 un sweep à Mach fixé ; leurs sources gelées sont respectivement :

- `subsonic/experiments/results/p1/fixed_M_alpha_snapshot/frozen_campaign/run_p1_single_point_physics_only_20k.py` ;
- `subsonic/experiments/results/p2/fixed_M_alpha_sweep_snapshot/frozen_campaign/run_p2_fixed_mach_alpha_sweep.py`.

Ils ne possèdent ni les 50 charts, ni le routeur P3, ni la même supervision modale finale. Leurs conventions ne sont donc pas généralisées à P3. Les sources exactes de certaines reconstructions historiques P1/P2 sont signalées absentes dans `subsonic/evaluation/validation/provenance/publication_v1_manifests/MISSING_DEPENDENCIES.csv`.

### 4.2 P3 canonique

**Preuve directe.** L'atlas C50/N720 possède 50 rectangles recouvrants dans `(M,eta)`, `eta=alpha/sqrt(1-M^2)`, 720 coordonnées TRAIN uniques et 864 allocations locales. La construction combine 320 points Sobol globaux et 8 points Sobol par chart ; TEST2000 est généré ensuite et disjoint.

Source : `subsonic/evaluation/validation/provenance/ARTICLE_P3_SECTION_43_ATLAS_CONSTRUCTION_AUDIT.md`, lignes 21–35, 41–90 et 92–115.

Le routeur conserve les rectangles contenant le point, puis minimise `(aire, distance quadratique normalisée au centre, chart_id)` avec tolérance `5e-10`. Il sélectionne un seul expert ; aucun mélange ni terme de couture n'impose une continuité globale. Source : même audit, lignes 216–236 ; implémentation `scripts/evaluation_core.py:route` dans chaque release P3.

Les budgets N680/N720/N800 et seeds 1234/2345/3456 réutilisent la géométrie C50. Les neuf produits P4 finaux ont chacun 2 000 IDs TEST uniques.

### 4.3 Architectures, représentations et entraînement P3

Trois familles sont figées : 24 `pq_etaaware`, 17 `pQscaled`, 9 `pq_legacy`. Toutes reconstruisent les mêmes champs physiques `(p,p_y)` ; `pQscaled` apprend `Q=p_y/alpha`, `pq_etaaware` enrichit l'encodage en coordonnées subsoniques. Ce sont des adaptations de conditionnement, non trois observables différentes.

Source : audit atlas, lignes 170–198 ; exemple exécuté `subsonic/experiments/results/p3/c50_all17_campaigns/C50_N680_N720_N800_SEED_REPRO_V1_20261107/N720/seed_2345/configs/experts/ULTRALOW_M002_006_eta002_006.json`.

Le modèle typique emploie largeur 256, profondeur 7, 12 fréquences ; le réseau spectral `CiAtlasNet` a largeur 96 et profondeur 3. Les stages exécutés sont `primary -> prefit -> joint`. `train_stage.py:run` utilise AdamW, `CosineAnnealingLR` en PRIMARY, un préfit spectral sans scheduler, puis une `LambdaLR` cosinus en JOINT ; clipping de norme 10 ; float64 en PRIMARY, float32 ensuite. Les configurations déclarent 3 000 pas de préfit, jusqu'à 40 000–45 000 epochs pour les stages de champ selon le chart, `w_ci=1000`, `w_p=w_q=1`, et un choix par minimum de loss TRAIN pré-update avec poids post-update sauvegardés.

Preuves :

- `.../N720/seed_2345/scripts/train_stage.py`, fonctions `seed_all`, `make_field`, `run`, lignes 10–18 et 61–136 ;
- `.../configs/global/modal_supervision.json` ;
- `.../configs/experts/*.json` ;
- `.../provenance/CHECKPOINT_ARGS_50_COMPLETE.json`.

Réserve : des champs de provenance portent encore des valeurs historiques seed 1234 dans le manifeste de checkpoint initial, alors que les configurations exécutées 2345/3456 portent leurs seeds propres. L'identité opérationnelle doit être celle des configs et SHA des atlas finaux, pas une généralisation du manifeste initial.

### 4.4 Checkpoints subsoniques

Le dépôt commun contient 50 checkpoints canoniques sous `subsonic/atlas/models/p3_atlas/checkpoints/*/joint/model_state.pt`, correspondant à l'atlas de base. L'archive P4 n'embarque aucun `.pt` et `PROTOCOL_STATUS.txt` précise que l'archive P3 originale reste sur STORE. Les 450 poids correspondant aux neuf combinaisons budget/seed ne sont donc pas tous autonomes dans l'import.

## 5. Audit de l'atlas supersonique

### 5.1 Géométrie, données et route

L'atlas final comporte 17 experts couvrant `1<=M<=2` et environ `0.04695<=alpha<=0.36`, avec 246 coordonnées classiques uniques, 358 allocations locales et 2 000 cibles FIX1 disjointes des coordonnées TRAIN.

La route finale n'est pas un routeur géométrique autonome : `supersonic/classical/references/FIXED_ROUTING_2000.csv` (répliqué dans les manifests de release) assigne directement chaque `target_id` à un expert/checkpoint. Cette table a été sélectionnée pendant le développement avec REF2000. Source : `supersonic/reports/documentation/MANUSCRIPT_AUDITS/SECTION_04_NEURAL_METHODOLOGY_AUDIT.md`, lignes 155–164.

### 5.2 Architectures et représentations

Seize experts utilisent `(kappa,q,log A)` et PINN_02 prédit directement `(Re p, Im p, Re p_y, Im p_y)`. Chaque expert possède un réseau spectral, deux sous-réseaux modaux internes et un gate ; le gate interne ne doit pas être confondu avec le routeur inter-experts.

Entrées spectrales : `(a,a^2,a^3,m,m^2,a m)` après normalisation locale de `alpha,M`. Sorties : `c_r` par `tanh` et `c_i=ci_floor+ci_max sigmoid`; la borne effective supérieure vaut `0.250001`, non `0.25` exactement. Réseau standard 6–96–96–96–2, PINN_01 largeur 144. Modal : deux MLP 28–256×7, encodage de Fourier, coordonnée compacte `y=3 xi/(1-xi^2)`.

Source : audit Section 4, lignes 17–85.

### 5.3 Entraînement

Stages : préfit spectral, modal/physique à spectre gelé, puis joint ; Adam, sans scheduler ni clipping dans les trainers sélectionnés. Protocole standard 2 000/4 000/4 000 pas, avec exceptions documentées. PINN_04 modifie à la fois le poids spectral (50 à 200) et les dénominateurs pointwise bornés de la loss spectrale ; il ne s'agit pas d'une simple variation de poids.

Source : `SECTION_04_NEURAL_METHODOLOGY_AUDIT.md`, lignes 127–143 et 165–184. Les schedules historiques exacts de PINN_02 et PINN_16 REFERENCE ne sont pas récupérés ; ne pas leur rétroattribuer le protocole standard des retrainings.

## 6. Solveurs de shooting

### 6.1 Supersonique : implémentation vérifiable

Le driver réel `shooting_roots.py:prepare` vérifie les SHA des sources, 12 000 tentatives single-start et l'absence de labels de référence dans l'entrée (lignes 107–165, 216–310). `run_task` produit les seeds, appelle `solve_with_fallbacks` sans référence et enregistre temps, appels, échecs et `reference_used_for_root_selection=False` (lignes 348–459 et 467–671).

Dans `p1_riccati_physical_v1.py` :

- DOP853 par défaut, intégration gauche/droite vers `matching_y` (`endpoint_gamma`, lignes 187–217) ;
- résidu vectoriel `[kappa_L-kappa_R, q_L-q_R]` (`RootObjective`, 220–279) ;
- `least_squares(method='trf', jac='3-point')` (`solve_once`, 287–368) ;
- paramétrisation `log_ci` ou `linear_ci`, `ci_floor=1e-12`, `ci_upper=0.20`, `cr>=0`, borne locale en `c_r` (`solve_once`, 300–344) ;
- racine acceptée si norme <=`1e-8`, `ci>floor`, `cr>=0` et aucune borne `ci` active (370–384) ;
- fallbacks parcourus séquentiellement, arrêt à la première racine acceptée (418–464).

La contrainte `cr>=0` est un choix de demi-branche numérique, non une condition physique démontrée.

### 6.2 Subsonique P4 C1 : preuve incomplète

Les rapports P4 déclarent une recherche 1D avec `c_r=0`, DOP853/TRF et certification C1. Toutefois les deux sources exactes exécutées, `kh_sub_shooting_1d.py` SHA `d4e512...bad0` et `kh_sub_modal_fixedroot_v1_1.py` SHA `b734562...2118`, ne sont pas présentes sur le Mac. Leurs hashes sont enregistrés dans `.../P4_PROTOCOL_CLOSEOUT.../01_PREFLIGHT/INPUT_CODE_SHA256.json`, mais les liens vers `/lustre` sont rompus.

Le fichier supersonique partagé `p1_riccati_physical_v1.py` et les plans ROOT/MODAL sont présents localement avec les SHA attendus. Cela ne suffit pas à prouver les adaptations subsoniques spécifiques.

Les solveurs subsoniques historiques disponibles localement ne doivent pas servir de substituts :

- `shooting_subsonic.py` utilise RK45, `minimize_scalar`, un mismatch scalaire `abs(gamma_L-gamma_R)` et un seuil `5e-2` ;
- `mstab17_subsonic_solver.py` utilise aussi RK45 et `minimize_scalar`, avec un second raccord d'amplitude.

Ils établissent l'équation et `c_r=0`, mais pas l'implémentation C1 P4. **Statut : paramètres P4 déclarés, implémentation exacte non vérifiable localement.**

## 7. Initialisations et absence de fuite TEST

### 7.1 PINN-seeded

Supersonique : `neural_seeds` ne produit que `(raw_cr,raw_ci)` ; `run_task` projette ces deux valeurs puis appelle le solveur. Aucun champ modal neuronal n'est transmis. Référence FIX1 chargée seulement au scoring dans `score_roots_fix1.py`, lignes 149–165.

Subsonique P4 : le preflight affirme que les 18 000 initialisations reproduisent les valeurs archivées et que la référence sert seulement au scoring. Cette affirmation est cohérente avec les tables pointwise, mais le driver subsonique exact manque : preuve déclarative renforcée, non preuve de code complète.

### 7.2 Random

Supersonique : seeds 11939/24471/39077 ; RNG par SHA-256 déterministe ; `c_r^0~U[0.02,0.60]`, `log c_i^0~U[log(1e-4),log(0.15)]`. Sources : `shooting_roots.py`, lignes 560–570, et `s4ab_final_4methods_v1_1.py:initial_guess`.

Subsonique : le preflight prouve par comparaison des 6 000 valeurs que le générateur utilisé est celui fondé sur l'index numérique TEST et non l'alternative textuelle. La loi exacte ne peut pas être certifiée par le code absent ; ne pas la déduire du supersonique.

## 8. Certification et métriques

### 8.1 Critères supersoniques vérifiés

S5 impose simultanément : `|Delta cr|<=0.01`, `|Delta cr|/max(|cr_ref|,0.05)<=0.10`, `|Delta ci|<=0.01`, `|Delta ci|/max(|ci_ref|,0.05)<=0.10`, `alpha|Delta ci|<=0.002`. Preuve : `score_roots_fix1.py`, lignes 207–230.

S8 interpole sur 241 points de `[-12,12]`, masque à 2 % du maximum natif de la pression de référence, exige au moins 32 points, utilise un facteur complexe unique issu de la pression et les seuils `p_rel_l2<=0.35`, `p_overlap>=0.90`, `dp_overlap>=0.80`. Preuve : `shooting_modal_fix1.py`, lignes 460–535. La reconstruction est reference-free et la référence n'est chargée qu'après reconstruction (346–454 et 640–658).

### 8.2 Subsonique harmonisé : contradiction de versions

Le rapport C1 initial `P4_SCIENTIFIC_SCORING.../REPORT.json` utilise `min_count=20` et hérite la classification directe historique. Le closeout `02_MODAL_COMMON/REPORT.json` décrit la règle commune `min_count>=32`, mais 10 257/24 000 cas shooting sont non scorables et les modes directs n'y sont pas rescored.

Une étape postérieure `P4_DIRECT_MODAL_COMMON_FINAL_V1_20261211/DIRECT_COMMON241_CONSOLIDATED.json` réévalue ensuite les 18 000 cas directs sur la grille commune, avec 890 références prolongées à valeur propre figée : 17 878 succès, zéro changement. Les métriques pointwise sont présentes, mais les 18 000 champs bruts ne sont pas persistés.

Conclusion : la réévaluation directe commune est vérifiée ; la parité stricte de tous les modes shooting et du certificateur numérique complet ne l'est pas. Le verdict antérieur `06_VERDICT/REPORT.json` est chronologiquement dépassé pour le seul point « direct non rescored », mais reste valide pour les autres réserves.

L'alignement complexe unique est explicite côté supersonique. Les tables P4 communes conservent les métriques finales, mais l'absence des scripts exacts et des champs empêche de prouver ligne par ligne la même application à `p_y` pour toute la population subsonique.

## 9. Résultats vérifiés indépendamment

Les comptages ci-dessous ont été recomposés directement depuis les CSV pointwise, sans exécuter de modèle.

### 9.1 Subsonique P4

| Méthode | Lignes | Succès conjoints | SHA source |
|---|---:|---:|---|
| PINN direct, 9 configurations | 18 000 | 17 878 | `a5e750df...291587e7` |
| PINN-seeded shooting | 18 000 | 17 991 | `e7fc9f68...325c4e6c` |
| Random shooting | 6 000 | 4 580 | `555e596e...702d460f` |

Les neuf succès directs sont exactement 1984/1984/1984, 1984/1987/1988 et 1991/1989/1987 pour N680/N720/N800 et seeds 1234/2345/3456. Chaque CSV commun contient 2 000 IDs TEST uniques et `joint_changed=0`.

### 9.2 Supersonique

Direct : REFERENCE 1 924, SEED_2345 1 858, SEED_3456 1 877 succès conjoints sur 2 000. Shooting PINN-seeded : 1 944, 1 952, 1 958, soit 5 854/6 000. Random : 1 077, 1 010, 992, soit 3 079/6 000.

Sources et SHA :

- `supersonic/evaluation/results/{REFERENCE,SEED_2345,SEED_3456}/POINTWISE_FIX1_2000.csv`, SHA `25a7...c5a0`, `8238...f5d4`, `8aa5...67f0` ;
- `supersonic/benchmarks/shooting/MODAL_RESULTS_FIX1_V1/full/ALL_POINTWISE.csv`, SHA `29ce4a6f...e335c9`.

La transition directe -> shooting est +20/+94/+81 succès, total +195. Ce résultat mesure FIX1 et le routage figé ; il ne prouve pas une supériorité globale dans tout le domaine physique.

## 10. Random multistart

### 10.1 Supersonique

`RANDOM_MULTISTART_POINTWISE.csv` contient 36 000 lignes (6 ordres × 3 budgets × 2 000 cibles), SHA `b6f40dd5...4dc`. Une recomposition indépendante depuis `ALL_POINTWISE.csv` confirme sur 36 000/36 000 lignes l'arrêt au premier `modal_status=EVALUATED`, le nombre de tentatives et la seed sélectionnée, sans consultation de `joint_pass`. Les résultats sont donc cohérents avec « first numerically certified mode ».

Réserve : le script générateur de `FINAL_ANALYSIS_V1` n'est pas archivé ; la règle est vérifiée par recomposition des entrées/sorties, pas par inspection du générateur exécuté.

### 10.2 Subsonique

Le closeout construit un OR post-hoc des labels scientifiques, compte toujours les `k` starts et n'applique aucune règle séquentielle déployable. À budget 3 : 1 953 succès conjoints et 1 954 points avec au moins une racine certifiée. Source : `03_MULTISTART/REPORT.json`, champ `selection_policy`.

Il est donc incorrect de présenter les random multistart subsonique et supersonique comme le même protocole : l'un est un OR rétrospectif, l'autre est cohérent avec un arrêt numérique séquentiel.

## 11. Timings et coût

Supersonique : Intel Xeon Gold 6248, un thread CPU. Les checkpoints directs sont préchargés, route préassignée, exécution warm ; chargement et scoring de référence exclus. Les temps shooting additionnent `spectral_pipeline_seconds+modal_seconds`, avec modal nul si aucune reconstruction n'est tentée. Valeurs utilisables dans ce périmètre : direct 0.011356 s moyen, PINN-seeded 1.7072 s, random 19.5573 s sur 6 000 cas.

Subsonique : les temps C1 shooting décrivent la phase spectrale (`solve_total_s` malgré son nom) ; la durée modale par point n'est pas archivée. Le direct indique explicitement `NO_FULL_END_TO_END_TIMES_MEASURED`. Les valeurs historiques GPU direct et CPU shooting ne doivent pas être additionnées pour annoncer une latence hybride mesurée.

Conclusion : les distributions internes à chaque campagne sont publiables avec leur périmètre. Aucun speedup end-to-end homogène subsonique/supersonique n'est défendable.

## 12. Six points REVIEW P4 : verdict indépendant

| Point | Verdict | Motif |
|---|---|---|
| Détails du solveur numérique | NON DÉMONTRÉ localement | Deux sources C1 subsoniques exactes absentes ; hashes seuls. |
| Définitions communes de scoring | VALIDÉ AVEC RÉSERVES | Direct commun 18k terminé ; C1 initial `min_count=20`, shooting commun 10 257 non scorables, certificateur complet non rejoué. |
| Comptages appariés | VALIDÉ | CSV pointwise et totaux recomptés ; IDs uniques. |
| Random multistart | INCOHÉRENT avec une revendication séquentielle | OR TEST post-hoc, pas arrêt à première certification numérique. |
| Timing CPU end-to-end | NON DÉMONTRÉ | Phase modale subsonique absente ; direct sans end-to-end homogène. |
| Archivage des modes directs bruts | VALIDÉ AVEC RÉSERVES | Métriques 18k persistées, champs bruts non persistés. |

## 13. Ce qui est comparable et ce qui ne l'est pas

**Commun rigoureux :** ODE réduite, `U=tanh y`, `gamma=p_y/p`, croissance `alpha c_i`, grandeurs physiques comparées, seuils scientifiques déclarés, séparation conceptuelle racine/certification/S5/S8.

**Mathématiquement équivalent :** représentations modales différentes reconstruites vers `(p,p_y)` ; formes divisée et non divisée de l'ODE.

**Adaptation physique nécessaire :** `c_r=0` dans la branche subsonique étudiée contre `(c_r,c_i)` libres dans le supersonique ; coordonnée `eta` subsonique ; structure de branches/far field plus délicate en supersonique.

**Choix méthodologiques distincts :** 50 contre 17 experts, Sobol contre ancres locales historiques, AdamW/stages longs contre Adam 2k/4k/4k, route géométrique subsonique contre table post-hoc FIX1, familles modales, architectures et losses.

**Incohérences potentielles :** min-mask 20 versus 32 dans les étapes P4 ; multi-start OR versus arrêt certifié ; parité de certificateur non rejouée ; absence du code C1 subsonique.

## 14. Recommandations pour l'article

Affirmations défendables :

1. même problème réduit de pression et mêmes observables physiques ;
2. deux protocoles d'atlas adaptés à des régimes et domaines différents ;
3. résultats pointwise finaux sur deux supports TEST distincts ;
4. gain du PINN-seeded shooting sur les campagnes figées ;
5. coûts internes aux campagnes, avec matériel et périmètre explicites.

Affirmations à éviter :

- « seul le Mach diffère » ;
- « parité stricte des solveurs et certificateurs démontrée » ;
- « FIX1 est un holdout vierge » ou « décrit la frontière de stabilité » ;
- « routeur supersonique autonome généralisable » ;
- « random multistart identique dans les deux régimes » ;
- « accélération end-to-end commune » ;
- « les architectures différentes sont imposées par la physique » ;
- « les champs bruts directs subsoniques 18k sont archivés ».

Une clarification documentaire suffit pour la plupart de ces limites. Une démonstration de parité stricte exigerait en revanche de restaurer les sources C1 exactes, le certificateur complet et les champs directs ou de réaliser une nouvelle réévaluation contrôlée ; cette expérience n'a pas été lancée dans cet audit.

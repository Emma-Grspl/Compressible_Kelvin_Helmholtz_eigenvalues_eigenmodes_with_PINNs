# Audit des résultats expérimentaux définitifs P1/P2 — checkpoints `model_best.pt`

Date de l'audit : 2026-11-24  
Dépôt : `KH_ARTICLE_SUBSONIC`  
Statut : audit en lecture seule des résultats existants.

## 1. Périmètre et règle de sélection

Pour cet audit, les seuls checkpoints admis comme checkpoints article sont les quinze fichiers `model_best.pt` enregistrés dans `models/MODEL_REGISTRY.csv` avec la sélection `FROZEN_BEST_NON_TERMINAL` : cinq P1, cinq P2 physics-only et cinq P2 hybrides.

Les statistiques provenant exclusivement de `checkpoint_epoch_20000.pt` ne sont pas utilisées comme résultats des modèles sélectionnés. Les trajectoires jusqu'à 20 000 epochs restent exploitables pour décrire la dynamique d'optimisation, à condition que leurs valeurs terminales soient explicitement nommées comme telles.

Cette règle remplace, pour la rédaction de l'article, la recommandation historique des rapports `P1_FROZEN_RESULTS_2026-09-24.md` et `P2_FROZEN_RESULTS_2026-09-25.md`, qui donnaient la priorité aux checkpoints terminaux. Ces rapports restent des sources historiques sur les campagnes, mais leurs tableaux terminaux ne définissent pas les performances finales retenues ici.

Une vérification SHA256 en lecture seule confirme que les quinze fichiers locaux correspondent exactement à `models/MODEL_REGISTRY.csv` et à `results/uncertainty/jean_zay_final_run/p12_best/P12_BEST_CHECKPOINT_MANIFEST.csv`. L'audit local antérieur `validation/local_inference_20261122/CHECKPOINT_LOADABILITY.csv` indique également `PASS` pour le chargement strict des quinze modèles.

## 2. Identité exacte des checkpoints article

### P1 physics-only

| Seed | Checkpoint local | SHA256 |
|---:|---|---|
| 1234 | `models/p1_best/seed_1234/model_best.pt` | `fad2449281c171902df53aad467c3fd2228e6f4319d32b5a157dd7ce3218c71b` |
| 2345 | `models/p1_best/seed_2345/model_best.pt` | `2e0069e6cd10dd774771d945b2dc6b6ca08c7f6fb812cf353bef8eb6a37efdf7` |
| 3456 | `models/p1_best/seed_3456/model_best.pt` | `490e2271f83faeb04110f54de1ca06751091d50e9f3764c6ab63d76cb4ca5a60` |
| 4567 | `models/p1_best/seed_4567/model_best.pt` | `ac114b5d4a4e9155377b75e64615c8f84e147473f9a87b0d7b12faa145bcb2c8` |
| 5678 | `models/p1_best/seed_5678/model_best.pt` | `b67f71cc243821afabc2862cbfa5e40900cd6210cd499bd6f4dce0b2c6c4e7dd` |

### P2 physics-only

| Seed | Checkpoint local | SHA256 |
|---:|---|---|
| 1234 | `models/p2_best/physics_only/seed_1234/model_best.pt` | `07326189244b70d8b0e39809e27a823e6c70993e4630d7516864cc7c3ee57987` |
| 2345 | `models/p2_best/physics_only/seed_2345/model_best.pt` | `7be5c9363f50636295959791a60305c295ce0e3d501e6e218bfb0a554e963556` |
| 3456 | `models/p2_best/physics_only/seed_3456/model_best.pt` | `d77482363c79ff8e91e42570e25571b87a25c183ff4472c85d24daa5758bac5b` |
| 4567 | `models/p2_best/physics_only/seed_4567/model_best.pt` | `dfc9130d66ef5ee012d6098e6c059483b5ddc8b6f697786f57d96eccf1f06cf2` |
| 5678 | `models/p2_best/physics_only/seed_5678/model_best.pt` | `40ee4132927322a402d96692733846d5c08de8632dc1296d2e0e65a8aa9279ac` |

### P2 hybride

| Seed | Checkpoint local | SHA256 |
|---:|---|---|
| 1234 | `models/p2_best/hybrid/seed_1234/model_best.pt` | `fcfc958591c4beef982b81028abf8b164052cc6adf2338e1ab42bff84881bb18` |
| 2345 | `models/p2_best/hybrid/seed_2345/model_best.pt` | `836b6051658a30ab7a581eb452983c7b466b9a690f140485349b134af1e856c9` |
| 3456 | `models/p2_best/hybrid/seed_3456/model_best.pt` | `db644ffa29ba74385469fee42ae1f317fdca241dcbcc8fae63f09a95b69c2c89` |
| 4567 | `models/p2_best/hybrid/seed_4567/model_best.pt` | `a9ca44fe4a38822bab99ce170c8d62bb078bd799cb220811bd81a56885dfb628` |
| 5678 | `models/p2_best/hybrid/seed_5678/model_best.pt` | `a75e6fbda02f3766601c460c2390e9524ec049d1c69a24070718ebe9dac4d926` |

Les manifests ne donnent pas l'epoch de sauvegarde de chaque `model_best.pt`. Les champs `best_ci_epoch` du fichier de trajectoire P1 désignent l'epoch enregistré le plus proche de la valeur propre classique. Ils ne doivent pas être présentés comme les epochs des checkpoints `model_best.pt`.

## 3. Métriques et populations réellement disponibles

### Évaluation spectrale

La métrique est

\[
e_{c_i}=|c_i^{\mathrm{PINN}}-c_i^{\mathrm{classical}}|.
\]

`P12_BEST_SPECTRAL.csv` contient :

- cinq lignes P1, une par checkpoint à `M=0.5`, `alpha=0.5`, mais la référence P1 y est marquée absente ;
- 605 lignes P2 physics-only et 605 lignes P2 hybrides, soit 121 nombres d'onde pour chacune des cinq graines et de chaque variante ;
- la mention explicite `checkpoint_type=model_best`.

Pour P1, la référence certifiée est fournie séparément par `P1_BEST_VS_CLASSICAL_REFERENCE_V1.csv` et par l'audit modal indépendant.

### Évaluation modale indépendante

La source principale est `P12_BEST_MODAL_INDEPENDENT_115.csv`. Le validateur a chargé les quinze `model_best.pt` et a contrôlé leur SHA256 contre le manifest. La population est :

- P1 : cinq évaluations à `alpha=0.5` ;
- P2 physics-only : 55 évaluations, soit cinq graines × onze valeurs de `alpha` ;
- P2 hybride : 55 évaluations sur les mêmes couples graine–`alpha`.

La grille P2 est

`0.10, 0.17, 0.24, 0.31, 0.38, 0.45, 0.52, 0.59, 0.66, 0.73, 0.80`.

Le validateur utilise 801 positions compactes sur `xi in [-0.95,0.95]` et restreint chaque comparaison au domaine commun avec la trajectoire classique. Les références modales viennent du solveur `Mstab17SubsonicSolver`. La pression PINN est reconstruite par intégration de `gamma=p_y/p`, normalisée par `p(0)=1`, puis alignée par le scalaire complexe optimal

\[
a=\frac{p_{\mathrm{PINN}}^*p_{\mathrm{ref}}}
        {p_{\mathrm{PINN}}^*p_{\mathrm{PINN}}}.
\]

Les métriques citées dans ce rapport sont :

- `p_rel_l2_complex_optimal_gauge` : erreur relative L2 de pression après cet alignement ;
- `gamma_rel_l2_full` : erreur relative L2 de la variable complexe de Riccati sur le domaine commun ;
- `q_rel_l2_core` : erreur relative de la partie imaginaire de `gamma` sur le cœur défini par `|p_ref| >= 0.15 max|p_ref|`.

Le validateur précise que sa métrique de pression indépendante n'est pas démontrée identique à l'ancienne métrique `P2_FINAL_modal_points.p_rel`. Les deux ne doivent pas être fusionnées.

## 4. Résultats P1 aux checkpoints `model_best.pt`

La référence classique est `ci_ref=0.2673259130218137`. Son incertitude numérique estimée dans l'export d'incertitude est environ `1.234e-12`, très inférieure aux erreurs PINN observées.

| Seed | `ci_pred` | `|Delta ci|` | Erreur pression `e_p` | Erreur `e_gamma` | Erreur `q_R` cœur |
|---:|---:|---:|---:|---:|---:|
| 1234 | 0.2525324821 | 0.0147934309 | 0.0166332453 | 0.0511692387 | 0.1044769570 |
| 2345 | 0.2568825185 | 0.0104433945 | 0.0079797551 | 0.0261500309 | 0.0690541442 |
| 3456 | 0.2620120943 | 0.0053138188 | 0.0214505782 | 0.0643886476 | 0.1418890363 |
| 4567 | 0.2533472180 | 0.0139786950 | 0.0162908490 | 0.0508343980 | 0.1372843010 |
| 5678 | 0.2562626898 | 0.0110632232 | 0.0090476547 | 0.0295092043 | 0.0812328842 |

Provenance de chaque ligne : `P12_BEST_MODAL_INDEPENDENT_115.csv`, checkpoint identifié par son chemin et son SHA256.

Les agrégats figés existants sont :

| Population | `n` | Moyenne `|Delta ci|` | Médiane `|Delta ci|` | Maximum `|Delta ci|` | Moyenne `e_p` | Maximum `e_p` | Moyenne `e_gamma` | Maximum `e_gamma` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| P1 physics-only, cinq `model_best` | 5 | 0.0111185125 | 0.0110632232 | 0.0147934309 | 0.0142804164 | 0.0214505782 | 0.0444103039 | 0.0643886476 |

Les valeurs spectrales moyenne/médiane/maximale viennent de `tables/csv/p12_best_checkpoint_summary.csv`. Les maxima modaux viennent de `P12_BEST_MODAL_SUMMARY.csv`.

### Trajectoires d'entraînement et stabilité spectrale

Les cinq historiques possèdent exactement 20 000 lignes, des epochs 1 à 20 000. L'ancien audit de trajectoire fournit les observations suivantes :

| Seed | Epoch enregistré le plus proche de `ci_ref` | Erreur spectrale à cet epoch | Erreur spectrale terminale à 20k | Erreur du `model_best.pt` |
|---:|---:|---:|---:|---:|
| 1234 | 17000 | 0.002999 | 0.01472 | 0.0147934309 |
| 2345 | 17000 | 0.0000803 | 0.009855 | 0.0104433945 |
| 3456 | 17400 | 0.004628 | 0.00591 | 0.0053138188 |
| 4567 | 6400 | 0.00005286 | 0.01193 | 0.0139786950 |
| 5678 | 5100 | 0.0004223 | 0.009953 | 0.0110632232 |

Les deux premières colonnes numériques et les valeurs terminales proviennent de `P1_FROZEN_2026-09-24_trajectory.csv`. La dernière colonne provient de l'audit indépendant des `model_best.pt`. Il ne s'agit pas de la même règle de sélection.

### Observations démontrées pour P1

1. Les cinq trajectoires physics-only passent dans le voisinage de la valeur propre classique. Deux atteignent une erreur enregistrée inférieure à `1e-4`, sans supervision classique.
2. Cette proximité n'est pas conservée uniformément : les minima de trajectoire se situent entre les epochs 5 100 et 17 400 et les valeurs terminales sont plus éloignées pour plusieurs graines.
3. Les cinq `model_best.pt` reconstruisent des pressions avec les erreurs relatives indiquées individuellement dans le tableau ci-dessus. L'agrégat figé donne une moyenne de 0.01428 et un maximum de 0.02145.
4. Les cinq erreurs spectrales individuelles du tableau ne sont pas identiques entre graines. L'agrégat figé donne une médiane de 0.01106 et un maximum de 0.01479.

### Interprétation permise pour P1

Les résultats démontrent que l'objectif physics-only peut conduire le réseau vers le couple propre classique au point étudié. Ils montrent aussi une difficulté de convergence, de rétention de la racine et de sélection du checkpoint. Ils ne démontrent pas une incapacité intrinsèque des PINNs physics-only à résoudre le problème propre.

La coexistence d'une forme modale précise et d'une erreur spectrale résiduelle plus variable justifie l'étude d'un mécanisme de stabilisation spectral et modal. Elle ne prouve pas, à elle seule, que toute forme de supervision classique est indispensable.

## 5. Résultats P2 aux checkpoints `model_best.pt`

### Agrégats compatibles disponibles

Les seuls agrégats finaux déjà figés et directement compatibles avec les `model_best.pt` portent sur les 55 évaluations modales par variante, c'est-à-dire cinq graines × onze nombres d'onde.

| Variante | `n` | Moyenne `|Delta ci|` | Médiane `|Delta ci|` | Maximum `|Delta ci|` | Moyenne `e_p` | Maximum `e_p` | Moyenne `e_gamma` | Maximum `e_gamma` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Physics-only | 55 | 0.0241856629 | 0.0221600972 | 0.0587769041 | 0.0264089526 | 0.0539401283 | 0.0971130679 | 0.2780260591 |
| Hybride | 55 | 0.0029262713 | 0.0017310096 | 0.0113489092 | 0.0050973076 | 0.0161257635 | 0.0222647355 | 0.0629961091 |

Les valeurs spectrales viennent de `tables/csv/p12_best_checkpoint_summary.csv`. Les moyennes et maxima modaux viennent de `P12_BEST_MODAL_SUMMARY.csv`. La population, les checkpoints et les définitions de métriques sont identiques entre les deux lignes.

Observation démontrée : sur cette grille auditée de 55 couples modèle–nombre d'onde par variante, les agrégats spectraux et modaux archivés sont tous plus faibles pour la variante hybride. Ce constat est descriptif. Il ne doit pas être étendu sans qualification à d'autres architectures, budgets, domaines ou formes de supervision.

### Nombres d'onde non supervisés

Les ancres de supervision P2 sont `alpha={0.1, 0.287, 0.52, 0.8}`. La grille modale indépendante contient onze valeurs. Huit d'entre elles ne sont pas des ancres :

`0.17, 0.24, 0.31, 0.38, 0.45, 0.59, 0.66, 0.73`.

Les résultats bruts existent pour les cinq graines et les deux variantes à chacun de ces huit points, soit 40 lignes non supervisées par variante. Ils sont présents dans `P12_BEST_MODAL_INDEPENDENT_115.csv` et visibles dans les heatmaps et ECDF P2.

Cependant, aucun agrégat figé séparant strictement ces huit points non supervisés des trois points de la grille qui coïncident avec des ancres (`0.1`, `0.52`, `0.8`) n'a été trouvé. Une moyenne, médiane, proportion de succès ou amélioration appariée exclusivement hors ancres est donc **indisponible** pour les checkpoints retenus. Elle n'est pas recalculée dans cet audit.

Le fichier spectral dense `P12_BEST_SPECTRAL.csv` contient également 121 points par graine et variante. Il établit l'existence de prédictions sur une grille majoritairement non supervisée, mais aucun résumé dense `model_best` pré-calculé par variante ou par sous-population supervisée/non supervisée n'a été trouvé. Les anciennes statistiques denses de `P2_FINAL_*` concernent les checkpoints terminaux et ne sont pas substituées.

### Comparaisons appariées par graine

Les lignes de l'audit indépendant sont appariables exactement par `(seed, alpha)` entre physics-only et hybride. En revanche, aucun tableau agrégé apparié déjà figé pour les `model_best.pt` n'a été trouvé.

`results/p2/fixed_M_alpha_sweep_snapshot/frozen_campaign/analysis/P2_FINAL_paired_summary.csv` contient des comparaisons appariées, mais elles appartiennent à l'audit terminal historique. Les affirmations de type « amélioration pour 5/5 graines » provenant de ce fichier ne sont donc pas reprises comme résultat `model_best`.

Pour la même raison, les statistiques suivantes sont déclarées indisponibles plutôt que recalculées :

- différence appariée moyenne par graine aux `model_best.pt` ;
- nombre de graines améliorées sur la totalité des 121 points ;
- nombre de graines améliorées uniquement aux points non supervisés ;
- intervalles ou tests statistiques appariés pour les `model_best.pt`.

### Interprétation permise pour P2

Les agrégats disponibles soutiennent que l'ajout conjoint de quatre références spectrales et de la supervision complexe de Riccati est associé à une meilleure fidélité spectrale et modale sur la grille auditée. La formulation expérimentale ne sépare pas l'effet de la supervision spectrale de celui de la supervision modale : les deux poids changent ensemble entre physics-only et hybride. Il est donc légitime d'écrire « supervision classique spectrale et modale », mais pas d'attribuer l'amélioration à l'un des deux termes isolément.

Les résultats ne prouvent pas que physics-only est fondamentalement incapable de représenter la branche. Ils montrent une précision et une stabilité moins favorables, pour ce protocole, ce budget, cette architecture et ces cinq initialisations.

## 6. Figures et tableaux existants

### Utilisables directement pour les checkpoints article

| ID | Chemin | Rôle | Statut |
|---|---|---|---|
| P1-01 | `figures/main/p1_seed_sensitivity.pdf` | `ci` des cinq `model_best.pt` et comparaison explicite avec le minimum de trajectoire | Utilisable ; version article sans titre disponible dans `figures/article/p1_seed_sensitivity_article.pdf` |
| P1-02 | `figures/supplementary/p1_modal_errors.pdf` | Erreurs indépendantes `p`, `gamma` et `q_R` des cinq `model_best.pt` | Utilisable en supplément |
| P1-06 | `figures/supplementary/p1_training_history.pdf` | Trajectoires complètes des cinq entraînements | Utilisable pour discuter l'optimisation ; ne pas confondre les valeurs à 20k avec les checkpoints retenus ; contrôle typographique final encore demandé |
| P1-05 | `tables/csv/p12_best_checkpoint_summary.csv` et `tables/latex/p12_best_checkpoint_summary.tex` | Agrégats `model_best` P1/P2 | Utilisable, avec la population `n` explicitée |
| P2-01 | `figures/main/p2_best_spectral_branches.pdf` | Prédictions spectrales sélectionnées pour les cinq graines, aux onze points audités | Utilisable ; version article disponible dans `figures/article/p2_best_spectral_branches_article.pdf` |
| P2-02 | `figures/supplementary/p2_best_error_heatmaps.pdf` | Localisation graine × `alpha` des erreurs spectrales et de pression | Scientifiquement compatible ; révision typographique demandée à taille finale |
| P2-03 | `figures/main/p2_seed_bands.pdf` | Médiane et enveloppe min–max inter-graines aux onze points audités | Utilisable comme résumé de variabilité ; cinq graines seulement |
| P2-04 | `figures/supplementary/p2_modal_error_ecdf.pdf` | ECDF des 55 erreurs spectrales et des 55 erreurs de pression par variante | Utilisable en supplément |

Les trois formats PDF/SVG/PNG existent pour ces figures.

### Non utilisables comme résultats `model_best` sans correction de portée

| Asset | Motif |
|---|---|
| `figures/supplementary/p2_anchor_influence.pdf` | Généré à partir de `P2_FINAL_paired_summary.csv`, donc de comparaisons terminales historiques. Ne pas l'utiliser pour une affirmation appariée sur les `model_best.pt`. |
| `figures/supplementary/p1_physics_diagnostics.pdf` | Le générateur utilise `p1_eigenpair_audit_10k_all_seeds.csv`, explicitement à l'epoch 10 000, et non les cinq `model_best.pt`. Un fichier séparé de diagnostics `model_best` existe, mais cette figure ne l'utilise pas. |
| `figures/main/p1_mode_comparison` | Fichier absent et statut bloqué : profils alignés historiques non archivés localement. |
| `figures/main/p2_mode_comparisons` | Fichier absent et statut bloqué pour la même raison. |
| `figures/supplementary/p2_training_history` | Fichier absent ; les historiques CSV existent, mais aucune figure validée n'est disponible. |

## 7. Sources quantitatives principales

- Identité des modèles : `models/MODEL_REGISTRY.csv`.
- Manifest SHA256 : `results/uncertainty/jean_zay_final_run/p12_best/P12_BEST_CHECKPOINT_MANIFEST.csv`.
- Spectre dense `model_best` : `results/uncertainty/jean_zay_final_run/p12_best/P12_BEST_SPECTRAL.csv`.
- Audit modal indépendant : `results/uncertainty/jean_zay_final_run/P12_MODAL_INDEPENDENT_V2/FULL/P12_BEST_MODAL_INDEPENDENT_115.csv`.
- Résumé modal : `results/uncertainty/jean_zay_final_run/P12_MODAL_INDEPENDENT_V2/FULL/P12_BEST_MODAL_SUMMARY.csv`.
- Statut et méthode : `results/uncertainty/jean_zay_final_run/P12_MODAL_INDEPENDENT_V2/FULL/FULL_STATUS.json` et `KH_P12_BEST_MODAL_VALIDATOR_V2.py`.
- Incertitudes de référence : `results/uncertainty/jean_zay_final_run/FINAL_UNCERTAINTY_V3/P12_BEST_SPECTRAL_ERROR_BOUNDS_115.csv`.
- Résumé article : `tables/csv/p12_best_checkpoint_summary.csv`.
- Détail P1 : `tables/csv/p1_seed_detailed_summary.csv` et `results/uncertainty/jean_zay_final_run/P1_BEST_VS_CLASSICAL_REFERENCE_V1.csv`.
- Trajectoires P1 : `results/p1/fixed_M_alpha_snapshot/frozen_campaign/analysis/P1_FROZEN_2026-09-24_trajectory.csv` et les cinq `history.csv`.

## 8. Proposition de formulation scientifique

Une formulation soutenue par les données est :

> At the single P1 point, all five physics-only trajectories approached the classical eigenvalue without classical supervision. The closest approach was not retained uniformly during optimization, which indicates a convergence and checkpoint-stabilization difficulty rather than an absence of physical information in the objective. The selected checkpoints nevertheless recovered the pressure mode with a mean relative error of 0.0143. In P2, adding four classical anchors with both spectral and complex Riccati supervision reduced the archived mean spectral, pressure, and Riccati errors on the common 55-case audit grid. This motivated the later use of joint spectral and modal supervision.

Cette phrase ne prétend ni que physics-only est impossible, ni que les effets spectral et modal ont été isolés séparément, ni que les statistiques terminales sont celles des checkpoints article.

## 9. Limites restant à mentionner

1. L'epoch exact associé à chaque `model_best.pt` n'est pas enregistré dans les manifests consultés.
2. Aucun agrégat apparié par graine n'est archivé pour les `model_best.pt` P2.
3. Aucun agrégat strictement limité aux nombres d'onde non supervisés n'est archivé pour ces checkpoints.
4. Les résultats modaux indépendants reposent sur une reconstruction V2 certifiée sur Jean Zay ; la source historique exacte du modèle/trainer n'est pas intégralement présente localement.
5. L'équivalence avec l'ancienne métrique de pression P2 n'est pas établie ; seules les métriques indépendantes explicitement définies doivent être citées.
6. Les comparaisons concernent cinq graines, une architecture et un budget fixes. Elles ne justifient pas une conclusion universelle sur tous les PINNs physics-only.

## 10. Contrôles exécutés pendant cet audit

- lecture des manifests, métriques, historiques, catalogues et scripts de figures ;
- contrôle SHA256 local des quinze `model_best.pt` contre les deux manifests ;
- contrôle des cardinalités archivées : 5 P1, 55 P2 physics-only, 55 P2 hybrides pour l'audit modal ; 605 lignes spectrales denses par variante P2 ;
- contrôle de présence des PDF/SVG/PNG cités ;
- séparation explicite des sources `model_best`, terminales et epoch-10 000.

Aucun checkpoint n'a été chargé pour produire une nouvelle prédiction. Aucun entraînement, shooting, calcul de référence, nouvelle métrique ou régénération de figure n'a été exécuté.

# Audit scientifique — Section 5 « Results: subsonic regime »

Date : 2026-11-26  
Périmètre : résultats définitifs P1, P2, P3 et P4 déjà présents dans le dépôt.  
Mode : lecture seule des résultats scientifiques ; seules des agrégations descriptives ont été effectuées. Aucun entraînement, shooting, chargement de modèle ou recalcul scientifique n'a été lancé.

## 1. Décision exécutive

| Sous-section proposée | État | Décision pour la rédaction |
|---|---|---|
| 5.1 Preliminary experiments: P1 and P2 | **VERIFIED** | Les résultats des 15 `model_best.pt`, les populations, les métriques et les figures principales sont certifiés. |
| 5.2 Atlas design and anchor-budget selection | **VERIFIED WITH LIMITATIONS** | Les ablations d'ancres à 50 charts et les comparaisons appariées sont exploitables. Une ablation du nombre de charts n'a pas été trouvée : **NOT VERIFIED**. |
| 5.3 Spectral and modal accuracy of C50/N720 | **VERIFIED** | La release canonique contient 2 000 exécutions valides, 1 984 réussites conjointes et 16 échecs scientifiques, tous spectraux. |
| 5.4 Direct PINN and shooting-based methods | **VERIFIED WITH POST-HOC QUALIFICATION** | Les 42 000 évaluations, les résultats initiaux, les 834 promotions et les classifications finales sont séparément traçables. Les temps GPU et CPU ne constituent pas un benchmark matériel homogène. |
| 5.5 Robustness, uncertainty and limitations | **VERIFIED IN PART** | Convergence R0/R1/R2, enveloppes spectrales V3 et sensibilité seed/budget sont certifiées. Continuité inter-experts et marges d'incertitude modales : **NOT VERIFIED**. |

La section 5 peut être rédigée sans nouvel audit numérique à condition de conserver les qualifications ci-dessus. Les principaux résultats quantitatifs sont suffisamment établis. Les seules lacunes qui interdisent des affirmations plus fortes concernent l'optimalité du nombre de charts ou du budget N720, la continuité empirique aux interfaces, une incertitude modale compatible avec le scoring final et un temps hybride GPU+CPU end-to-end mesuré.

## 2. Vocabulaire de preuve et règles d'agrégation

- **VERIFIED** : directement démontré par une release, une table figée, un manifeste ou un audit final dont les entrées ont été contrôlées.
- **HISTORICAL ONLY** : artefact conservé pour provenance, mais remplacé par une release ultérieure ou incompatible avec le protocole final.
- **NOT VERIFIED** : information absente ou impossible à établir avec les artefacts locaux définitifs.
- **CONFLICT** : deux artefacts portent des interprétations incompatibles ; la source exécutée ou la release la plus récente prévaut et le conflit est explicité.

Agrégations descriptives autorisées dans ce rapport :

- moyenne arithmétique non pondérée sur les lignes de la population annoncée ;
- médiane et quantiles empiriques avec interpolation linéaire sur l'indice `(n-1)p` ;
- écart-type d'échantillon lorsque la table source ou l'audit final le rapporte ;
- différence appariée sur un même identifiant TEST ou un même couple `(seed, alpha)` ;
- gain apparié d'un budget contre N720 = échec N720 devenant succès ; régression = succès N720 devenant échec.

Ces statistiques sont descriptives. Elles ne sont ni des intervalles de confiance, ni des bornes probabilistes, ni des tests d'optimalité.

## 3. Chaîne de provenance principale

| Objet | Source canonique | SHA256 vérifié pendant cet audit |
|---|---|---|
| Trajectoires P1 | `results/p1/fixed_M_alpha_snapshot/frozen_campaign/analysis/P1_FROZEN_2026-09-24_trajectory.csv` | `6d339b9e832ecf6d4ad242ec6dd070d10f56cda17192acdd008e245bfff5d4cb` |
| Évaluations finales P1/P2, 115 lignes | `results/uncertainty/jean_zay_final_run/P12_MODAL_INDEPENDENT_V2/FULL/P12_BEST_MODAL_INDEPENDENT_115.csv` | `13deb70daff59896b53d8cf3ad9cbdb1ecc3791f0e4074635fdbca6d4064b4c5` |
| Ancres P2 | `results/p2/fixed_M_alpha_sweep_snapshot/frozen_campaign/analysis/P2_FINAL_anchor_points.csv` | `2c7db7978b67f0d2aec5959f67ee0e6f4134052524fb453cdbc1fb076ab183db` |
| Résultats P3 canoniques | `results/p3/atlas_campaign_snapshots/releases/C50_N720_BASELINE_FULL_MODAL_RELEASE_v1/runs/C50_N720_SPECTRAL_MODAL_FULL_01/final_evaluation/SEALED_RESULTS.csv` | `c832aa70234d6d2ce7105b9b26b40849dcfea662288262f45b8ba0b27a92e2bf` |
| Résumé P3 canonique | même release, `final_evaluation/SUMMARY.json` | `ef90f9de54f942ee6e404d6f1551b5d100f1b70995ea8320669565de3cd2374d` |
| Atlas P3 canonique | même release, `atlas/ATLAS.json` | `a9482f5be19a74237b310721515dd0087a81dfaad06e77f25cea8ebbdb58b325` |
| Métriques d'ablation d'ancres | `results/p3/atlas_campaign_snapshots/releases/C50_N720_ANCHOR_BUDGET_ABLATION_V1/POSTTRAIN_AUDIT_V1_20261105/SCIENTIFIC_EVIDENCE_V1/METRIC_SUMMARIES.csv` | `881e82c8abb9abbbbe02d7d47125d27196d552fac209bfe76c2257626b1ff26e` |
| Reproductibilité seed/budget P3 | `results/p3/atlas_campaign_snapshots/releases/C50_N680_N720_N800_SEED_REPRO_V1_20261107/POSTTRAIN_SEED_REPRO_AUDIT_V1_20261109/SCIENTIFIC_REPORT_V1/SEED_RESULTS.csv` | `60c10b2734f684cdd5b748c7a153d706be1e49223e0bc966da91cf8d5ab6f8f2` |
| Table maître P4 | `results/p4/method_comparison_snapshot/C50_FINAL_PINN_VS_SHOOTING_V1_20261109/FINAL_ARTICLE_MASTER_TABLE_V1_20261113/MASTER_SPECTRAL_MODAL_TIMING.csv` | `bbc2f71abd01d26250b3b90d92b503fcb50ca1e1cc3515fbfc504306a7bc51eb` |
| Résultats P4 initiaux/finalisés | `results/uncertainty/jean_zay_final_run/FINAL_UNCERTAINTY_V3/P4_ORIGINAL_VS_RESCORED_JOINT_SUCCESS_21.csv` | `0fa178a9d1d9522e76e877b0616d02a980008e33a504973eb0212e133b9008bf` |
| Comparaison appariée direct/seeded | `results/p4/method_comparison_snapshot/C50_FINAL_PINN_VS_SHOOTING_V1_20261109/DIRECT_VS_HYBRID_PAIRED_AUDIT_V1_20261113/PAIRED_BY_CONFIG.csv` | `7f51b2968b3663fa9473a8667378391c7c162b4e798d772f6d815ae64307517f` |
| Statut d'incertitude V3 | `results/uncertainty/jean_zay_final_run/FINAL_UNCERTAINTY_V3/FINAL_SPECTRAL_UNCERTAINTY_STATUS.json` | `9801b742fa6e66d50db2133286331d83b25fa9cf7d7d573a040e3a6992f7a042` |
| Convergence classique R0/R1/R2 | `results/uncertainty/jean_zay_final_run/CLASSICAL_CONVERGENCE_TEST_P12_V1/FINAL/CLASSICAL_REFINEMENT_ALL_2012.csv` | `f335cbe587a0eb317cf473e594fdd11692bbfddc4d5680d5c0cd3ab9233b450d` |

Audits méthodologiques à conserver comme références de lecture :

- `validation/provenance/ARTICLE_P1_P2_SECTION_41_FINAL_AUDIT.md` ;
- `validation/provenance/ARTICLE_P3_SECTION_43_ATLAS_CONSTRUCTION_AUDIT.md` ;
- `validation/provenance/ARTICLE_SECTION_46_EVALUATION_PROTOCOL_AUDIT.md` ;
- `validation/provenance/ARTICLE_PINN_METHOD_FULL_AUDIT.md` ;
- `validation/provenance/ARTICLE_PINN_METHOD_CLAIM_MATRIX.csv`.

## 4. Résultats préliminaires P1 et P2

### 4.1 Population et sélection des modèles

**VERIFIED.** Les résultats article utilisent exactement 15 checkpoints `model_best.pt` : cinq P1 physics-only, cinq P2 physics-only et cinq P2 hybrides. Aucun résultat du présent rapport ne remplace ces modèles par `checkpoint_epoch_20000.pt`.

Les 15 états retenus correspondent à des minima stricts de la perte totale d'entraînement observés à des epochs non auditées. Le sélecteur historique pouvait aussi proposer, à l'epoch 1 puis tous les 100 epochs, un score d'audit contenant des références classiques ; aucun des 15 gagnants finaux ne vient de ces epochs d'audit. La formulation correcte est donc : les références classiques existaient dans le mécanisme de surveillance, mais les 15 états finalement retenus ont été sélectionnés par la perte d'entraînement.

Populations finales :

- P1 : 5 valeurs spectrales et 5 profils modaux, une par seed, à `(M, alpha)=(0.5,0.5)` ;
- P2 physics-only : 55 valeurs spectrales et 55 profils modaux = 5 seeds × 11 nombres d'onde ;
- P2 hybride : les mêmes 55 couples `(seed, alpha)` ;
- P2 hybride emploie quatre ancres de supervision `(alpha=0.1, 0.287, 0.52, 0.8)`, mais l'évaluation finale utilise `alpha=0.10, 0.17, ..., 0.80` ;
- les 55 normes modales ne sont pas 55 points de grille : chaque ligne est une norme de champ sur le domaine physique commun après alignement complexe.

Métriques :

\[
E_{c_i}=|c_i^{\mathrm{pred}}-c_i^{\mathrm{ref}}|,
\qquad
E_p=\frac{\|s p^{\mathrm{pred}}-p^{\mathrm{ref}}\|_2}{\|p^{\mathrm{ref}}\|_2},
\qquad
E_\gamma=\frac{\|\gamma^{\mathrm{pred}}-\gamma^{\mathrm{ref}}\|_2}{\|\gamma^{\mathrm{ref}}\|_2},
\]

où `s` est le scalaire complexe optimal pour la pression. Les quantités sont nondimensionnelles.

### 4.2 P1 physics-only

Référence classique : `ci_ref=0.2673259130218137`.

| Seed | `ci_pred` | `E_ci` | `E_p` | `E_gamma` |
|---:|---:|---:|---:|---:|
| 1234 | 0.2525324821 | 0.0147934309 | 0.0166332453 | 0.0511692387 |
| 2345 | 0.2568825185 | 0.0104433945 | 0.0079797551 | 0.0261500309 |
| 3456 | 0.2620120943 | 0.0053138188 | 0.0214505782 | 0.0643886476 |
| 4567 | 0.2533472180 | 0.0139786950 | 0.0162908490 | 0.0508343980 |
| 5678 | 0.2562626898 | 0.0110632232 | 0.0090476547 | 0.0295092043 |

| Métrique, `n=5` | Moyenne | Médiane | Écart-type d'échantillon | Maximum |
|---|---:|---:|---:|---:|
| `E_ci` | 0.0111185125 | 0.0110632232 | 0.0037362742 | 0.0147934309 |
| `E_p` | 0.0142804164 | 0.0162908490 | 0.0056583785 | 0.0214505782 |
| `E_gamma` | 0.0444103039 | 0.0508343980 | 0.0161366566 | 0.0643886476 |

**Observation démontrée.** Les cinq trajectoires approchent la valeur classique à moins de `5e-3` au moins une fois ; deux passent transitoirement sous `1e-4` (seeds 2345 et 4567). Ces minima transitoires ne sont pas les checkpoints article. La variabilité des cinq états retenus et l'écart entre le meilleur instant de trajectoire et le modèle retenu démontrent une difficulté de stabilisation, pas une impossibilité intrinsèque de la formulation physics-only.

### 4.3 P2 physics-only versus hybride

| Métrique | Protocole | Population | Moyenne | Médiane | Écart-type d'échantillon | Maximum |
|---|---|---:|---:|---:|---:|---:|
| `E_ci` | physics-only | 55 | 0.0241856629 | 0.0221600972 | 0.0162884386 | 0.0587769041 |
| `E_ci` | hybride | 55 | 0.0029262713 | 0.0017310096 | 0.0030006589 | 0.0113489092 |
| `E_p` | physics-only | 55 profils | 0.0264089526 | 0.0233430051 | 0.0115800509 | 0.0539401283 |
| `E_p` | hybride | 55 profils | 0.0050973076 | 0.0044267263 | 0.0030582437 | 0.0161257635 |
| `E_gamma` | physics-only | 55 profils | 0.0971130679 | 0.0894434326 | 0.0559991067 | 0.2780260591 |
| `E_gamma` | hybride | 55 profils | 0.0222647355 | 0.0161995079 | 0.0140467782 | 0.0629961091 |

Comparaison appariée sur les 55 couples `(seed, alpha)` :

| Métrique | Paires où hybride est meilleur | Différence moyenne `hybride - physics-only` |
|---|---:|---:|
| `E_ci` | 50/55 | -0.0212593916 |
| `E_p` | 55/55 | -0.0213116451 |
| `E_gamma` | 55/55 | -0.0748483323 |

Moyennes par seed sur les 11 nombres d'onde, utiles pour montrer la variation inter-seeds sans confondre celle-ci avec la variation en `alpha` :

| Protocole | Seed | Moyenne `E_ci` | Moyenne `E_p` | Moyenne `E_gamma` |
|---|---:|---:|---:|---:|
| physics-only | 1234 | 0.0236865 | 0.0277492 | 0.0998960 |
| physics-only | 2345 | 0.0199718 | 0.0321377 | 0.1246156 |
| physics-only | 3456 | 0.0389880 | 0.0260952 | 0.0959718 |
| physics-only | 4567 | 0.0186485 | 0.0233259 | 0.0839189 |
| physics-only | 5678 | 0.0196335 | 0.0227367 | 0.0811630 |
| hybride | 1234 | 0.0048299 | 0.0044424 | 0.0190722 |
| hybride | 2345 | 0.0020898 | 0.0060505 | 0.0261814 |
| hybride | 3456 | 0.0009682 | 0.0058556 | 0.0258217 |
| hybride | 4567 | 0.0054834 | 0.0047660 | 0.0193445 |
| hybride | 5678 | 0.0012601 | 0.0043720 | 0.0209039 |

Sur les huit nombres d'onde d'évaluation qui ne sont pas des ancres directes, soit 40 lignes par protocole, l'hybride conserve des erreurs plus faibles en moyenne : `E_ci=0.0038705` contre `0.0210789`, `E_p=0.0053208` contre `0.0282371`, `E_gamma=0.0224164` contre `0.1017298`. Ces points appartiennent toutefois à la grille spectrale d'audit historique ; ils ne constituent pas un jeu externe aveugle.

**Conclusion autorisée.** Le protocole P2 combinant supervision spectrale et modale améliore les trois métriques sur la population archivée, y compris aux nombres d'onde non directement supervisés.

**Conclusion interdite.** P2 n'isole pas causalement l'effet de la seule supervision spectrale de celui de la seule supervision modale.

### 4.4 Figures P1/P2

| Usage | Chemin | État | Données représentées |
|---|---|---|---|
| Figure principale P1 | `figures/article/p1_seed_sensitivity_article.pdf` | **VERIFIED; ACCEPTED_FOR_REVIEW** | Cinq `ci` retenus, référence classique, minima de trajectoire et erreurs des modèles retenus. |
| Figure principale P2 | `figures/article/p2_best_spectral_branches_article.pdf` | **VERIFIED; ACCEPTED_FOR_REVIEW** | Cinq seeds, 11 `alpha`, physics-only/hybride, référence et quatre ancres. |
| Complément P1 modal | `figures/supplementary/p1_modal_errors.pdf` | **VERIFIED** | `E_p`, `E_gamma` et composantes archivées des cinq `model_best`. |
| Trajectoires P1 | `figures/supplementary/p1_training_history.pdf` | **VERIFIED WITH QUALIFICATION** | Historiques complets ; ne pas confondre audits périodiques et métriques finales. |
| Bandes P2 | `figures/main/p2_seed_bands.pdf` | **VERIFIED** | Médiane et étendue entre seeds sur les 55 lignes par protocole. |
| Heatmaps P2 | `figures/supplementary/p2_best_error_heatmaps.pdf` | **VERIFIED; NEEDS_VISUAL_REVISION** | Erreurs par seed et `alpha` de la table finale. |
| ECDF modales P2 | `figures/supplementary/p2_modal_error_ecdf.pdf` | **VERIFIED** | Distributions des erreurs finales de profils. |
| Diagnostics P1 epoch 10 000 | `figures/supplementary/p1_physics_diagnostics.pdf` | **HISTORICAL ONLY** | Ne décrit pas les états retenus. |
| Influence des ancres P2 | `figures/supplementary/p2_anchor_influence.pdf` | **CONFLICT / HISTORICAL ONLY** | Fondée sur un résumé terminal historique, incompatible avec une affirmation appariée sur les `model_best`. |
| Profils modaux P2 | `figures/main/p2_mode_comparisons` | **NOT VERIFIED; FILE ABSENT** | Les tableaux de profils alignés nécessaires ne sont pas archivés localement. |

Titres et légendes anglais proposés :

> **P1 physics-only seed sensitivity and trajectory stability.** (a) Retained eigenvalue predictions for five independent initializations at `M=0.5` and `alpha=0.5`, compared with the classical reference. (b) Minimum absolute spectral error observed along each trajectory and error of the retained model. The trajectory minima are diagnostic values and were not substituted for the retained checkpoints.

> **P2 spectral branches with and without classical supervision.** Predictions from five paired seeds are compared with the classical branch at eleven wavenumbers. The hybrid protocol includes both spectral and Riccati-field supervision at four anchor wavenumbers; connecting segments are visual guides only.

## 5. Atlas design et sélection du budget d'ancres

### 5.1 Campagnes comparables

**VERIFIED.** Les campagnes comparables de budget conservent 50 charts, le même TEST2000 et les six seuils conjoints. L'ablation V1 compare une réalisation par budget pour N600, N650, N720, N750, N800 et N850. La campagne de reproductibilité ultérieure compare trois seeds pour N680, N720 et N800.

**NOT VERIFIED.** Aucun résultat définitif d'ablation du nombre de charts n'a été trouvé. Les campagnes C50/N340 ou C49/N340 sont **HISTORICAL ONLY** et ne peuvent pas démontrer l'effet du nombre de charts dans le protocole C50/N720 final.

### 5.2 Ablation V1 du budget d'ancres

| Budget TRAIN | Réussites conjointes | Taux | Échecs | Gains vs N720 | Régressions vs N720 | Gain net |
|---:|---:|---:|---:|---:|---:|---:|
| 600 | 1 957/2 000 | 97.850% | 43 | 1 | 28 | -27 |
| 650 | 1 972/2 000 | 98.600% | 28 | 1 | 13 | -12 |
| 720 | 1 984/2 000 | 99.200% | 16 | — | — | — |
| 750 | 1 983/2 000 | 99.150% | 17 | 1 | 2 | -1 |
| 800 | 1 991/2 000 | 99.550% | 9 | 9 | 2 | +7 |
| 850 | 1 991/2 000 | 99.550% | 9 | 8 | 1 | +7 |

Les p-values de McNemar enregistrées dans le rapport V1 sont exploratoires : TEST2000 avait déjà été examiné et certaines ancres supplémentaires ont été choisies en connaissance de régions faibles. Elles ne doivent pas être présentées comme une validation confirmatoire.

Régions des transitions appariées, avec le chart routé par N720 :

| Budget | Charts des gains par rapport à N720 | Charts des régressions par rapport à N720 |
|---:|---|---|
| 600 | `LMEDGE_NEUTRAL2` (1) | `NEUTRAL1_LOWM` (15), `NEUTRAL2_LOWM` (11), `LOWM_EXT_VLOW_MOD` (1), `LMEDGE_NEUTRAL3` (1) |
| 650 | `LMEDGE_NEUTRAL2` (1) | `NEUTRAL2_LOWM` (11), `LOWM_EXT_VLOW_MOD` (1), `LMEDGE_NEUTRAL3` (1) |
| 750 | `NEUTRAL1_LOWM` (1) | `HM2_NEUTRAL2` (1), `HM2_NEUTRAL3` (1) |
| 800 | `HM2_NEUTRAL1` (3), six autres charts (1 chacun) | `HM2_NEUTRAL2` (1), `HM2_NEUTRAL3` (1) |
| 850 | `HM2_NEUTRAL1` (3), cinq autres charts (1 chacun) | `HM2_NEUTRAL3` (1) |

Pour N800, les six gains unitaires restants se situent dans `LOWM_EXT_VLOW_MOD`, `NEUTRAL2_HIM`, `LMEDGE_NEUTRAL2`, `HM2_HIGH`, `NEUTRAL1_LOWM` et `LMEDGE_NEUTRAL1`. Pour N850, ils se situent dans les mêmes charts sauf `NEUTRAL1_LOWM`. Aucune route n'a changé dans cette ablation ; les transitions sont donc des changements de prédiction, pas des changements d'expert sélectionné.

### 5.3 Sensibilité à trois seeds

| Budget | Réussites seeds 1234, 2345, 3456 | Moyenne | Écart-type entre seeds | Minimum |
|---:|---|---:|---:|---:|
| 680 | 1 984, 1 984, 1 984 | 99.2000% | 0.0000 pp | 99.2000% |
| 720 | 1 984, 1 987, 1 988 | 99.3167% | 0.1041 pp | 99.2000% |
| 800 | 1 991, 1 989, 1 987 | 99.4500% | 0.1000 pp | 99.3500% |

Cette table quantifie la sensibilité observée sur trois seeds ; elle ne démontre pas une reproductibilité universelle. Le même TEST2000 avait déjà été examiné.

### 5.4 Portée scientifique du choix C50/N720

Affirmations autorisées :

- N720 est le baseline canonique gelé utilisé pour les résultats P3 principaux.
- Dans la grille V1 `N600, N650, N720, N750, N800, N850`, N720 était le plus petit budget testé dépassant 99%.
- N800 et N850 ont atteint le meilleur taux binaire observé dans cette grille, 99.55%, soit 7 succès nets de plus que N720.
- Dans la campagne trois-seeds, N800 a la moyenne observée la plus élevée, mais les écarts sont descriptifs et le TEST n'est plus aveugle.

Affirmations interdites :

- « N720 is the optimal anchor budget. »
- « Fifty charts are optimal. »
- « Additional anchors monotonically improve every point. » N750 régresse d'un succès net et N800/N850 possèdent encore des régressions appariées.
- « The ablation is an independent confirmatory test. »

### 5.5 Figure d'ablation

- `figures/supplementary/p3_anchor_budget_ablation.pdf` — **VERIFIED; ACCEPTED_FOR_REVIEW**. Elle représente les médianes, enveloppes P95 et comptes d'échec V1 pour N600–N850. Elle ne montre pas une ablation du nombre de charts.

Légende proposée :

> **Post-training anchor-budget ablation for the fixed 50-chart atlas.** Median spectral and pressure-mode errors and their 95th-percentile envelopes are reported on the common TEST2000 set. The second panel shows the number of points failing at least one of the six frozen criteria. The comparison is exploratory because the test set had already been inspected and one trained realization was available per budget in this ablation.

## 6. Précision spectrale et modale P3 — release canonique C50/N720

### 6.1 Exécution et réussite scientifique

**VERIFIED.** La release `C50_N720_BASELINE_FULL_MODAL_RELEASE_v1` contient :

- 2 000 lignes TEST ;
- 2 000 exécutions valides (`success=True`, champ `error` vide) ;
- zéro erreur d'exécution ;
- 1 984 réussites scientifiques conjointes selon `historical_six_threshold_pass` ;
- 16 échecs scientifiques.

**CONFLICT RÉSOLU PAR DÉFINITION.** La colonne `success` encode ici l'exécution numérique, tandis que `historical_six_threshold_pass` encode la décision scientifique à six seuils. Écrire « 2 000 successes » sans qualifier le terme serait faux pour la réussite scientifique.

Les six critères sont :

\[
|\Delta c_i|\le10^{-2},\quad
\frac{|\Delta c_i|}{\max(|c_i^{\mathrm{ref}}|,0.05)}\le0.1,\quad
\alpha|\Delta c_i|\le2\times10^{-3},
\]

\[
E_p\le0.35,\qquad O_p\ge0.90,\qquad O_q\ge0.80.
\]

### 6.2 Métriques globales sur les 2 000 points

| Quantité nondimensionnelle | Moyenne | Médiane | P95 | Maximum |
|---|---:|---:|---:|---:|
| `|Delta ci|` | 4.7168e-4 | 9.6587e-5 | 1.7661e-3 | 8.9377e-2 |
| erreur relative régularisée de `ci` | 3.8633e-3 | 3.6696e-4 | 9.4728e-3 | 1.7875 |
| `|Delta omega_i|=alpha|Delta ci|` | 1.4270e-4 | 2.5974e-5 | 5.8658e-4 | 2.1104e-2 |
| `E_p` | 2.5797e-3 | 1.4137e-3 | 8.0543e-3 | 1.7493e-1 |
| `E_q` rapportée, non seuil | 4.9280e-3 | 3.0448e-3 | 1.3188e-2 | 5.3934e-1 |
| `E_gamma` rapportée, non seuil | 1.0489e-2 | 6.3220e-3 | 2.9276e-2 | 6.5203e-1 |

Pour les recouvrements, une valeur élevée est favorable :

| Recouvrement | Moyenne | Médiane | P05 | Minimum | Seuil d'acceptation |
|---|---:|---:|---:|---:|---:|
| `O_p` | 0.9999832 | 0.9999990 | 0.9999676 | 0.9845813 | 0.90 |
| `O_q` | 0.9999760 | 0.9999961 | 0.9999301 | 0.9844410 | 0.80 |

Les 16 échecs satisfont tous les trois critères modaux. Ils proviennent uniquement des critères spectraux : 9 dépassent `|Delta ci|`, 6 dépassent l'erreur relative régularisée et 15 dépassent `|Delta omega_i|`, avec chevauchement entre critères.

### 6.3 Répartition par chart routé

Neuf charts contiennent au moins un échec et 41/50 n'en contiennent aucun sur TEST2000. Les distributions des neuf charts concernés sont :

| Chart routé | `n` | Échecs | Réussite | Médiane `|Delta ci|` | P95 `|Delta ci|` | P95 `|Delta omega_i|` | Médiane `E_p` | P95 `E_p` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `HM2_NEUTRAL3` | 23 | 6 | 73.91% | 2.0404e-3 | 4.0853e-2 | 1.1473e-2 | 3.9916e-3 | 5.4123e-2 |
| `HM2_NEUTRAL1` | 42 | 3 | 92.86% | 4.7125e-4 | 1.1415e-2 | 2.1031e-3 | 3.3122e-3 | 1.9800e-2 |
| `HM2_HIGH` | 33 | 1 | 96.97% | 3.5996e-4 | 6.6628e-3 | 9.4614e-4 | 1.9427e-3 | 9.1984e-3 |
| `LMEDGE_MID` | 28 | 1 | 96.43% | 7.5479e-4 | 2.8940e-3 | 1.0346e-3 | 7.0660e-4 | 1.1598e-3 |
| `LMEDGE_NEUTRAL1` | 22 | 1 | 95.45% | 8.6626e-5 | 1.2145e-3 | 8.1403e-4 | 2.3728e-4 | 3.8295e-4 |
| `LMEDGE_NEUTRAL2` | 20 | 1 | 95.00% | 3.8524e-4 | 1.9757e-3 | 1.6026e-3 | 1.8979e-4 | 7.6555e-4 |
| `LOWM_EXT_VLOW_MOD` | 22 | 1 | 95.45% | 7.3811e-4 | 8.0675e-3 | 1.8463e-3 | 9.4631e-4 | 1.8330e-3 |
| `NEUTRAL1_LOWM` | 87 | 1 | 98.85% | 4.0700e-5 | 6.1380e-4 | 3.9044e-4 | 7.1710e-4 | 1.9458e-3 |
| `NEUTRAL2_HIM` | 66 | 1 | 98.48% | 8.7917e-5 | 9.6157e-4 | 7.1830e-4 | 1.9896e-3 | 8.3053e-3 |

Les `n` sont les populations réellement routées vers chaque expert, pas les nombres d'ancres TRAIN locales.

### 6.4 Localisation exacte des 16 échecs

| TEST ID | Chart | `M` | `eta` | `ci_ref` | `|Delta ci|` | erreur relative rég. | `|Delta omega_i|` | Critères échoués |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `T2000_0159` | `HM2_NEUTRAL3` | 0.970209 | 0.974646 | 0.0207764 | 8.93766e-2 | 1.78753 | 2.11043e-2 | abs., rel., omega |
| `T2000_0318` | `HM2_NEUTRAL3` | 0.949181 | 0.941661 | 0.0274928 | 8.82423e-3 | 0.176485 | 2.61524e-3 | rel., omega |
| `T2000_0497` | `LOWM_EXT_VLOW_MOD` | 0.094493 | 0.249250 | 0.6318654 | 1.28141e-2 | 0.020280 | 3.17962e-3 | abs., omega |
| `T2000_0857` | `HM2_NEUTRAL3` | 0.952525 | 0.931499 | 0.0369861 | 1.54489e-2 | 0.308977 | 4.38137e-3 | abs., rel., omega |
| `T2000_0921` | `HM2_NEUTRAL1` | 0.967925 | 0.786222 | 0.1871212 | 1.40065e-2 | 0.074853 | 2.76670e-3 | abs., omega |
| `T2000_1048` | `HM2_NEUTRAL1` | 0.974339 | 0.761859 | 0.2226984 | 1.36407e-2 | 0.061252 | 2.33917e-3 | abs., omega |
| `T2000_1173` | `NEUTRAL2_HIM` | 0.421164 | 0.800225 | 0.1237054 | 3.59808e-3 | 0.029086 | 2.61146e-3 | omega |
| `T2000_1232` | `LMEDGE_NEUTRAL2` | 0.021976 | 0.816603 | 0.1228260 | 2.56793e-3 | 0.020907 | 2.09647e-3 | omega |
| `T2000_1238` | `HM2_NEUTRAL3` | 0.957828 | 0.959722 | 0.0194063 | 2.02624e-2 | 0.405248 | 5.58770e-3 | abs., rel., omega |
| `T2000_1302` | `HM2_HIGH` | 0.977807 | 0.555246 | 0.3094998 | 1.99645e-2 | 0.064506 | 2.32242e-3 | abs., omega |
| `T2000_1374` | `NEUTRAL1_LOWM` | 0.119408 | 0.799395 | 0.1342495 | 3.11292e-3 | 0.023188 | 2.47065e-3 | omega |
| `T2000_1553` | `LMEDGE_NEUTRAL1` | 0.058395 | 0.670017 | 0.2314961 | 3.50976e-3 | 0.015161 | 2.34759e-3 | omega |
| `T2000_1625` | `LMEDGE_MID` | 0.058566 | 0.543879 | 0.3353710 | 5.32854e-3 | 0.015888 | 2.89311e-3 | omega |
| `T2000_1966` | `HM2_NEUTRAL1` | 0.970939 | 0.770542 | 0.2054304 | 1.17247e-2 | 0.057074 | 2.16218e-3 | abs., omega |
| `T2000_1981` | `HM2_NEUTRAL3` | 0.939329 | 0.938169 | 0.0269413 | 5.42752e-3 | 0.108550 | 1.74662e-3 | rel. |
| `T2000_1982` | `HM2_NEUTRAL3` | 0.957493 | 0.974477 | 0.0106823 | 4.31403e-2 | 0.862806 | 1.21265e-2 | abs., rel., omega |

### 6.5 Frontière neutre et interfaces

Faits descriptifs : 10/16 échecs ont `M>0.9`, 6/16 sont routés vers `HM2_NEUTRAL3` et 13/16 portent un nom de chart contenant `NEUTRAL`. Plusieurs ont un `ci_ref` faible.

Limite : ces observations ne constituent pas une mesure de distance à la frontière analytique. Aucun seuil certifié de « near-neutral » n'est défini dans la release pour cette analyse. Il est autorisé d'écrire que les échecs sont concentrés dans quelques charts de haut Mach et des bandes nommées neutral ; il est interdit de conclure que la proximité de la frontière neutre est la cause démontrée de tous les échecs.

**NOT VERIFIED.** Aucune mesure figée de saut inter-experts ou de distance des 16 échecs aux cellules de décision du routeur n'existe. Le routeur choisit un seul expert et la loss n'impose ni couture, ni blending, ni continuité explicite. Une concentration « aux interfaces » n'est donc pas démontrée.

### 6.6 Figures P3

| Usage | Chemin | État | Données représentées |
|---|---|---|---|
| Carte principale | `figures/article/p3_atlas_coverage_and_test_errors_article.pdf` | **VERIFIED; NEEDS_VISUAL_REVISION** | 720 ancres, familles de charts, médianes binned de `|Delta ci|` et `E_p`, 16 échecs. |
| Profils modaux canaris | `figures/article/p3_three_family_mode_comparisons_article.pdf` | **VERIFIED; NEEDS_VISUAL_REVISION** | Trois points routés, un par famille, référence et prédiction alignée. Ne représente pas les 2 000 points. |
| ECDF complètes | `figures/supplementary/p3_error_ecdf.pdf` | **VERIFIED; ACCEPTED_FOR_REVIEW** | Distributions `|Delta ci|`, `E_p`, `E_gamma` séparées par statut conjoint figé. |
| Routage | `figures/article/p3_routing_article.pdf` | **VERIFIED; ACCEPTED_FOR_REVIEW** | Domaines superposés et distribution des epochs retenues ; figure méthodologique, pas mesure de continuité. |
| Formulations modales | `figures/article/p3_modal_formulations_article.pdf` | **VERIFIED** | 24 `pq_etaaware`, 17 `pQscaled`, 9 `pq_legacy` dans le plan `(M,alpha)`. |

Légende principale proposée :

> **Spatial distribution of errors for the canonical C50/N720 atlas.** (a) Frozen classical anchors and modal-representation regions in the `(M,eta)` domain. (b,c) Median absolute spectral and pressure-mode errors of the 2,000 sealed test points in fixed spatial bins. Crosses mark the 16 points that fail at least one of the six joint criteria. Empty bins contain no test point and are not interpolated.

Légende ECDF proposée :

> **Error distributions on the sealed TEST2000 set.** Empirical cumulative distributions of absolute eigenvalue error, aligned pressure-mode error and reconstructed Riccati-field error are shown separately for the 1,984 jointly accepted points and the 16 joint failures. The grouping uses the frozen historical joint label; no threshold is recomputed for the figure.

## 7. Comparaison P4 : PINN direct et shooting

### 7.1 Périmètre

La comparaison primaire comprend 21 configurations et 42 000 évaluations :

- Direct PINN : 3 budgets × 3 seeds × 2 000 = 18 000 ;
- PINN-seeded shooting : 3 budgets × 3 seeds × 2 000 = 18 000 ;
- random-seeded shooting : 3 seeds × 2 000 = 6 000 ; le shooting aléatoire n'a pas de budget d'ancres.

Le PINN-seeded shooting transfère uniquement `ci_PINN` comme initialisation de la recherche classique ; le mode PINN n'initialise pas la reconstruction classique.

### 7.2 Succès conjoints par configuration, après rescoring

| Méthode | Budget | Seed 1234 | Seed 2345 | Seed 3456 | Total |
|---|---:|---:|---:|---:|---:|
| Direct PINN | 680 | 1 984/2 000 | 1 984/2 000 | 1 984/2 000 | 5 952/6 000 (99.200%) |
| Direct PINN | 720 | 1 984/2 000 | 1 987/2 000 | 1 988/2 000 | 5 959/6 000 (99.317%) |
| Direct PINN | 800 | 1 991/2 000 | 1 989/2 000 | 1 987/2 000 | 5 967/6 000 (99.450%) |
| PINN-seeded shooting | 680 | 2 000/2 000 | 1 997/2 000 | 1 995/2 000 | 5 992/6 000 (99.867%) |
| PINN-seeded shooting | 720 | 2 000/2 000 | 1 996/2 000 | 1 997/2 000 | 5 993/6 000 (99.883%) |
| PINN-seeded shooting | 800 | 1 996/2 000 | 1 998/2 000 | 1 999/2 000 | 5 993/6 000 (99.883%) |
| Random-seeded shooting | — | 1 799/2 000 | 1 774/2 000 | 1 790/2 000 | 5 363/6 000 (89.383%) |

Totaux par méthode : Direct PINN `17 878/18 000 = 99.322%`, PINN-seeded shooting `17 978/18 000 = 99.878%`, random-seeded shooting `5 363/6 000 = 89.383%`.

### 7.3 Erreurs conditionnelles sur les sorties évaluables

Les quantiles de shooting portent sur les sorties spectralement certifiées et modalement évaluables, pas sur toutes les tentatives. Ils doivent être lus conjointement avec les taux de réussite.

| Méthode | Budget | `n` métriques | P50/P95 `|Delta ci|` | P50/P95 `|Delta omega_i|` | P50/P95 `E_p` | P50/P95 `E_gamma` |
|---|---:|---:|---:|---:|---:|---:|
| Direct PINN | 680 | 6 000 | 1.1184e-4 / 2.1405e-3 | 3.3162e-5 / 6.9987e-4 | 1.4104e-3 / 7.4200e-3 | 6.2754e-3 / 3.0076e-2 |
| Direct PINN | 720 | 6 000 | 1.0166e-4 / 1.7032e-3 | 2.9002e-5 / 5.8875e-4 | 1.4093e-3 / 7.4200e-3 | 6.2169e-3 / 3.0076e-2 |
| Direct PINN | 800 | 6 000 | 8.5835e-5 / 1.3510e-3 | 2.3399e-5 / 4.5296e-4 | 1.3587e-3 / 7.0090e-3 | 6.0727e-3 / 2.7414e-2 |
| PINN-seeded shooting | 680 | 5 994 | 9.2827e-6 / 2.6617e-5 | 2.5558e-6 / 1.0938e-5 | 2.0049e-6 / 1.2712e-5 | 3.6818e-6 / 3.1552e-5 |
| PINN-seeded shooting | 720 | 5 995 | 9.3349e-6 / 2.7063e-5 | 2.5462e-6 / 1.0940e-5 | 2.0051e-6 / 1.2719e-5 | 3.7178e-6 / 3.1992e-5 |
| PINN-seeded shooting | 800 | 5 996 | 9.3234e-6 / 2.7852e-5 | 2.5776e-6 / 1.0922e-5 | 2.0008e-6 / 1.2536e-5 | 3.6642e-6 / 3.1928e-5 |
| Random-seeded shooting | — | 5 365 | 9.2174e-6 / 2.8139e-5 | 2.3555e-6 / 1.0136e-5 | 1.8767e-6 / 1.1881e-5 | 3.6049e-6 / 3.0425e-5 |

Le shooting donne des erreurs très faibles parmi les trajectoires certifiées. La différence scientifique entre PINN-seeded et random-seeded apparaît surtout dans la robustesse de convergence et le taux conjoint, pas dans les quantiles conditionnels des sorties qui ont abouti.

### 7.4 Comparaison appariée Direct PINN / PINN-seeded shooting

| Budget | Seed | Les deux réussissent | Seeded seulement | Direct seulement | Aucun | Gain net seeded | `|Delta ci|` amélioré/dégradé/inchangé |
|---:|---:|---:|---:|---:|---:|---:|---|
| 680 | 1234 | 1 984 | 16 | 0 | 0 | +16 | 1 781 / 144 / 75 |
| 680 | 2345 | 1 982 | 15 | 2 | 1 | +13 | 1 832 / 111 / 57 |
| 680 | 3456 | 1 980 | 15 | 4 | 1 | +11 | 1 797 / 129 / 74 |
| 720 | 1234 | 1 984 | 16 | 0 | 0 | +16 | 1 768 / 149 / 83 |
| 720 | 2345 | 1 984 | 12 | 3 | 1 | +9 | 1 810 / 110 / 80 |
| 720 | 3456 | 1 986 | 11 | 2 | 1 | +9 | 1 773 / 136 / 91 |
| 800 | 1234 | 1 988 | 8 | 3 | 1 | +5 | 1 734 / 174 / 92 |
| 800 | 2345 | 1 988 | 10 | 1 | 1 | +9 | 1 773 / 136 / 91 |
| 800 | 3456 | 1 987 | 12 | 0 | 1 | +12 | 1 764 / 133 / 103 |
| **Total** | — | **17 863** | **115** | **15** | **7** | **+100** | **16 032 / 1 222 / 746** |

Le fichier `PINN_SEEDED_FINAL_AUDIT_V1_20261112/PAIRED_RANDOM_HYBRID.csv` conserve des statuts antérieurs au rescoring. Il est **HISTORICAL ONLY** pour une comparaison de classification finale ; ne pas mélanger ses flags initiaux avec les succès finaux ci-dessus.

### 7.5 Rescoring post-hoc : 834 promotions

| Méthode | Succès initiaux | Promotions | Succès finaux | Dénominateur |
|---|---:|---:|---:|---:|
| Direct PINN | 17 878 | 0 | 17 878 | 18 000 |
| PINN-seeded shooting | 17 349 | 629 | 17 978 | 18 000 |
| Random-seeded shooting | 5 158 | 205 | 5 363 | 6 000 |
| **Total shooting reclassé** | — | **834** | — | — |

Promotions PINN-seeded par `(budget, seed)` : `70,66,72` pour N680 ; `70,66,72` pour N720 ; `74,69,70` pour N800. Promotions random : `66,68,71` pour les seeds 1234, 2345, 3456.

Le rescoring :

- cible uniquement les trajectoires ayant le message initial de couverture modale incomplète, avec succès numérique et stage 1 certifié ;
- conserve `ci` fixe et ne réoptimise pas la racine ;
- prolonge la reconstruction modale, recalcule les métriques et réapplique les mêmes six seuils ;
- a été développé après inspection du TEST puis contrôlé sur 27 ancres TRAIN, dont 13 nécessitaient l'extension.

Il doit être décrit comme une correction/analyse post-hoc de support modal. Les résultats initiaux et finaux doivent tous deux être publiés ou clairement distingués.

### 7.6 Chronométrages mesurés

Configuration de comparaison documentée : N720/seed 2345 pour les méthodes basées sur l'atlas, seed 2345 pour random.

| Étape mesurée | Matériel/protocole | `n` | P50 | P95 |
|---|---|---:|---:|---:|
| Direct PINN spectral | V100-SXM2-32GB, 3 répétitions par point, médiane pointwise | 2 000 | 0.8249 ms | 0.8338 ms |
| Direct PINN complet sur grille | même GPU | 2 000 | 3.1352 ms | 4.4712 ms |
| Seed PINN pour shooting | même mesure GPU spectrale, job séparé | 2 000 | 0.8249 ms | 0.8338 ms |
| PINN-seeded shooting spectral | CPU Jean Zay, 1 thread, 1 mesure par point | 2 000 | 2 196.39 ms | 3 680.35 ms |
| PINN-seeded shooting grille complète | même CPU, sorties reconstructibles | 1 931 | 2 758.10 ms | 4 480.65 ms |
| Random shooting spectral | CPU Jean Zay, 1 thread, 1 mesure par point | 2 000 | 2 727.24 ms | 4 531.14 ms |
| Random shooting grille complète | même CPU, sorties reconstructibles | 1 706 | 3 392.08 ms | 5 341.05 ms |

**NOT VERIFIED.** Le modèle précis du CPU historique, une variance inter-job et un chronométrage end-to-end homogène GPU+CPU. Les colonnes hybrides end-to-end de la table maître sont vides. Il est interdit d'additionner le seed GPU et le shooting CPU pour présenter une mesure end-to-end, ou de transformer ces nombres en speedup matériel homogène.

### 7.7 Figures P4

| Usage | Chemin | État | Données représentées |
|---|---|---|---|
| Comparaison principale | `figures/article/p4_method_success_and_spectral_error_article.pdf` | **VERIFIED; AUTHOR_APPROVED** | Taux finaux, comparaison directe `ci_pred`/`ci_ref`, ECDF spectrale, variabilité budget/seed. Panneaux b–c : 2 000 IDs partagés, N720/seed 2345. |
| Rescoring | `figures/article/p4_rescoring_transitions_article.pdf` | **VERIFIED; AUTHOR_APPROVED** | Taux initiaux, 629+205 promotions et taux finaux, avec dénominateurs distincts. |
| Budget/seed | `figures/supplementary/p4_budget_seed.pdf` | **VERIFIED; ACCEPTED_FOR_REVIEW** | 21 configurations et promotions par méthode. |
| Méthodes appariées | `figures/supplementary/p4_paired_methods.pdf` | **VERIFIED WITH PROTOCOL CHECK** | Comparaisons appariées ; la légende doit préciser si le statut utilisé est initial ou final. |
| Heatmaps | `figures/supplementary/p4_error_heatmaps.pdf` | **VERIFIED** | Localisation des erreurs de la table P4, sans nouveau scoring. |

Légendes proposées :

> **Direct PINN and shooting-based predictions relative to the classical reference.** (a) Final joint-success rates over all audited configurations. (b,c) Matched predictions and absolute spectral-error distributions for the 2,000 shared test identifiers at budget 720 and seed 2345; random shooting has no anchor budget. (d) Final joint-success variability across anchor budgets and seeds. The black diagonal denotes equality with the classical reference and is not an additional method.

> **Effect of the frozen post-hoc modal-coverage rescoring.** Bars show initial joint-success percentages and the additional fraction promoted after extending modal reconstruction at fixed spectral roots. Exact initial and final counts are annotated. The correction promotes 629 PINN-seeded and 205 random-seeded evaluations; Direct PINN classifications are unchanged.

## 8. Robustesse, incertitude et limites

### 8.1 Convergence classique R0/R1/R2

Les niveaux changent uniquement les tolérances de l'intégrateur ODE :

- R0 : `rtol=1e-10`, `atol=1e-12` ;
- R1 : `rtol=1e-11`, `atol=1e-13` ;
- R2 : `rtol=1e-12`, `atol=1e-14`.

Population : 2 012 cas = 2 000 TEST + 1 P1 + 11 P2. Les trois comparaisons R0–R1, R0–R2 et R1–R2 portent sur `|Delta ci|` et sur les erreurs L2 relatives complexes de `p,q,u,v,rho` après interpolation commune et alignement par la pression.

Les 2 012 calculs ont abouti et passent le seuil de convergence `1e-4` défini pour le spectral et la pression ; les gels ultérieurs certifient également les autres champs. Les 30 écarts spectraux exactement nuls restent une masse en zéro et ne sont pas convertis en une précision arbitraire.

Maxima éditoriaux certifiés :

- spectral R0–R1 : `9.2246e-10` ; R1–R2 : `6.2757e-11` ;
- pression R0–R1 : `3.5998e-9` ; R1–R2 : `4.3811e-10`.

Ces écarts sont des estimations empiriques de sensibilité aux tolérances, pas des bornes rigoureuses ni un ordre formel de convergence.

### 8.2 `FINAL_UNCERTAINTY_V3`

Statut exact : `POINTWISE_SPECTRAL_BOUNDS_COMPUTED_MODAL_COMPATIBILITY_PENDING`.

Avec l'estimation empirique classique `delta_hat_ci`, V3 calcule pour l'erreur nominale `e` :

\[
e^- = \max(0,e-\widehat\delta_{c_i}),
\qquad
e^+ = e+\widehat\delta_{c_i}.
\]

L'enveloppe a été appliquée à 42 000 évaluations P4 et 115 évaluations P1/P2. Zéro classification spectrale P4 devient indéterminée. Il s'agit d'une propagation déterministe d'une sensibilité empirique, pas d'un intervalle de confiance ni d'une borne d'erreur exacte.

**NOT VERIFIED.** Les marges modales ne sont pas appliquées : les normes de raffinement plein domaine ne coïncident pas avec le masque et la normalisation du scoring P4/P1-P2.

### 8.3 Sensibilité seed/budget et interfaces

- Seed : les trois budgets P3 N680/N720/N800 restent au-dessus de 99% sur les trois seeds observés ; N720 varie de 99.20 à 99.40%, N800 de 99.35 à 99.55%.
- Budget : des gains moyens existent avec N800, mais les transitions ne sont pas monotones point par point et l'ablation est exploratoire.
- Interfaces : aucun terme explicite de continuité ou de blending n'est présent. Le routeur sélectionne un expert unique par aire, distance centrale normalisée puis identifiant.
- **NOT VERIFIED** : continuité empirique, amplitude des sauts et robustesse au franchissement d'une interface.
- Frontière neutre : la concentration des échecs dans des charts de haut Mach/nommés neutral est observée, mais aucune distance certifiée à la frontière n'est disponible.

### 8.4 Figure de robustesse

- `figures/article/p0_refinement_ecdf_article.pdf` — **VERIFIED; AUTHOR_APPROVED**. ECDF R0–R1 et R1–R2, 2 012 cas, 30 zéros spectraux explicitement exclus de l'axe log mais conservés dans la masse cumulative.
- `figures/supplementary/p0_refinement_error_maps.pdf` — **VERIFIED; NEEDS_VISUAL_REVISION**. Localisation spatiale des sensibilités, sans statut de borne rigoureuse.

Légende proposée :

> **Empirical sensitivity of the classical references to ODE-tolerance refinement.** Cumulative distributions compare R0–R1 and R1–R2 spectral, pressure-mode and transverse-velocity differences over 2,012 references. Thirty exactly zero spectral differences in each displayed comparison are retained as probability mass at zero and are not placed on the logarithmic axis. The curves quantify numerical sensitivity over the tested tolerances, not a rigorous discretization-error bound.

## 9. Inventaire éditorial consolidé

### 9.1 Figures recommandées par sous-section

| Sous-section | Figure principale recommandée | Supplément utile | Statut éditorial |
|---|---|---|---|
| 5.1 P1/P2 | `p1_seed_sensitivity_article.pdf`, puis `p2_best_spectral_branches_article.pdf` | `p1_modal_errors.pdf`, `p2_best_error_heatmaps.pdf`, `p2_modal_error_ecdf.pdf` | Principales **ACCEPTED_FOR_REVIEW** ; heatmap P2 à revoir à taille finale. |
| 5.2 Atlas/budget | aucune figure principale supplémentaire obligatoire ; renvoi possible au routage de la méthode | `p3_anchor_budget_ablation.pdf` | Ablation **ACCEPTED_FOR_REVIEW**, exploratoire. |
| 5.3 P3 accuracy | `p3_atlas_coverage_and_test_errors_article.pdf` | `p3_error_ecdf.pdf`, `p3_three_family_mode_comparisons_article.pdf` | Carte et profils **NEEDS_VISUAL_REVISION** ; ECDF acceptée. |
| 5.4 P4 methods | `p4_method_success_and_spectral_error_article.pdf`, `p4_rescoring_transitions_article.pdf` | `p4_budget_seed.pdf`, `p4_paired_methods.pdf` | Deux principales **AUTHOR_APPROVED**. |
| 5.5 Robustness | `p0_refinement_ecdf_article.pdf` | `p0_refinement_error_maps.pdf` | ECDF **AUTHOR_APPROVED** ; cartes à revoir. |

### 9.2 Figures manquantes — ne pas générer dans cet audit

- ablation certifiée du nombre de charts pour le protocole final C50/N720 : **NOT VERIFIED** ;
- continuité ou saut inter-experts sur les interfaces : **NOT VERIFIED** ;
- coupes dédiées près de la frontière neutre : **NOT VERIFIED** ;
- profils modaux P2 article provenant des `model_best` : source de profils alignés absente ;
- figure d'incertitude modale compatible avec les métriques finales : **NOT VERIFIED** ;
- benchmark end-to-end hybride GPU+CPU sur matériel homogène : non mesuré.

### 9.3 Contrôle visuel réalisé

Les PDF suivants ont été rendus en PNG et inspectés : P1 seed sensitivity, P2 spectral branches, P3 anchor-budget ablation, P3 coverage/error maps, P3 error ECDF, P3 routing, P3 three-family modes, P3 modal formulations, P4 method comparison, P4 rescoring, P4 budget/seed et P0 refinement ECDF.

Résultat : aucun PDF inspecté n'est corrompu ou coupé. P1/P2 et P4 sont lisibles dans leurs variantes article. P3-01 et P3-02 restent denses et conservent le statut éditorial `NEEDS_VISUAL_REVISION`; leur contenu scientifique est néanmoins cohérent avec les tables figées. Aucune figure n'a été régénérée ou modifiée.

## 10. Affirmations autorisées et interdites

### 10.1 Autorisées

1. Les cinq essais P1 physics-only approchent la paire propre sans supervision classique active dans les mises à jour, mais la précision spectrale n'est pas uniformément stabilisée.
2. Le protocole P2 combinant supervision spectrale et modale réduit les erreurs spectrales, de pression et de Riccati sur les 55 paires archivées par rapport au physics-only.
3. L'atlas canonique C50/N720 atteint 1 984/2 000 réussites conjointes ; les 16 échecs sont spectraux et non modaux selon les six seuils figés.
4. Les erreurs P3 sont faibles en médiane, avec une queue concentrée dans quelques charts, notamment `HM2_NEUTRAL3`.
5. Le PINN-seeded shooting possède le taux conjoint final le plus élevé de la comparaison P4, tandis que le random-seeded shooting a un taux nettement plus faible.
6. Parmi les sorties de shooting certifiées, les erreurs conditionnelles des deux initialiseurs sont de même ordre ; l'avantage principal du seed PINN est la robustesse de convergence observée.
7. Le rescoring post-hoc promeut exactement 834 évaluations à racine spectrale fixe, sans modifier Direct PINN.
8. Les enveloppes V3 ne rendent aucune classification spectrale P4 indéterminée.

### 10.2 Interdites ou à qualifier

1. Interdit : conclure que les PINNs physics-only sont intrinsèquement incapables de résoudre le problème.
2. Interdit : attribuer séparément l'amélioration P2 à la seule supervision spectrale ou à la seule supervision modale.
3. Interdit : qualifier les huit `alpha` P2 non ancrés de jeu externe aveugle.
4. Interdit : présenter N720 ou 50 charts comme un optimum mathématique/statistique.
5. Interdit : écrire que les 16 échecs P3 sont des échecs d'exécution.
6. Interdit : attribuer causalement les échecs aux interfaces ou à la frontière neutre sans métrique dédiée.
7. Interdit : présenter le rescoring comme une règle a priori aveugle ou une nouvelle optimisation spectrale.
8. Interdit : comparer directement les latences GPU et CPU comme un speedup matériel homogène, additionner des jobs séparés en un temps hybride mesuré ou inventer un temps classique de référence.
9. Interdit : appeler les écarts R0/R1/R2 des bornes rigoureuses ou des intervalles de confiance.
10. Interdit : appliquer les enveloppes V3 aux métriques modales.

## 11. Organisation proposée de la section 5

### 5.1 Preliminary single-point and branch experiments

1. P1 : cinq seeds, résultats retenus et minima transitoires ; Figure P1-01.
2. Interprétation prudente : capacité d'approche, difficulté de stabilisation.
3. P2 : tableau physics-only/hybride, paires 55/55 et points non directement supervisés ; Figure P2-01.
4. Reporter les distributions modales détaillées en supplément.

### 5.2 Anchor-budget sensitivity of the fixed 50-chart atlas

1. Déclarer que le nombre de charts reste fixe.
2. Présenter V1 N600–N850 et les transitions appariées contre N720.
3. Ajouter la campagne trois-seeds N680/N720/N800.
4. Conclure que N720 est le baseline retenu, non un optimum démontré ; Figure P3-08 en supplément.

### 5.3 Accuracy of the canonical C50/N720 atlas

1. Ouvrir par 2 000 exécutions, 1 984 succès conjoints, 16 échecs.
2. Donner le tableau global spectral/modal.
3. Décrire la localisation par chart et la table des 16 échecs.
4. Qualifier l'observation haut-M/neutral et déclarer la continuité d'interface non testée ; Figure P3-01, ECDF P3-06 en supplément.

### 5.4 Direct inference and shooting refinement

1. Définir les 21 configurations et les populations.
2. Présenter succès initiaux et finaux séparément.
3. Donner les erreurs conditionnelles, puis les comparaisons appariées direct/seeded.
4. Décrire le rescoring post-hoc et ses 834 promotions.
5. Terminer par les chronométrages mesurés et leurs limites ; Figures P4-01 et P4-04.

### 5.5 Robustness and numerical uncertainty

1. R0/R1/R2 et figure P0-05.
2. Enveloppes spectrales V3 et stabilité des classifications.
3. Sensibilité aux seeds/budgets.
4. Limites : TEST déjà inspecté pour certaines ablations, continuité inter-experts non évaluée, frontière neutre seulement suggestive, incertitude modale non compatible.

## 12. Conclusion de certification

**READY FOR SECTION 5 RESULTS DRAFT, WITH EXPLICIT LIMITATIONS.**

Les valeurs P1/P2, les ablations d'ancres à C50 fixe, les résultats P3 canoniques, les 42 000 évaluations P4, les 834 promotions, la convergence classique et l'incertitude spectrale V3 sont suffisamment documentés pour rédiger les cinq sous-sections. Les affirmations d'optimalité, de continuité aux interfaces, de causalité near-neutral, d'incertitude modale et de timing hybride end-to-end restent exclues.

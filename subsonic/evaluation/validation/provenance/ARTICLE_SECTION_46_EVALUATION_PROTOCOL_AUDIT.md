# Audit ciblé — Section 4.6 « Evaluation protocol and success criteria »

Date de l'audit : 2026-11-26  
Périmètre : résultats subsoniques définitifs, en lecture seule. Aucun entraînement, shooting ou recalcul scientifique n'a été exécuté.

## Décision synthétique

Les critères d'évaluation pointwise, la convergence numérique des références classiques, la propagation **spectrale** de l'incertitude empirique, le rescoring modal post-hoc et le périmètre des chronométrages sont documentés par des artefacts figés. La section 4.6 peut être rédigée à condition de ne présenter ni les écarts R0/R1/R2 comme des bornes rigoureuses ou des intervalles de confiance, ni les temps GPU et CPU séparés comme un temps hybride end-to-end mesuré. La propagation de marges numériques aux métriques modales reste `NOT VERIFIED`.

## 1. Protocole d'acceptation pointwise

Le validateur canonique évalue chaque point TEST indépendamment. Pour une référence classique \(c_i^{\mathrm{ref}}\) et une prédiction \(c_i\), il définit

\[
e_{c,\mathrm{abs}}=|c_i-c_i^{\mathrm{ref}}|,
\qquad
e_{c,\mathrm{rel}}=\frac{|c_i-c_i^{\mathrm{ref}}|}{\max(|c_i^{\mathrm{ref}}|,0.05)},
\qquad
e_\omega=\alpha |c_i-c_i^{\mathrm{ref}}|.
\]

Une réussite requiert simultanément les six conditions suivantes :

\[
e_{c,\mathrm{abs}}\le 10^{-2},\quad
e_{c,\mathrm{rel}}\le 10^{-1},\quad
e_\omega\le 2\times10^{-3},\quad
e_p\le0.35,\quad
O_p\ge0.90,\quad
O_q\ge0.80.
\]

Les erreurs modales sont calculées après alignement complexe global de la prédiction sur la pression de référence. Sur le masque modal \(\mathcal M\),

\[
e_f=\left(\frac{\int_{\mathcal M}|f-f_{\mathrm{ref}}|^2\,dy}
{\int_{\mathcal M}|f_{\mathrm{ref}}|^2\,dy}\right)^{1/2},
\qquad
O_f=\frac{|\int_{\mathcal M}f^*f_{\mathrm{ref}}\,dy|}
{\|f\|_{\mathcal M}\|f_{\mathrm{ref}}\|_{\mathcal M}}.
\]

Le masque canonique utilise \(|y|\le12\) et \(|p_{\mathrm{ref}}|\ge0.02\max|p_{\mathrm{ref}}|\), avec les replis codés lorsque moins de 20 points subsistent. `q_rel` et les erreurs reconstruites de \(\rho,u,v,\gamma\) sont rapportées, mais ne font pas partie des six seuils d'acceptation. Aucun seuil supplémentaire sur une moyenne ou un maximum global du TEST n'est implémenté.

**Sources :**

- `results/p3/atlas_campaign_snapshots/releases/C50_N720_BASELINE_FULL_MODAL_RELEASE_v1/scripts/evaluation_core.py`, lignes 26–41 ;
- `results/p3/atlas_campaign_snapshots/releases/C50_N720_BASELINE_FULL_MODAL_RELEASE_v1/source/runtime/metrics.py`, lignes 5–79 et 116–138 ;
- `results/p4/article_metric_tables/SIX_CRITERIA_THRESHOLDS.csv`.

## 2. Convergence des références classiques

### Niveaux effectivement exécutés

- **R0** : modes TEST archivés et figés ; pour les 12 références P1/P2, régénération par le solveur historique avec ses tolérances par défaut `rtol=1e-10`, `atol=1e-12`.
- **R1** : même solveur, mêmes équations, recherche spectrale, conditions aux limites et normalisation ; seules les tolérances d'intégration adaptative deviennent `rtol=1e-11`, `atol=1e-13`.
- **R2** : idem avec `rtol=1e-12`, `atol=1e-14`.

Ces niveaux raffinent les tolérances de l'intégrateur ODE, pas la densité du maillage de sortie.

### Métriques calculées

Pour les trois paires R0–R1, R0–R2 et R1–R2, l'audit calcule :

- l'écart spectral \(|\Delta c_i|\) ;
- les erreurs L2 relatives complexes de \(p,q,u,v,\rho\), après interpolation sur une grille physique commune sans extrapolation et application à tous les champs du facteur complexe optimal déterminé par \(p\).

L'estimation empirique associée à la référence archivée est

\[
\widehat\delta_{c_i}=\max\bigl(|c_i^{R0}-c_i^{R1}|,|c_i^{R0}-c_i^{R2}|\bigr),
\]

et, pour chaque champ modal \(f\),

\[
\widehat\delta_f=\max\bigl(e_f(R0,R1),e_f(R0,R2)\bigr).
\]

Le critère de convergence principal est : les trois écarts spectraux et les trois erreurs relatives de pression sont strictement inférieurs à \(10^{-4}\). Les autres champs sont aussi testés et consignés séparément. Les 2 012 cas ont été calculés sans échec : 2 000 TEST, un P1 et 11 P2. Les 2 000 TEST passent le critère spectral+pression et le critère plus strict portant sur tous les champs ; le gel de continuité certifie également 12/12 cas P1/P2 pour tous les champs.

Le contrôle éditorial figé rapporte 30 écarts spectraux exactement nuls aux deux comparaisons affichées. Les maxima sont \(9.2246\times10^{-10}\) pour R0–R1 et \(6.2757\times10^{-11}\) pour R1–R2 ; R1–R2 est inférieur à R0–R1 pour 96.87 % des cas spectraux. Pour la pression, les maxima correspondants sont \(3.5998\times10^{-9}\) et \(4.3811\times10^{-10}\), R1–R2 étant inférieur dans 100 % des cas. Ces observations montrent une faible sensibilité aux tolérances testées, sans établir un ordre asymptotique de convergence.

**Sources figées :**

- `results/uncertainty/jean_zay_final_run/CLASSICAL_CONVERGENCE_TEST_P12_V1/FINAL/CLASSICAL_REFINEMENT_ALL_2012.csv` — SHA256 `f335cbe587a0eb317cf473e594fdd11692bbfddc4d5680d5c0cd3ab9233b450d` ;
- `results/uncertainty/jean_zay_final_run/CLASSICAL_CONVERGENCE_TEST_P12_V1/FINAL/CLASSICAL_REFINEMENT_STATUS.json` — SHA256 `8f3221d54dc106fc767cfe8e737f33a97f999a12d674b9a00da564f624fc7274` ;
- `scripts/reproduce/hpc_originals/KH_CLASSICAL_CONVERGENCE_TEST_P12_V1.py` ;
- `results/uncertainty/jean_zay_final_run/CLASSICAL_CONTINUITY_V1/CLASSICAL_CONTINUITY_REVIEW_FREEZE_V1.json` ;
- `validation/publication_figures_20261123/CANONICAL_P0_P4_INTEGRATION_AUDIT.json`.

## 3. Incertitude numérique : dernière analyse et portée autorisée

La version locale la plus récente trouvée est `FINAL_UNCERTAINTY_V3`; aucun `V4` ou artefact ultérieur explicitement figé n'a été trouvé. Son statut exact est `POINTWISE_SPECTRAL_BOUNDS_COMPUTED_MODAL_COMPATIBILITY_PENDING`.

Pour une erreur nominale \(e=|c_i-c_i^{R0}|\), V3 construit l'enveloppe déterministe par inégalité triangulaire

\[
e^- = \max(0,e-\widehat\delta_{c_i}),
\qquad
e^+ = e+\widehat\delta_{c_i}.
\]

Cette enveloppe a été calculée pour 42 000 évaluations P4 et 115 évaluations P1/P2 des meilleurs modèles. Elle est une propagation déterministe d'une **estimation empirique de sensibilité au raffinement**. Ce n'est ni une borne d'erreur rigoureuse sur la solution exacte, ni un intervalle de confiance, ni une incertitude statistique. Aucune classification spectrale P4 ne devient indéterminée sous cette enveloppe (`spectral_classification_uncertain = 0`).

Les marges modales n'ont pas été appliquées : les normes classiques plein domaine ne sont pas directement comparables au masque et à la normalisation du scoring P4, et la compatibilité avec le domaine de la métrique P1/P2 V2 reste à établir. Les résultats modaux indépendants P1/P2 sont bien gelés séparément (`P12_INDEPENDENT_BEST_MODAL_AUDIT_FROZEN`, 15 modèles, 115 évaluations), mais ils ne certifient pas une marge `±` modale issue du raffinement.

**Sources :**

- `results/uncertainty/jean_zay_final_run/FINAL_UNCERTAINTY_V3/FINAL_SPECTRAL_UNCERTAINTY_STATUS.json` — SHA256 `9801b742fa6e66d50db2133286331d83b25fa9cf7d7d573a040e3a6992f7a042` ;
- `results/uncertainty/jean_zay_final_run/FINAL_UNCERTAINTY_V3/P4_POINTWISE_SPECTRAL_ERROR_BOUNDS_42000.csv` — SHA256 `f6425530ff7d7079c10ebb5d239fa31873cd77093c1d58a16027924bce5feff5` ;
- `results/uncertainty/jean_zay_final_run/FINAL_UNCERTAINTY_V3/P12_BEST_SPECTRAL_ERROR_BOUNDS_115.csv` ;
- `scripts/reproduce/hpc_originals/KH_SUB_FINAL_UNCERTAINTY_V3.py` ;
- `results/uncertainty/jean_zay_final_run/P12_MODAL_INDEPENDENT_V2/P12_BEST_FINAL_FREEZE_MANIFEST.json` — SHA256 `7f76254a9695f3fae4d6cee1289833d2fd068d323567bfe62e7ab6239caa82a6`.

## 4. Réévaluation modale post-hoc

Le protocole initial déclarait en échec les trajectoires qui ne couvraient pas entièrement le masque modal de référence. Après inspection du TEST, une correction de support a été développée puis vérifiée sur 27 ancres TRAIN, dont 13 nécessitaient l'extension. Elle doit donc être décrite comme une analyse/correction **post-hoc**, et non comme une règle d'acceptation aveugle définie a priori.

Le rescoring V3 sélectionne exactement les lignes dont le message initial est `Predicted trajectory does not cover the reference modal mask`, avec `numerical_success=True`, `joint_success=False` et `stage1_certified=True`. Il :

- conserve \(c_i\) inchangé (`ci_fixed`) et ne réoptimise aucune racine spectrale ;
- reconstruit avec `match_y=1.0` et `min_y_limit=12.0` ;
- exige un mismatch stage 1 inférieur à 0.05 et un mismatch stage 2 inférieur à 0.01 ;
- vérifie la couverture complète du même masque modal canonique ;
- recalcule ensuite les métriques et réapplique les six seuils historiques.

Au total, 834 points ont été réévalués et promus : 629 pour le shooting initialisé par PINN et 205 pour le shooting initialisé aléatoirement. Les succès passent respectivement de 17 349 à 17 978 sur 18 000, et de 5 158 à 5 363 sur 6 000. Les 17 878 succès Direct PINN sur 18 000 ne sont pas modifiés. Les flags et métriques initiaux restent conservés séparément ; les résultats finaux ne doivent pas être présentés comme les résultats bruts du protocole initial.

**Sources :**

- `results/p4/method_comparison_snapshot/C50_FINAL_PINN_VS_SHOOTING_V1_20261109/MODAL_COVERAGE_RESCORING_V3_20261113/MANIFEST.json` ;
- `results/p4/method_comparison_snapshot/C50_FINAL_PINN_VS_SHOOTING_V1_20261109/MODAL_COVERAGE_RESCORING_V3_20261113/rescore.py` ;
- `results/p4/method_comparison_snapshot/C50_FINAL_PINN_VS_SHOOTING_V1_20261109/FINAL_V2_REPRODUCIBILITY_AUDIT_V1_20261113/AUDIT.json` ;
- `results/uncertainty/jean_zay_final_run/FINAL_UNCERTAINTY_V3/P4_ORIGINAL_VS_RESCORED_JOINT_SUCCESS_21.csv` — SHA256 `0fa178a9d1d9522e76e877b0616d02a980008e33a504973eb0212e133b9008bf`.

## 5. Benchmarks : matériel et périmètre mesuré

### Direct PINN

Le benchmark définitif GPU utilise une **Tesla V100-SXM2-32GB**, un GPU et quatre CPU alloués au job. Pour chacune des neuf configurations `(N680,N720,N800) × (1234,2345,3456)`, les 2 000 points TEST sont exécutés trois fois ; la médiane des trois répétitions est prise par point, puis P50/P95 sont calculés sur les 2 000 points. Cinq warm-ups sont réalisés au premier point de chaque chart. Le chargement des modèles et la lecture des références sont hors chronométrage.

- `spectral_ms` inclut le routage et l'inférence du réseau spectral \(c_i\).
- `full_ms` inclut le routage et l'inférence de \(p,q,c_i\) sur la grille \(y\) de référence ; il n'inclut ni scoring contre la référence, ni chargement du modèle, ni I/O.

Pour la configuration canonique N720/seed 2345 : Direct PINN spectral P50/P95 = **0.8249/0.8338 ms** ; Direct PINN complet P50/P95 = **3.1352/4.4712 ms**.

### Shooting initialisé par PINN et shooting aléatoire

Les campagnes de shooting sont exécutées sur la partition CPU Jean Zay avec un CPU par tâche et les bibliothèques numériques limitées à un thread. Chaque point est chronométré une fois ; les P50/P95 sont des quantiles entre les 2 000 points, pas des médianes de répétitions par point.

- `spectral_s` mesure la construction du solveur et la recherche locale de \(c_i\) par Nelder–Mead.
- `solve_total_s` ajoute, lorsque les certifications intermédiaires passent, l'optimisation d'amplitude et la reconstruction modale native.
- `full_grid_s = solve_total_s + projection_s` ajoute l'interpolation/projection sur la grille de référence, mais exclut le chargement de la référence et le calcul des métriques.
- Le tirage de l'initialisation aléatoire est effectué avant le début du chronométrage.

Pour N720/seed 2345, le shooting initialisé par PINN donne : spectral CPU P50/P95 = **2196.39/3680.35 ms** ; grille complète CPU P50/P95 = **2758.10/4480.65 ms**. Pour le shooting aléatoire seed 2345 : spectral CPU P50/P95 = **2727.24/4531.14 ms** ; grille complète CPU P50/P95 = **3392.08/5341.05 ms**.

La latence GPU produisant l'initialisation PINN et le shooting CPU ont été mesurés dans des jobs séparés. Les colonnes end-to-end hybrides sont vides dans la table maître. Leur somme ne constitue donc pas une mesure end-to-end. Aucun temps comparable de la référence classique n'est fourni.

**NOT VERIFIED :** modèle précis du processeur CPU des jobs de shooting ; versions exactes du pilote GPU et de la pile logicielle dans les artefacts figés disponibles ; variance inter-job ; répétitions pointwise pour les deux méthodes de shooting.

**Sources :**

- `results/p4/method_comparison_snapshot/C50_FINAL_PINN_VS_SHOOTING_V1_20261109/PINN_GPU_FINAL_AUDIT_V1_20261112/AUDIT.json` ;
- `results/p4/method_comparison_snapshot/C50_FINAL_PINN_VS_SHOOTING_V1_20261109/PINN_GPU_TIMING_V1_20261112/bench.py` et `run_full_v1.slurm` ;
- `results/p4/method_comparison_snapshot/C50_FINAL_PINN_VS_SHOOTING_V1_20261109/PINN_SEEDED_SHOOT_TEST2000_V1_20261111/run_test.py` et `run.slurm` ;
- `results/p4/method_comparison_snapshot/C50_FINAL_PINN_VS_SHOOTING_V1_20261109/RANDOM_SHOOT_TEST2000_V1_20261111/run_test.py` et `run.slurm` ;
- `results/p4/method_comparison_snapshot/C50_FINAL_PINN_VS_SHOOTING_V1_20261109/FINAL_ARTICLE_MASTER_TABLE_V1_20261113/MASTER_SPECTRAL_MODAL_TIMING.csv` — SHA256 `bbc2f71abd01d26250b3b90d92b503fcb50ca1e1cc3515fbfc504306a7bc51eb` ;
- `results/p4/method_comparison_snapshot/C50_FINAL_PINN_VS_SHOOTING_V1_20261109/FINAL_ARTICLE_MASTER_TABLE_V1_20261113/METHODOLOGY.json`.

## 6. Provenance à retenir pour la publication

1. Convergence classique : `CLASSICAL_CONVERGENCE_TEST_P12_V1/FINAL`, complétée par le gel `CLASSICAL_CONTINUITY_REVIEW_FREEZE_V1.json`.
2. Incertitude spectrale : `FINAL_UNCERTAINTY_V3`; les versions V1/V2 sont historiques et ne doivent pas remplacer V3.
3. Métriques P4 et timing : `FINAL_ARTICLE_MASTER_TABLE_V1_20261113`, avec `METHODOLOGY.json` et les audits finaux GPU, PINN-seeded, random et V2.
4. Rescoring modal : `MODAL_COVERAGE_RESCORING_V3_20261113`, intégré et vérifié dans `FINAL_UNCERTAINTY_V3`.
5. Métriques modales P1/P2 : gel `P12_BEST_FINAL_FREEZE_MANIFEST.json`; ne pas substituer les anciennes exportations modales non indépendantes.

Les sorties de convergence sont inscrites comme `FROZEN_TRANSFER_V2` dans `reproducibility/FILE_MANIFEST_SHA256.csv`. Les SHA recalculés pendant cet audit correspondent aux SHA de gel et aux SHA d'entrée enregistrés par V3. Aucun artefact scientifique n'a été modifié.

## 7. Affirmations autorisées et interdites

### Autorisées

- « Les références classiques ont été testées à trois niveaux de tolérance ODE, et les 2 012 cas satisfont le seuil de convergence \(10^{-4}\) défini pour les écarts spectraux et modaux. »
- « Les erreurs spectrales ont été encadrées par une enveloppe déterministe issue de la sensibilité empirique R0/R1/R2 ; aucune décision spectrale P4 n'a changé dans cette enveloppe. »
- « Le succès est évalué point par point par trois critères spectraux et trois critères modaux. »
- « Une analyse post-hoc de couverture modale a reconstruit 834 trajectoires à racine spectrale fixe et a promu 629 cas PINN-seeded et 205 cas random-seeded. »
- « Les latences Direct PINN sont des mesures GPU répétées trois fois par point ; les temps de shooting sont des mesures CPU à un thread, une exécution par point. »

### Interdites ou à qualifier explicitement

- Interdit : qualifier \(\widehat\delta\) de borne rigoureuse sur l'erreur de discrétisation, d'intervalle de confiance ou d'incertitude statistique.
- Interdit : appliquer les enveloppes V3 aux métriques modales ou annoncer une certification modale `±` ; `NOT VERIFIED`.
- Interdit : présenter le rescoring comme un protocole aveugle défini avant inspection du TEST, ou comme une nouvelle optimisation spectrale.
- Interdit : additionner la latence GPU du seed et le temps CPU de shooting pour annoncer un end-to-end mesuré.
- Interdit : comparer les temps comme un speedup matériel homogène entre méthodes, ou inventer un temps pour la référence classique.
- Interdit : présenter les agrégats P50/P95 comme des intervalles de confiance.

## Statut pour la rédaction

**READY FOR SECTION 4.6 DRAFT, WITH EXPLICIT LIMITATIONS.** Les seuls points `NOT VERIFIED` portent sur la propagation modale des incertitudes numériques, le modèle exact du CPU et de la pile logicielle des jobs historiques, et une latence hybride GPU+CPU end-to-end homogène.

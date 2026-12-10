# C50 — export complet des métriques avant archivage STORE

Ce dossier est **indépendant** des anciens dossiers de campagnes et doit rester sur WORK pour préparer les figures de l’article.
Il contient les **12 budgets effectivement évalués** et les trois seeds pour N680, N720, N800 : **18 réalisations**, **36000 observations TEST2000** et **15522 occurrences diagnostiques TRAIN locales**.

## Tables pour les figures

- `TEST_ALL_METRICS_LONG.csv` : une ligne par `(budget, seed, test_id)` ; **toutes les colonnes de `SEALED_RESULTS.csv` conservées sans arrondissement**, y compris `ci_ref`, `ci_pred`, `ci_abs_err`, `ci_rel_err_reg`, `omega_abs_err`, `p_rel`, `q_rel`, `p_overlap`, `q_overlap`, `rho_rel`, `u_rel`, `v_rel`, `gamma_rel` lorsqu'elles existent. Idéal pour figures seaborn/matplotlib, filtres par chart ou calculs futurs.
- `TEST_ALL_METRICS_WIDE.csv` : une ligne par point TEST et une colonne par métrique×configuration, pour comparaisons point à point.
- `TRAIN_ALL_METRICS_LONG.csv` : tous les diagnostics locaux TRAIN, y compris les répétitions d'ancres dans les charts qui se recouvrent. **Ne pas interpréter les occurrences comme indépendantes**.
- `METRIC_STATS_BY_RUN.csv` : stats de toutes les colonnes numériques pour chaque configuration et `TEST2000` / `TRAIN_LOCAL` (n, min, p05, médiane, moyenne, p95, p99, max, écart-type d'échantillon).
- `METRIC_STATS_BY_CHART.csv` : mêmes statistiques chart par chart.
- `TEST_COVERAGE_BY_CHART.csv` : réussites/échecs par chart.
- `TEST_FAILURES_LONG.csv` : toutes les lignes TEST en échec avec les métriques originales.
- `TEST_PASS_MATRIX_2000x18.csv` : comparaison booléenne appariée par identifiant TEST.
- `RUN_COVERAGE_SUMMARY.csv` : résultat global pour les 18 réalisations.
- `THREE_SEED_REPRO_SUMMARY.csv` : moyenne, écart-type et intersection des points réussis pour N680/N720/N800.
- `SIX_CRITERIA_THRESHOLDS.csv` : seuils non modifiés.
- `TRAINING_LOSS_HISTORIES_LONG.csv.gz` : les historiques complets PRIMARY/PREFIT/JOINT des 18 réalisations (2 700 fichiers fusionnés dans un CSV gzip), pour les futures figures de loss.
- `TRAINING_HISTORY_FILE_INDEX.csv` : empreintes et tailles en lignes de chaque historique.
- `INPUT_SHA256.csv` : SHA256 des entrées originales, dont **900 CSV TRAIN par chart**, **2 700 historiques**, manifestes, sources verrouillées et résultats TEST.
- `ORIGINAL_EVALUATION_SUMMARIES.json`, `EXPORT_METADATA.json` : contexte et schémas.
- `OUTPUT_SHA256SUMS.txt` : contrôle d'intégrité des tables exportées.

## Intégrité et limites

Tous les fichiers originaux ont été **lus uniquement**. Aucun checkpoint, modèle, script, manifest, symlink ou référence n'a été modifié ou déplacé.
Le benchmark TEST2000 a déjà été examiné ; les statistiques doivent être présentées comme une comparaison sur un benchmark commun contrôlé, et non comme un nouveau holdout indépendant.
Les fichiers de métriques ne contiennent **pas** les historiques de loss par époque (volumineux), les profils complexes bruts, les poids des PINNs, ni les fichiers des références classiques. Ces historiques restent à préserver dans leurs archives scientifiques sur STORE ; l'export figure-ready couvre les métriques TRAIN et TEST. Conserver sur WORK les neuf modèles N680/N720/N800 et les données nécessaires au benchmark de shooting.
Ne pas archiver ni déplacer les assets supersoniques, les références classiques ou le pipeline de shooting avant validation de ses dépendances.

## Vérification

`python -B kh_c50_export_all_metrics_before_store_v1.py --work "$WORK" verify`

Ou dans ce dossier : `sha256sum -c OUTPUT_SHA256SUMS.txt`

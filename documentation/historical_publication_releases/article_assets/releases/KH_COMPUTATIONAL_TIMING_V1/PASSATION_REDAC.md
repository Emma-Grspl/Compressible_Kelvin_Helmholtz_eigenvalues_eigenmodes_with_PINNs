# Passation rédaction — coût computationnel KH (15 décembre 2026)

## Résultat et décision

T0, T1 (deux régimes) et T2 subsonique sont clôturés. T2 supersonique est exploité à partir des durées historiques canoniques nearest-anchor. Les trois tables historiques ont été vérifiées par SHA-256. Aucune campagne supplémentaire n'a été effectuée pour cette release. La comparaison est **descriptive** et les ratios ne sont pas des speedups end-to-end appariés. Ne pas remplacer les autres résultats ou figures physiques déjà validés.

## T1 — direct PINN (ms)

Statistiques sur les médianes de sept répétitions par couple configuration–point. 9 configurations subsoniques × 64 points, 3 supersoniques × 64. 450 + 51 experts couverts. Gold 6248, un CPU logique, un thread, cinq warmups par expert actif, modèles préchargés, grille y ∈ [-12,12] de 241 points. Chronométrage sans chargement, scoring ou sauvegarde ; latences totales mesurées directement. Validation des sorties et des classifications historiques sur les points sélectionnés. Les appels composants sont distincts et leurs médianes ne sont pas additives.

| Régime | n | Spectre seul (P50) | Routage + spectre (P50) | Direct total (moy.) | Direct total (P50) | Direct total (P95) |
|---|---:|---:|---:|---:|---:|---:|
| Subsonique | 576 | 0.235 | 0.334 | 7.892 | 6.731 | 13.346 |
| Supersonique | 192 | 0.283 | 0.442 | 11.215 | 11.292 | 12.371 |

CV médian total : 2.48% et 3.06%, respectivement. T1 raw max subsonique 333.859 ms ; P99 des médianes 14.825 ms ; aucune suppression manuelle des outliers.

## T2 — classique

Subsonique : T2 mesure 768 racines certifiées (576 PINN-seeded, 192 random-seeded) × 7. Reconstruction nominale et stricte, interpolation des champs et vérifications C1 ; réglages et contrôles documentaires mis en cache hors chronométrage. Reproduction exacte des champs archivés aux 5 376 répétitions. P50 agrégé 436.475 ms ; P95 488.994 ms ; CV médian 0.370%. Supersonique : historique `NEAREST_ANCHOR_V1` (Gold 6248, une observation archivée par tentative), 8 966 tentatives modales sur 12 000 recherches spectrales. P50 toutes tentatives modales 470.521 ms ; P50 modes évalués seulement 470.756 ms (8 928). Les 38 reconstructions non certifiées ne sont pas des modes évalués. Les 3 034 cas sans racine ne sont pas des reconstructions de durée nulle.

| Régime | Méthode | n tentatives | Solve spectral moyen (s) | Solve spectral P50 (s) | Solve spectral P95 (s) | n reconstructions | Modal P50 (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| Subsonique | PINN-seeded | 18000 | 0.313 | 0.287 | 0.439 | 576 | 432.348 |
| Subsonique | Random-seeded | 6000 | 6.200 | 0.687 | 26.988 | 192 | 461.035 |
| Supersonique | PINN-seeded | 6000 | 1.213 | 0.738 | 1.407 | 5871 | 469.117 |
| Supersonique | Random-seeded | 6000 | 19.294 | 17.153 | 62.736 | 3095 | 473.196 |

Ne pas confondre `solve_seconds` et `spectral_pipeline_seconds` en supersonique (ce dernier inclut initialisation et coût PINN). CPU historique subsonique non établi. Les résultats de succès conjoint sont 17 991/18 000 et 4 580/6 000 (subsonique), 5 847/6 000 et 3 079/6 000 (supersonique) pour PINN-seeded et random. Les 3 081 random modes supersoniques évalués ne sont pas tous des succès conjoints.

### Rapports descriptifs (random / PINN-seeded)

- Recherche spectrale seule : 19.81 (rapport des moyennes) et 2.39 (rapport des médianes) en subsonique ; 15.91 et 23.24 en supersonique.
- Pipeline cumulé supersonique, toutes tentatives : PINN-seeded moyen 1.692 s, P50 1.217 s, P95 1.912 s ; random moyen 19.557 s, P50 17.182 s, P95 62.736 s. Rapports 11.56 et 14.12. Somme des temps de composantes, pas une mesure wall-clock continue. Le coût du routage autonome T1 n'est pas ajouté à l'historique.
- Classique fixed-root / PINN direct complet : rapport des médianes 64.85 subsonique, 41.67 supersonique (8 966 tentatives modales, y compris les non certifiées). Rapport descriptif de populations distinctes, pas speedup apparié. CT01 utilise seulement les 8 928 modes supersoniques évalués (rapport 41.69), explicitement indiqué dans sa légende. Aucun argument de supériorité end-to-end inter-régimes.

### Recomposition subsonique optionnelle (supplément seulement)

Sur les 768 couples T2 certifiés, jointure exacte configuration–test_id et vérification de la racine et du temps spectral. Addition du solve historique et de la médiane T2 pour chaque couple, avant agrégation : PINN-seeded n=576, P50 731.020 ms, moyenne 897.129 ms ; random n=192, P50 1149.841 ms, moyenne 3187.693 ms. Exclut la génération du seed et les échecs sans racine, mélange deux campagnes. Ne pas comparer à la distribution de toutes les tentatives supersoniques ni extrapoler à 24 000 tentatives. Par défaut, garder dans les données supplémentaires, pas dans la figure principale.

## Suggested captions (English)

**CT01 —** Empirical cumulative distributions of direct PINN inference and classical fixed-root reconstruction latencies. Direct inference includes routing and prediction of the eigenvalue and both modal fields on a 241-point grid. Subsonic direct and fixed-root timings use the median of seven repetitions per selected configuration–point pair. Supersonic direct timings use the same repetition protocol; classical timings are archived measurements for evaluated modes only. The samples differ and the distributions do not represent paired speedups.

**CT02 —** Empirical cumulative distributions of archived spectral root-search latencies with PINN and random initialization. All attempts, including failed searches, are retained. The root-search duration excludes initial seed generation and modal reconstruction. The supersonic CPU model is recorded; the historical subsonic CPU model is unverified. Comparisons are descriptive within each regime.

**CT03 —** Empirical cumulative distributions of the archived supersonic spectral pipeline latency and the sum of spectral and modal durations. All 6,000 attempts per initialization method are retained. No-root attempts have no modal contribution. These accumulated component timings are not continuous end-to-end wall-clock measurements; autonomous routing time is not included.

## Suggested short manuscript wording (English)

Direct inference was benchmarked on an Intel Xeon Gold 6248 CPU using one logical CPU and one thread, with preloaded models and a common grid of 241 points over $y \in [-12,12]$. The deterministic timing panels covered every active expert. We report the median of seven repetitions for each configuration–point pair. Median full inference latencies were 6.73 ms in the subsonic regime and 11.29 ms in the supersonic regime, including routing. For comparison, the median fixed-root reconstruction latency was 436 ms in the selected subsonic panel and 471 ms across the historical supersonic reconstruction attempts. These timings characterize distinct computational stages and populations, rather than paired end-to-end speedups.

PINN initialization reduced the archived mean root-search latency from 6.20 to 0.313 s in the subsonic regime and from 19.29 to 1.21 s in the supersonic regime. Failed searches were included in these statistics. In the supersonic regime, the mean accumulated spectral and modal durations were 1.69 s with PINN initialization and 19.56 s with random initialization. Median durations were 1.22 and 17.18 s, respectively. Fixed-root modal latencies were similar between initialization methods. The reduction in accumulated computation time is therefore primarily associated with the spectral search. The historical subsonic CPU identity is unverified, and the accumulated supersonic durations are not continuous wall-clock measurements.

## Claims to avoid

Do not claim an exhaustive or representative T1 or T2 subsonic timing census; a rigorous cross-regime classical acceleration under identical certification settings; a measured subsonic end-to-end pipeline latency; a paired speedup of 65× or 42×; or a training-cost-inclusive acceleration. Do not use prior FIX1 (pre-nearest) supersonic figures. Historical source and model execution provenance are retained; regeneration of these postprocessing assets requires only the supplied timing archives. Re-execution of the original benchmarks also requires the checkpoint and reference repositories and the Mac SUP_INPUTS packet.

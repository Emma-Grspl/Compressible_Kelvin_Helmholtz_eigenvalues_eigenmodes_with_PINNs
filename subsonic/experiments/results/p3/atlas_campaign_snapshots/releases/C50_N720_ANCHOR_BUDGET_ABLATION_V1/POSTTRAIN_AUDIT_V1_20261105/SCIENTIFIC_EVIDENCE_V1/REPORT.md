# C50 anchor-budget ablation — scientific evidence

Benchmark commun TEST2000 (2000 points).
Comparaison appariée : six seuils spectraux et modaux simultanés.
Ce rapport ne modifie ni les atlas, ni les fichiers TRAIN/TEST.

## Couverture

| Budget | Réussites | Couverture | Échecs |
|---:|---:|---:|---:|
| N600 | 1957/2000 | 97.850% | 43 |
| N650 | 1972/2000 | 98.600% | 28 |
| N720 | 1984/2000 | 99.200% | 16 |
| N750 | 1983/2000 | 99.150% | 17 |
| N800 | 1991/2000 | 99.550% | 9 |
| N850 | 1991/2000 | 99.550% | 9 |

## Différences appariées vs N720

| Budget | Gains | Régressions | Gain net | McNemar p exact (exploratoire) | Changement de routeur |
|---:|---:|---:|---:|---:|---:|
| N600 | 1 | 28 | -27 | 1.118e-07 | 0 |
| N650 | 1 | 13 | -12 | 0.001831 | 0 |
| N750 | 1 | 2 | -1 | 1 | 0 |
| N800 | 9 | 2 | +7 | 0.06543 | 0 |
| N850 | 8 | 1 | +7 | 0.03906 | 0 |

## Échecs résiduels

- Échecs N800 : 9 ; N850 : 9.
- Échecs communs : 8 ; union : 10.
- N850 gagne 1 point(s) par rapport à N800 et en perd 1.
- Voir `TEN_RESIDUAL_POINTS.csv` pour Mach, eta, erreurs, charts et plus proche ancre locale.

## Interprétation et limites

- N720 est le plus petit budget testé qui franchit ≥99 % de réussite.
- N800 est le plus petit budget testé atteignant la couverture maximale observée (99,55 %).
- N850 améliore les métriques continues spectrales sans augmenter la couverture binaire.
- Les p-values appariées sont **exploratoires** : TEST2000 a déjà été étudié,
  et les nouvelles ancres ont été choisies en connaissance de faiblesses antérieures.
- Une seule réalisation/seed par budget ne démontre pas la robustesse inter-seeds.
- La convergence indépendante des références et l’identité de branche doivent être
  examinées séparément pour les outliers spectrales sévères.
- Ne pas ajuster les atlas, les seuils ou choisir des ancres à partir de ce benchmark.

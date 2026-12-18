# Verdict actualisé de préparation de l'article

**Date :** 2026-12-12  
**Contexte :** après restauration des sources C1 et des 400 checkpoints variants.

## Verdict exécutif

L'article est **préparable avec réserves ciblées**. La récupération lève les deux principaux blocages de provenance : le code C1 exact est inspectable et les 450 checkpoints sont présents par SHA. Elle permet aussi de démontrer que le noyau spectral est réellement partagé, que les références TEST n'entrent pas dans la recherche subsonique, et que les 10 257 cas « non scorables » n'étaient pas des échecs numériques.

Les réserves restantes ne sont plus des soupçons sur les fichiers manquants. Elles concernent des différences scientifiques réelles — dimension spectrale, borne `c_i`, certificateur modal — et des données qui n'ont jamais été mesurées ou persistées, notamment les timings end-to-end homogènes et tous les profils directs.

## Tableau de décisions

| Domaine | Avant restauration | Nouvelles preuves | Décision actualisée | Conséquence manuscrit |
|---|---|---|---|---|
| cinq sources C1 | non démontré | 5/5 SHA exacts | **VALIDÉ** | décrire l'implémentation réelle |
| cœur Riccati/DOP853 | partiel | cœur byte-identique | **VALIDÉ** | revendiquer un noyau commun |
| résidu complexe/TRF/fallbacks | partiel | code exécuté inspecté | **VALIDÉ AVEC RÉSERVES** | préciser 1D contre 2D |
| absence de labels TEST dans la racine subsonique | déclaratif | schéma d'entrée et code | **VALIDÉ** | affirmation autorisée |
| reconstruction fixed-root | partiel | code nominal/strict récupéré | **VALIDÉ AVEC RÉSERVES** | même cœur, checks C1 spécifiques |
| parité complète des certificateurs | non démontré | huit checks inspectables mais distincts de S8 | **NON DÉMONTRÉ** | ne pas écrire « identiques » |
| 10 257 cas | ambigu | code closeout + rescoring 10 257 | **VALIDÉ** | support de référence, pas échec numérique |
| 450 checkpoints | 400 manquants localement | 450/450 hashes/configs/reçus | **VALIDÉ** | réserve de poids levée |
| résultats nearest-anchor | audit précédent erroné | pointwise + route recomposée | **VALIDÉ** | 5 602 direct, 5 847 seeded |
| résultats FIX1 historiques | risquaient d'être écrasés | releases séparées | **VALIDÉ** | conserver 5 659/5 854 comme historiques |
| route nearest-anchor autonome | précédemment niée | 2 000/2 000 recomposées | **VALIDÉ AVEC RÉSERVES** | autonome à l'exécution, développement sur REF2000 |
| random séquentiel commun | incohérent | post-traitement V2 numérique | **VALIDÉ AVEC RÉSERVES** | six ordres corrélés ; coût spectral seul |
| timings inter-régimes | non démontré | aucune nouvelle mesure | **NON DÉMONTRÉ** | aucun speedup end-to-end |
| replay autonome complet | incomplet | poids+sources restaurés, imports/env à réassembler | **VALIDÉ AVEC RÉSERVES** | audit complet, replay à documenter |

## Réserves levées

1. Les sources `kh_sub_shooting_1d.py`, `kh_sub_modal_fixedroot_v1_1.py`, `closeout.py`, `witness.py`, `discover_direct.py` ne sont plus manquantes.
2. DOP853, le résidu `[Delta kappa,Delta q]`, TRF, `jac='3-point'`, les cinq fallbacks et l'arrêt au premier succès sont vérifiés dans le code exécuté.
3. La séparation entre racine, reconstruction et score TEST est prouvée côté subsonique.
4. Les 400 checkpoints variants ne sont plus externes ; avec les 50 canoniques, 450/450 sont vérifiés.
5. La nature et le traitement final des 10 257 cas sont établis sans modification historique.
6. La règle nearest-anchor et les 2 000 décisions enregistrées sont reproduites sans labels TEST dans la décision.

## Réserves maintenues

### Clarification documentaire suffisante

- Les solveurs partagent un cœur, mais le subsonique impose `c_r=0`, optimise une dimension et utilise `c_i,max=1`.
- Les huit checks C1 ne sont pas S8 ; les seuils scientifiques finaux peuvent être harmonisés sans prétendre une identité de certificateur.
- Les 890 références prolongées sont dérivées à valeur propre figée.
- La route nearest-anchor est autonome à l'exécution, mais l'atlas et la règle ont une histoire de développement impliquant REF2000.
- Les populations TEST et architectures inter-régimes ne sont pas communes.

### Nouvelle expérience nécessaire pour une revendication plus forte

- un benchmark de timing end-to-end sur même matériel, mêmes phases et mêmes exclusions serait requis pour un speedup inter-régimes ;
- une évaluation hors FIX1 serait requise pour revendiquer la généralisation vierge du routeur supersonique ;
- une réévaluation intégrale avec un certificateur strictement identique serait requise pour revendiquer la parité complète des certificateurs ;
- persister ou régénérer les 18 000 profils directs serait requis pour un audit local autonome des champs, bien que leurs métriques communes aient déjà été reproduites sans changement.

## Affirmations autorisées

- « Les campagnes utilisent un même cœur Riccati/DOP853/TRF et des fallbacks communs, avec une adaptation subsonique 1D à `c_r=0`. »
- « Les références TEST ne participent pas à la recherche de racine ni à la reconstruction fixed-root. »
- « Les résultats canoniques supersoniques nearest-anchor sont 5 602/6 000 en direct et 5 847/6 000 en PINN-seeded shooting. »
- « Les anciens totaux 5 659 et 5 854 appartiennent à la release FIX1 à routage historique. »
- « Les 10 257 cas initialement non scorables étaient limités par le support des références ; ils ont tous été rescored sans changement après extension fixed-root. »

## Affirmations à éviter

- « Les deux solveurs sont identiques en tout point. »
- « Les huit checks C1 sont le certificateur S8. »
- « Les 10 257 cas sont des échecs de shooting. »
- « FIX1 est un holdout entièrement vierge pour le développement du routeur. »
- « Les timings démontrent un speedup end-to-end inter-régimes. »
- « Les six permutations random sont six expériences indépendantes. »

## Références de phase 2

- `P4_C1_SOURCE_VERIFICATION.md` ;
- `P4_NUMERICAL_CERTIFICATION_AUDIT.md` ;
- `P4_NONSCORABLE_CASES_AUDIT.md` ;
- `P4_CHECKPOINT_PROVENANCE_AUDIT.md` ;
- `CROSS_REGIME_BENCHMARK_RECONCILIATION.md`.

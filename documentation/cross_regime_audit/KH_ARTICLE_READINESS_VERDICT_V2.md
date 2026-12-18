# Verdict de préparation de l'article — V2

**Date :** 2026-12-12

## Verdict exécutif

L'article commun est **prêt pour la rédaction avec réserves scientifiques explicites**. Les deux blocages archivistiques majeurs de V1 sont levés : le code C1 exact et les 450 checkpoints sont disponibles. La release supersonique canonique nearest-anchor est identifiée et vérifiée.

## Décisions

| Sujet | Verdict | Action éditoriale |
|---|---|---|
| modèle réduit commun | **VALIDÉ AVEC RÉSERVES** | même ODE ; ne pas inventer la nondimensionnalisation primitive |
| noyau spectral DOP853/Riccati/TRF | **VALIDÉ** | décrire le cœur commun |
| adaptation subsonique | **VALIDÉ AVEC RÉSERVES** | `c_r=0`, optimisation 1D, `c_i,max=1` |
| certificateurs | **NON DÉMONTRÉS IDENTIQUES** | distinguer racine, C1 modal et score S5/S8 |
| sources et checkpoints | **VALIDÉ** | aucun nouvel entraînement requis |
| nearest-anchor | **VALIDÉ AVEC RÉSERVES** | décision autonome ; histoire de développement REF2000 |
| résultats directs supersoniques | **VALIDÉ** | citer 5 602/6 000 pour la release canonique |
| shooting supersonique | **VALIDÉ** | citer 5 847/6 000 et 3 079/6 000 |
| résultats FIX1 historiques | **VALIDÉ** | conserver 5 659 et 5 854 avec leur nom de release |
| 10 257 cas | **VALIDÉ** | support de référence initial, pas échec de shooting |
| random séquentiel | **VALIDÉ AVEC RÉSERVES** | post-traitement corrélé ; temps spectral uniquement |
| timing end-to-end inter-régimes | **NON DÉMONTRÉ** | exclure tout speedup commun |

## Affirmations sûres

- Les régimes utilisent le même cœur Riccati et les mêmes choix DOP853/TRF/fallbacks, avec une adaptation subsonique 1D.
- Les labels TEST sont absents de la sélection de racine et de la reconstruction fixed-root.
- Le routeur nearest-anchor utilise des ancres TRAIN et reproduit les 2 000 décisions enregistrées.
- La release nearest-anchor obtient 5 602 succès directs et 5 847 succès PINN-seeded sur 6 000 ; le random reste à 3 079.
- Les 10 257 cas initialement non scorables ont été rescored sans changement après extension fixed-root de 890 références.

## Affirmations exclues

- que seul le nombre de Mach change entre les campagnes ;
- que les solveurs ou certificateurs sont identiques en tout point ;
- que FIX1 est vierge de toute influence de développement ;
- que 10 257 shootings ont échoué ;
- que six permutations random constituent six répétitions indépendantes ;
- qu'un speedup end-to-end inter-régimes est mesuré.

## Ce qui demanderait une nouvelle expérience

1. un benchmark de timing homogène pour un speedup inter-régimes ;
2. une population hors FIX1 pour une revendication forte de généralisation du routeur ;
3. une réévaluation intégrale sous un certificateur strictement unique pour une parité totale ;
4. une nouvelle inférence des profils directs uniquement si leur persistance brute devient indispensable.

Les clarifications de rédaction suffisent pour toutes les autres réserves. Voir le verdict détaillé post-restauration : `documentation/cross_regime_audit/PHASE_2_PROVENANCE/UPDATED_ARTICLE_READINESS_VERDICT.md`.

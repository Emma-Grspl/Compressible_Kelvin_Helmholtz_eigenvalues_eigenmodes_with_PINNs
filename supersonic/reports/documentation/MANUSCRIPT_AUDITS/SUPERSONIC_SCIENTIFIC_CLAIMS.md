# Registre des affirmations scientifiques supersoniques

Ce registre sépare ce que les artefacts permettent d’écrire, ce qui exige une formulation prudente et ce qui n’est pas justifié. Il ne constitue pas le manuscrit.

## Affirmations défendables

1. **Architecture.** L’atlas final contient 17 modèles locaux; chacun associe un réseau spectral et deux sous-réseaux modaux combinés par un gate interne. Seize utilisent `(kappa,q,log|p/p(0)|)` et PINN_02 prédit directement pression et dérivée. Sources : `06_MANIFESTS/MODEL_REGISTRY.csv`, `kh_supersonic_global_kappa_q_logamp.py`, `kh_direct_model_v1.py`.
2. **Supervision.** Les spectres et modes supervisés proviennent des mêmes coordonnées classiques complètes : 246 coordonnées uniques, 358 allocations locales, 128 échantillons spatiaux par mode dans `|y|<=40`. Sources : registre, `n160_modal_loader.py`, `kh_direct_training_v1.py`.
3. **Séparation entraînement/FIX1.** Aucune des 2 000 coordonnées FIX1 n’est identique aux 246 coordonnées d’entraînement. Source : manifestes de référence. Cette séparation de coordonnées n’efface pas la consultation de REF2000 pendant le développement.
4. **Précision directe REFERENCE.** Sur FIX1 : S5 1 929/2 000, S8 1 995/2 000, conjoint 1 924/2 000. Source : `04_RESULTS/REFERENCE/POINTWISE_FIX1_2000.csv`.
5. **Robustesse observée.** Deux réentraînements à protocole fixé donnent 1 858 et 1 877 succès conjoints; 1 791 cibles réussissent dans les trois atlas, 51 échouent dans les trois et 158 changent de statut. Source : `POINTWISE_SEED_COMPARISON_2000.csv`.
6. **Précision modale.** L’erreur relative moyenne de pression est 0.01386/0.01391/0.01266 pour les trois atlas; l’overlap de pression moyen dépasse 0.99985. Source : trois fichiers pointwise.
7. **Shooting single-start.** À réglages classiques identiques, l’initialisation PINN produit 5 854/6 000 succès conjoints et l’initialisation aléatoire 3 079/6 000. Les références FIX1 ne sélectionnent pas les racines. Source : `07_SHOOTING_BENCHMARK/MODAL_RESULTS_FIX1_V1/full/ALL_POINTWISE.csv`.
8. **Rôle du mode neural dans le shooting.** Seule la prédiction spectrale initialise le shooting; les champs modaux neuronaux ne sont pas utilisés par le solveur. Sources : runner et pipeline de shooting épinglés.
9. **Multi-start.** Trois starts aléatoires rétrospectifs atteignent 1 714–1 715/2 000 selon l’ordre, contre 1 944–1 958/2 000 pour le PINN-seeded single-start. Source : `FINAL_ANALYSIS_V1/RANDOM_MULTISTART_SUMMARY.csv`.
10. **Coût CPU mesuré.** Les moyennes warm CPU sont 0.01136 s direct, 1.707 s PINN-seeded shooting et 19.557 s random shooting. Sources : `DIRECT_TIMING_V1/REPORT.json`, pointwise shooting.
11. **Certification.** Les 38 reconstructions non certifiées ne sont pas comptées comme S8 ou succès conjoints. Source : rapport modal et colonne `modal_status`.
12. **Support scientifique.** FIX1 décrit exclusivement les coordonnées instables classiques stockées; il ne définit pas une frontière globale de stabilité. Source : manifeste FIX1 et audit F01.

## Interprétations prudentes

1. **« La difficulté est localisée. »** Soutenu par les faibles taux de PINN_01/02/04 et les échecs persistants, mais les experts ont des domaines et dénominateurs différents.
2. **« Les prédictions sont sensibles à l’entraînement. »** Soutenu par 158 changements de statut et la dispersion 2345–3456. Ne pas convertir deux seeds en intervalle d’incertitude populationnel.
3. **« Le PINN fournit une initialisation classique efficace. »** Soutenu par 97.57% contre 51.32% de succès single-start face aux initialisations aléatoires, avec le même solveur. Par rapport au direct, le shooting PINN-seeded ajoute respectivement +20, +94 et +81 succès conjoints sur REFERENCE, SEED_2345 et SEED_3456, soit +195 au total. Restreindre l’affirmation au protocole et au support FIX1.
4. **« Le raffinement classique augmente l’exactitude conditionnelle. »** Vrai sur les solutions convergées/certifiées. Dans le protocole single-start archivé, il augmente aussi la couverture conjointe pour chacun des trois atlas (5 854/6 000 contre 5 659/6 000 au total); ne pas généraliser ce gain au-delà du support FIX1 et des réglages figés.
5. **« La multiplicité des bassins de convergence est plausible. »** Les variations entre starts la soutiennent; le benchmark ne cartographie pas exhaustivement les racines et ne prouve pas leur nombre physique.
6. **« La représentation directe améliore la qualité modale de PINN_02. »** Elle donne 32/32 S8, mais `P02_SPEC` et le direct ont le même 13/32 conjoint sur FIX1. Le bénéfice causal global n’est pas établi.
7. **« La modification spectrale de PINN_04 est bénéfique. »** La variante ciblée combine un poids porté à 200 et une renormalisation pointwise bornée des erreurs spectrales; elle améliore le résultat de +1/27, avec deux récupérations et une régression. La portée doit rester locale et l’effet propre de chacun des deux changements n’est pas établi.
8. **« Les faibles taux de croissance compliquent certains critères relatifs. »** Plausible à cause des planchers 0.05 et de la supervision logarithmique; les résultats ne montrent pas qu’ils causent tous les échecs.
9. **« Le routeur est déterministe. »** Exact pour le benchmark final, mais il s’agit d’une table pointwise sélectionnée sur REF2000, pas d’une règle hors-échantillon démontrée.

## Affirmations non justifiées ou à éviter

1. L’atlas final est une mixture of experts à routage doux entre 17 experts.
2. La transformation `eta` du subsonique est utilisée dans le spectre supersonique.
3. Le routeur choisit automatiquement l’expert le plus proche ou le meilleur selon une métrique générale au moment de l’inférence.
4. FIX1 est un holdout vierge ou un jeu de validation jamais consulté.
5. Les trois atlas sont des réalisations IID ou suffisent à estimer une incertitude statistique générale.
6. Le shooting PINN-seeded utilise la forme modale prédite par le PINN.
7. Le shooting sélectionne la racine la plus proche de FIX1.
8. Une racine convergée est nécessairement une solution S5/S8 ou physiquement correcte.
9. Les 38 reconstructions non certifiées sont des modes physiquement faux.
10. Une erreur relative L2 de la dérivée a été mesurée pour les modes directs. Seul l’overlap de dérivée est archivé.
11. Les échecs se trouvent sur une frontière de stabilité ou démontrent cette frontière.
12. Les difficultés sont causées par un manque d’ancres, une architecture insuffisante ou une physique particulière sans comparaison contrôlée.
13. L’augmentation de largeur améliore généralement les résultats; le contrôle PINN_05 ne montre aucun gain.
14. Les six permutations multi-start sont six expériences indépendantes.
15. La branche calculée est globalement identique à une branche particulière de Blumen.
16. Les schedules historiques exacts de PINN_02 et PINN_16 REFERENCE sont connus; ils ne sont pas entièrement récupérés.
17. `ci_max=0.25` signifie `c_i<=0.25` exactement; la transformation donne une asymptote `0.250001` avec le plancher.
18. Les temps directs incluent chargement des checkpoints, recherche du routeur et scoring référence; ces opérations sont exclues ou préassignées.

## Formulations recommandées

- « Sur les 2 000 coordonnées FIX1 consultées pendant le développement… »
- « Deux réentraînements supplémentaires à protocole fixé montrent… »
- « Dans le benchmark single-start et avec des réglages classiques communs… »
- « La reconstruction modale n’a pas satisfait le contrôle numérique strict » pour les 38 cas.
- « Les régions non échantillonnées ne sont pas interprétées comme stables. »
- « L’identité globale de la branche avec la classification de Blumen n’est pas établie. »

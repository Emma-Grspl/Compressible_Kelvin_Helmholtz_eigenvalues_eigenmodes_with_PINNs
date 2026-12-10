# C50/N720 baseline v2 — livraison pour revue

Cette version dérive des fichiers réels de v1, intégralement préservés. Elle ne constitue pas une autorisation d’entraînement : le préflight reste bloquant jusqu’à la complétude/acceptation des références et la revue de release.

- 50 configurations, 720 ancres TRAIN uniques, 864 affectations locales, 10 à 52 ancres par expert.
- Seuls quatre budgets changent : PRIMARY et JOINT de N3_LOW/N3_HIGH passent à 30 000, décision nouvelle par analogie NEUTRAL3_LOWM. Aucun autre hyperparamètre ne change.
- Adaptation du véritable schéma producteur, sans recalcul, ajout de point, changement de coordonnées ni écrasement. Les statuts scientifiques originaux sont conservés; une décision externe par ID et hash est obligatoire.
- TRAIN et TEST utilisent leurs dossiers Jean Zay existants. Les programmes TEST restent séparés, après gel de l’atlas.
- Filiation récursive des trois étapes, créations exclusives et nouveau lock de code/configuration.

Lire [les différences v1→v2](reports/V1_TO_V2_DIFF.md), [la procédure Jean Zay](reports/TRAINING_GUIDE.md), [le contrat des références](reports/LABEL_ACCEPTANCE_CONTRACT.md), [le protocole final](reports/VALIDATION_PLAN.md) et [les blocages](reports/REPRODUCIBILITY_AND_BLOCKERS.md).

Les contrôles locaux portent sur la géométrie, les configurations, l’intégrité, les garde-fous et des fixtures sérialisées par les fonctions du producteur fourni. Aucun pilote réel n’était disponible. PyTorch n’est pas installé localement : les tests tensoriels sont ignorés. Aucun entraînement, pas d’optimiseur, calcul classique, lecture TEST ou soumission Slurm n’a été exécuté.

`provenance/version_history/v1/` conserve les anciens rapports/contrôles et configurations comme archives, non comme état courant v2. `provenance/producer/` contient le code producteur en texte inerte. Le lock de livraison doit être conservé puis renouvelé explicitement après la revue et le renseignement des preuves, avant une campagne. Les scripts refusent d’écraser un lock ou des résultats existants.

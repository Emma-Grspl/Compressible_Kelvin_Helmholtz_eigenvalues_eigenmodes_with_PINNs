# Blocages v2 et limites de certification

La livraison est **BLOCKED_PENDING_INDEPENDENT_REVIEW**. Les quatre budgets N3 ne sont plus bloquants : ils sont une décision nouvelle de 30 000 epochs par phase PRIMARY/JOINT, pas une découverte historique.

Blocages encore ouverts :

1. Aucun résultat JSON/NPZ réel du producteur ni les cinq pilotes n’est disponible localement. Le nombre de références présentes, manquantes ou acceptables sur Jean Zay est inconnu. L’adaptateur doit être exécuté sur ces octets réels; son bilan identifiera chaque ID absent, invalide ou à accepter. Les cinq fixtures locales ne sont pas des résultats classiques.
2. Les 720 références TRAIN doivent être complètes, vérifiées et explicitement acceptées. Les statuts PROVISIONAL_NUMERIC_AGREEMENT_MODAL_AUDIT_REQUIRED et REQUIRES_SPECTRAL_REVIEW restent inchangés. Aucun manifeste d’acceptation réel, snapshot sélectionné, SHA de labels ou SHA FREEZE_STATUS n’est renseigné.
3. La convention modale doit être acceptée scientifiquement. Le code producteur fourni lie q et les champs à ci_modal_solver; la livraison conserve cette valeur et ci_robust_shooting séparément. L’intégrité et la finitude ne prouvent pas la validité physique. Le garde-fou ci>0 de v1 reste inchangé; un résultat nul ne sera pas admis automatiquement.
4. La politique d’adoption des défauts historiques des parsers primaires reste à accepter. Une valeur dans un parser ne certifie pas tous les arguments effectivement exécutés historiquement.
5. PyTorch est absent de l’environnement local : les deux tests tensoriels sont ignorés. La revue externe v1 rapportée par l’utilisateur (15 tests et pas synthétiques sur cinq experts) n’est pas une exécution v2 et son rapport/environnement n’a pas été fourni. Exécuter les tests v2 avec PyTorch et figer les versions réelles avant release.
6. Compte, partition et module Slurm historiques doivent être vérifiés sur Jean Zay; aucune disponibilité actuelle n’est certifiée ici.
7. La revue indépendante v2, l’état RELEASED et le nouveau gel après renseignement des preuves restent nécessaires avant toute création de campagne.

L’évaluation finale exige séparément 2 000 références TEST acceptées, après gel de l’atlas. Cette exigence n’autorise aucune lecture TEST pendant l’entraînement, la sélection ou la revue des hyperparamètres.

Les snapshots historiques ne certifient pas toutes les révisions réellement exécutées ni les généalogies des anciens poids. Aucun ancien checkpoint n’est importé. La nouvelle filiation vérifie récursivement PRIMARY→PREFIT→JOINT et les hashes de campagne/config/source; les tests locaux utilisent des reçus synthétiques, pas des checkpoints PyTorch réels. Aucune équivalence de trajectoire, convergence ou performance N720 n’est revendiquée. Aucun paramètre de remplacement n’est proposé.

Voir `audits/LOCAL_CHECKS.json`, `UNIT_TESTS.txt`, `PREFLIGHT_LOCAL.json`, `REFERENCE_AVAILABILITY.json` et `V1_PRESERVATION.json` pour les contrôles réellement exécutés.

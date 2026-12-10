# Codex — Construire la baseline subsonique C50/N720 en local

## Contexte, entrées et périmètre

Dossier local de travail : `~/Downloads/KH_C50_N340_CODEX/`.
La reconstruction documentaire complète est dans `C50_N340_HISTORICAL_ATLAS_RECONSTRUCTION/` (50 rapports individuels, matrice des experts, scripts copiés, preuves). Lire en premier `reports/GLOBAL_TRAINING_PROTOCOL.md`, `reports/EXPERT_PROTOCOL_COMPARISON.tsv`, `reports/TRAINING_DIVERGENCES.md`, les 50 `experts/*/PROTOCOL_REPORT.md`, et les vrais scripts retrouvés. `KH_C50_N340_FROM_SCRATCH_v1` est un contre-exemple non validé, **pas** un protocole à copier.

Une pièce jointe `C50_N720_BASELINE_HANDOFF_v1.zip` contient l'audit indépendant des **720 coordonnées fixes** et des 50 domaines (`verified_audit/CHART_TRAIN_ANCHOR_AUDIT_50.tsv`, `verified_audit/AUDIT_SUMMARY.json`, `audit_anchors_readonly.py`). Réutiliser cet audit en gardant les empreintes et le contrôle géométrique.

Sources sur Jean Zay (sous `$WORK=/lustre/fswork/projects/rech/fdb/usv13rn`) :

- `$WORK/KH_C50_N720_DATASETS_v1/TRAIN/ANCHORS_720_SPECTRAL_MODAL_COORDINATES.csv`
- `$WORK/KH_C50_N720_DATASETS_v1/TRAIN/classical/TRAIN_720/` : résultats classiques d'entraînement en cours, un JSON et un NPZ par ancre quand disponibles.
- `$WORK/KH_C50_N720_DATASETS_v1/TEST/TEST_2000_SEALED_COORDINATES.csv`
- `$WORK/KH_C50_N720_DATASETS_v1/TEST/classical/SEALED_TEST_2000/` : références de test, en cours, **interdites au training, prétraining, préfit et sélection des hyperparamètres ou checkpoints**.
- `$WORK/KH_C50_N720_COORDINATES_FROZEN_v1/FREEZE_STATUS.json` : preuve de gel.

Ces chemins sont les chemins attendus d'après la commande de calcul classique soumise. Vérifier leur existence/réalisation effective avant de considérer les données prêtes. Les cinq références pilotes initiales sont à `TRAIN/classical/PILOT_5_UNVALIDATED_v1/` et ne sont **pas** des étiquettes validées.

## Mission maintenant : créer réellement un dossier de baseline local

Créer **un seul nouveau dossier** `C50_N720_BASELINE_v1/` dans `~/Downloads/KH_C50_N340_CODEX/`, sans modifier ni écraser les sources historiques, les audits Codex ni les données Jean Zay. Fournir des scripts Python et des fichiers de configuration réels, pas seulement des README, capables de lancer l'entraînement des 50 charts *une fois les 720 labels classiques disponibles et acceptés*. Ne lancer ni entraînement, ni `sbatch`, ni solveur classique à ce stade.

### Méthode pour les 50 experts

- Construire les 50 configs à partir des **preuves historiques propres à chaque expert** : domaines, `pq_legacy` / `pq_etaaware` / `pQscaled`, capacités, loss physiques, BC, collocation, optimizer, LR, scheduler, seed, budget, stage de checkpoints, etc. Tracer chaque valeur au fichier source exact. Ne pas inventer de valeur lorsqu'une source manque : signaler `UNKNOWN/BLOCKER` dans une matrice d'incertitude.
- Pour les **50**, y compris `N3_LOW` et `N3_HIGH`, suivre la **méthodologie des 48 experts standard** : entraîner d'abord un champ primaire à partir de poids aléatoires; puis reprendre **les poids produits par le primaire de cette nouvelle campagne seulement**, créer un réseau `ci` neuf, réaliser son préfit selon la procédure historique, puis entraîner conjointement champs et ci. Ne pas utiliser le protocole spécial N3 FINAL (champ figé, supervision Gamma, reprise historique des deux branches).
- Les poids historiques `.pt/.pth/.ckpt` sont des pièces de traçabilité seulement; ne **jamais** les charger pour initialiser la baseline. Les reprises depuis un checkpoint d'une étape antérieure de *la même baseline*, avec audit SHA et bonne provenance, sont autorisées.
- Reprendre autant que possible le trainer des 48 stages conjoints avec ses paramètres *effectivement enregistrés* (notamment leur `w_ci=1000`, préfit `ci` 3000 pour les phases concernées, pas de nouveau terme Gamma); conserver les particularités locales confirmées. Les budgets/architectures exacts par expert viennent des 50 rapports, pas de cette description.
- Pour la phase primaire, vérifier le vrai mécanisme de supervision historique et le restreindre aux **720 coordonnées TRAIN**. Si le trainer historique a besoin de valeurs classiques à une coordonnée extérieure à N720, refuser l'exécution et documenter le point de blocage. Les points de collocation PDE non supervisés classiquement sont permis et doivent être comptabilisés séparément.

### Données et contrôles bloquants

1. Les **720 coordonnées TRAIN fixes** sont le **seul** ensemble permis de supervision classique, à la fois pour `ci` et pour les modes, dans **toutes les étapes**. Les fichiers modaux NPZ des 720 ancres sont les labels modaux, pas une raison d'ajouter de nouvelles coordonnées. Pas d'IDW ou d'échantillonnage d'une banque historique contenant des cibles extérieures aux 720 points; si l'interpolation fait partie du protocole, ses entrées classiques doivent provenir uniquement de N720.
2. Chaque expert se voit attribuer automatiquement l'ensemble des ancres TRAIN dont `(Mach, eta)` appartient à son rectangle historique, **sans créer de points supplémentaires**. Les recouvrements autorisent la réutilisation d'un ID, et ne changent pas N720 global. Calcul déjà vérifié : **50/50 ont au moins 10 ancres**, maximum 52, 864 occurrences locales au total pour 720 coordonnées uniques. Il faut néanmoins relancer l'audit contre les CSV effectivement gelés sur Jean Zay.
3. Les 2000 TEST n'ont aucune intersection exacte avec TRAIN. Ils ne doivent être chargés **que par un programme d'évaluation finale séparé**, jamais par les trainers, dataloaders, scheduler de sélection, ou outils d'optimisation/ajustement. Un test automatique inspecte les sources de données et échoue si TRAIN pointe vers TEST.
4. Vérifier pour chaque ID TRAIN que `ci` et son mode sont présents, correctement associés (ID, Mach, eta, alpha, hash et conventions) et qu'ils portent un état scientifique autorisé. Aucun point de remplacement, aucune ajout de pseudo-étiquette. Si 720/720 ne sont pas prêts, **bloquer la soumission** avec diagnostic précis; ne pas inventer les labels.
5. Vérifier l'intégrité et l'immuabilité : SHA256 des coordonnées et configurations, liste des dépendances, provenance trainer et config, interdiction d'écrasement des runs. Consigner `per_expert_training_anchor_ids.tsv` et une matrice des 50 configurations.
6. Pour les ablations futures (non à coder aujourd'hui), figer ce protocole avant toute variation. Les ablations devront changer **uniquement** le nombre/la sélection des ancres ou **uniquement** les charts, avec une règle préétablie pour les fusions et une vérification automatique des autres invariants.

### Livrable local attendu

`C50_N720_BASELINE_v1/` avec au minimum :

- `README.md` avec carte des étapes `random PRIMARY -> new ci PREFIT -> JOINT`, sans N3 spécial, statut de préparation et limites.
- `source/` : copies versionnées des vrais trainers/architectures/utils et des modifications minimales prouvées nécessaires à l'absence de checkpoint historique et à la restriction stricte N720; pas de modification des originaux.
- `configs/experts/` : **50 configurations explicites**, plus un manifeste indexé `0..49`, chaque paramètre portant sa provenance.
- `configs/global/` : chemins de référence TRAIN (et jamais TEST pour training), budget global 720, file hashes attendus, seeds, contrat de méthodologie.
- `data/` : *inventaire et/ou copie vérifiée* des 720 coordonnées et des 50 domaines; **pas de labels de TEST**.
- `scripts/` : `preflight.py`, attribution d'ancres, primary/prefit/joint launchers, `validate_checkpoint.py`, script de synthèse des 50 experts; copies indépendantes qui n'écrasent jamais les originaux.
- `slurm/` : fichiers `.slurm` prévus pour Jean Zay, prêts **mais non soumis**, avec `--account`/partition vérifiés, isolant primaire puis conjoint, noms et logs clairs, garanties de non-écrasement.
- `audits/` : audit 50/50 avec liste des anchor IDs par chart, table des différences historiques et décisions pour N3, contrôle des labels et traçabilité des SHA.
- `reports/REPRODUCIBILITY_AND_BLOCKERS.md` : obstacles documentés et code effectivement compilable/testé en CPU, sans prétendre convergence ou validation 98%.
- `reports/VALIDATION_PLAN.md` : comment contrôler `ci` **et** modes hors ancres et réserver TEST à l'évaluation finale; aucune exécution maintenant.

### Validation à réaliser sur le Mac, sans entraînement

- Compiler/importer les scripts si dépendances locales disponibles; sinon `py_compile` et tests unitaires synthétiques sans PyTorch GPU.
- Tester le mapping chart->anchor et l'interdiction d'ancres non autorisées, incluant les 50 experts et N3.
- Vérifier qu'aucun script n'utilise un checkpoint du gel historique comme poids d'initialisation et qu'aucun chemin TEST ne figure dans les loaders d'entraînement.
- Vérifier qu'un dossier de résultat existant bloque l'exécution plutôt que d'être supprimé.
- Fournir le bilan clair `READY / BLOCKED` et un ZIP du dossier baseline (`C50_N720_BASELINE_v1.zip`) **à déposer dans ce chat** pour une revue indépendante. Ce ZIP ne doit pas contenir de checkpoints ni de résultats TEST confidentiels.

**Ne pas lancer d'entraînement. Ne pas improviser `w_gamma` ou les autres poids. Ne pas déclarer baseline prête tant que les labels TRAIN et les obstacles de traçabilité n'ont pas été contrôlés.**

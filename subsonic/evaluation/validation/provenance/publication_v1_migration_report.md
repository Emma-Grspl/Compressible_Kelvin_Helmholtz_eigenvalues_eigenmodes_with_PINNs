
# Rapport de migration

## Résultat

Le dépôt de publication a été construit par copie allowlistée et vérifiée. Le dépôt source n'a été ni déplacé, ni renommé, ni modifié. 13,283 fichiers scientifiques issus du dépôt source ont été copiés, pour 371,455,699 octets. Avec les manifests et documents générés, le dépôt final contient **13,294 fichiers pour 382,090,119 octets (364.39 MiB)**.

## Campagnes retenues

- P0 : référence classique subsonique et contrôles numériques légers.
- P1 : M=0.5, alpha=0.5, physics-only, cinq seeds.
- P2 : sweep alpha physics-only/hybride, cinq seeds, quatre ancres.
- P3 : 18 atlas C50; budgets réellement évalués : 600, 650, 660, 670, 680, 690, 700, 710, 720, 750, 800, 850.
- P4 : 30 configurations exhaustives (18 directes, 9 PINN-seeded shooting, 3 random-seeded shooting), plus audits et rescoring modal pré/post.

## Réduction et exclusions

Les anciens atlas N340/C49, anciennes figures, anciens builders non certifiés C50, logs historiques, caches, checkpoints et tableaux binaires ont été exclus. Les copies répétées des références TEST2000/TRAIN sous `sealed_references`, `adapted_references` et les banques `classical` n'ont pas été recopiées : leurs chemins et besoins sont représentés par les manifests de campagne et `REMOTE_HPC_ASSETS.csv`. Aucune déduplication n'a modifié un snapshot source.

## Intégrité

`SOURCE_TO_TARGET_PATHS.csv` enregistre chaque chemin historique et sa destination. `SHA256_VERIFICATION.csv` prouve l'identité de chaque copie et l'absence de hardlink. Les scripts et résultats copiés sont donc byte-identical aux originaux.

## Dépendances manquantes

Les sources P1/P2 exactes absentes, les helpers P1, les membres légers manquants du package P3 et l'absence de lock d'environnement sont détaillés dans `MISSING_DEPENDENCIES.csv`. Les homonymes à SHA divergents ne sont pas utilisés comme substituts. Les poids, checkpoints et références binaires nécessaires sont listés dans `REMOTE_HPC_ASSETS.csv` et restent sur Jean Zay.

## Avant les nouvelles figures

1. Restaurer et valider les dépendances légères bloquantes.
2. Produire un lock d'environnement reconstruit (Python/PyTorch/NumPy/pandas/SciPy/Matplotlib/CUDA).
3. Vérifier les URI et SHA des poids/références HPC nécessaires à chaque panneau.
4. Écrire un manifest de figures entièrement nouveau pour les campagnes C50.
5. Développer les builders dans `scripts/future_figures/` sans modifier les snapshots.
6. Recalculer d'abord les tables locales et une inférence canari; distinguer pré/post correction et GPU/CPU.
7. Générer ensuite seulement les nouveaux assets.

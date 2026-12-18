# Baseline subsonique C50/N720 — paquet de revue v1

**Statut : BLOCKED pour soumission. Le code et les 50 configurations sont livrés pour revue; aucun entraînement n’a été lancé.** La géométrie est vérifiée : 720 ancres uniques, 864 occurrences locales, 10 à 52 par expert. Les quatre budgets standard N3 manquants restent `null`; aucun nombre de remplacement n’est proposé.

La chaîne implémentée pour les **50 experts** est :

```text
poids aléatoires PRIMARY + ci IDW fixe sur TRAIN local
          ↓ reprise du seul champ produit par cette campagne
nouveau CiAtlasNet → PREFIT ci (3 000 pas)
          ↓ conservation du champ, du ci et du RNG issus du PREFIT
JOINT champ + ci → meilleur checkpoint selon la loss TRAIN
          ↓
50 checkpoints figés → atlas → évaluation finale séparée
```

La méthode standard historique n’a **pas de supervision modale classique dans la loss**. Les modes sont appris par les résidus physiques, BC et symétries; les labels modaux N720 sont exigés et utilisés pour les diagnostics après entraînement. Aucun Gamma n’est ajouté. Les cibles ci du primaire, de son IDW et du préfit/joint proviennent exclusivement des mêmes 720 coordonnées, restreintes au domaine de l’expert. L’interpolation ne consulte aucune banque ancienne. Les collocations PDE sont non supervisées et comptées séparément.

## Contenu

- `configs/experts/` : 50 JSON explicites, provenance par paramètre; `configs/INDEX.tsv` fixe l’ordre 0–49.
- `source/originals/` : copies historiques inchangées, réservées à la revue. **Ne pas lancer leurs main** : ils savent encore appeler les solveurs historiques.
- `source/runtime/` : fonctions/classes extraites textuellement, sans main, imports de solveurs ou génération d’ancres.
- `scripts/` : préflight, primaire, préfit, joint, validation de checkpoints, diagnostics TRAIN, assemblage et évaluation finale.
- `slurm/` : trois arrays de 50 experts, aucun soumis. La soumission documentée passe par le wrapper bloquant.
- `audits/` et `provenance/` : contrôles, 50 rapports historiques lus, paramètres sourcés, incertitudes, empreintes et tests.

Lire [la procédure complète](reports/TRAINING_GUIDE.md), [les différences historiques](reports/HISTORICAL_DIFFERENCES.md), [les blocages](reports/REPRODUCIBILITY_AND_BLOCKERS.md), [le contrat de labels](reports/LABEL_ACCEPTANCE_CONTRACT.md) et [le plan de validation](reports/VALIDATION_PLAN.md).

## Commandes locales sans entraînement

Depuis ce dossier, avec Python 3.10+ :

```bash
python scripts/preflight.py --geometry-only
python -m unittest discover -s tests -v
python scripts/preflight.py
```

La dernière commande doit actuellement rendre `BLOCKED`, code retour 2. Elle ne télécharge, ne calcule et ne remplace aucun label. Les tests tensoriels sont ignorés avec une raison explicite si PyTorch est absent. Les tests synthétiques ne font aucun pas d’optimiseur.

Les sources historiques ne certifient pas chaque révision effectivement exécutée. Les défauts des vrais parsers primaires sont transcrits avec le statut `SNAPSHOT_DEFAULT_NOT_CERTIFIED_EXECUTED`, jamais présentés comme des arguments d’exécution retrouvés. Leur adoption dans cette nouvelle baseline exige une revue explicite du protocole.

L’archive de livraison est `C50_N720_BASELINE_v1.zip`, stockée dans ce dossier pour respecter le périmètre d’écriture. Elle contient une racine `C50_N720_BASELINE_v1/` et exclut sa propre copie, les caches, les répertoires temporaires et tout résultat de campagne. Aucun checkpoint ni label TEST n’est livré.

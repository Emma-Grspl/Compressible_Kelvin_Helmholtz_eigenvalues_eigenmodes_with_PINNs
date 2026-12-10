# Procédure d’installation et d’entraînement après revue

**Ne pas soumettre la livraison actuelle : ses gates sont volontairement bloquantes.** Les commandes ci-dessous décrivent le futur usage et n’ont pas été exécutées pendant cette mission.

## 1. Revue, résolution et gel

Les quatre budgets N3 sont résolus par décision de baseline, documentée dans `N3_BUDGET_DECISION.md`. Aucun autre hyperparamètre v1 ne change. Examiner la politique des défauts primaires et le contrat des labels; leur acceptation reste explicite.

Installer l’archive dans un emplacement neuf, sans remplacer v1 :

```bash
unzip -t C50_N720_BASELINE_v2.zip
unzip C50_N720_BASELINE_v2.zip
cd C50_N720_BASELINE_v2
export BASELINE_DIR="$PWD"
export PYTHONDONTWRITEBYTECODE=1
```

`WORK` est fourni par Jean Zay. Les originaux restent dans `$WORK/KH_C50_N720_DATASETS_v1/TRAIN/classical/TRAIN_720/`; ils ne sont jamais écrits par ces scripts. Dans l’environnement Python revu :

```bash
python scripts/adapt_train_references.py --snapshot candidate_01
```

Examiner `adapted_references/TRAIN/candidate_01/ADAPTER_REPORT.json`, `REFERENCE_INVENTORY.tsv` et `PROVISIONAL_LABELS.json`. Des fichiers absents ou invalides restent absents/invalides; un accord numérique ne constitue pas une acceptation. L’option `--pilots` lit le sous-dossier pilote prévu par le producteur et produit un inventaire séparé non admissible à l’entraînement.

Après réception de décisions scientifiques explicites pour les 720 références, au format de `LABEL_ACCEPTANCE_CONTRACT.md` :

```bash
python scripts/record_reference_acceptance.py --bundle adapted_references/TRAIN/candidate_01 --decisions /chemin/decisions_scientifiques.json
```

Cette commande crée un manifeste accepté séparé; les statuts JSON originaux et provisoires ne changent pas. Reporter son SHA dans la release et `adapted_train_snapshot="candidate_01"`. Aucune décision réelle n’a été produite dans cette livraison.

Les dépendances runtime sont Python 3.10+, NumPy, pandas et PyTorch. La source Slurm historique utilise `pytorch-gpu/py3/2.1.1`. Vérifier sur la cible que ce module, `fdb@v100`, `gpu_p13`, 1 GPU, 8 CPU et 20 h sont disponibles et adaptés; ce contrôle n’a pas été possible sur le Mac. Vérifier notamment le compte/partition par les outils administratifs de lecture disponibles sur Jean Zay. Inscrire les versions exactes Python/torch/numpy/pandas et l’évidence du contrôle dans la revue de release. Les paramètres implicites AdamW betas/eps héritent de la version PyTorch ainsi figée; aucun nombre présumé historique n’est injecté.

L’audit scientifique externe doit accepter les 720 couples JSON/NPZ et produire le manifeste décrit dans `LABEL_ACCEPTANCE_CONTRACT.md`. Le SHA des coordonnées TRAIN reste `f457bbceba8f908a4676d365423db3e82aee89d18c9cad93efd4ff742b32b787`. Aucun label n’est inclus dans cette livraison. Consigner le SHA du `FREEZE_STATUS.json` de Jean Zay et du manifeste d’acceptation; conserver les fichiers de données en lecture seule pendant la campagne.

La revue renseigne `configs/global/release.json` : statut `RELEASED`, gates vraies **uniquement après contrôle**, preuves de revue, empreintes, versions réelles. Toute version corrigée reçoit un nouveau lock avant la campagne : conserver le lock de livraison dans le dossier de provenance de revue, puis exécuter `python scripts/freeze_package.py` en absence de `PACKAGE_LOCK.json`. Le script refuse d’écraser un lock existant. Une campagne déjà créée n’accepte jamais un changement du lock.

Exécuter les tests CPU dans l’environnement contenant PyTorch, et vérifier qu’aucun test tensoriel n’est ignoré :

```bash
CUDA_VISIBLE_DEVICES="" python -c 'import torch, numpy, pandas; print(torch.__version__, numpy.__version__, pandas.__version__)'
CUDA_VISIBLE_DEVICES="" python -m unittest discover -s tests -v
```

Les deux tests PyTorch sont ignorés localement faute de bibliothèque. Ils font seulement des forward/autograd et chargements de state_dict, aucun pas d’optimiseur. La réussite des tests ne démontre pas la convergence d’un entraînement.

## 2. Préflight et réservation d’une campagne

Installer le dossier sous un chemin choisi, puis depuis sa racine, dans l’environnement revu :

```bash
export BASELINE_DIR="$PWD"
python scripts/preflight.py --geometry-only
python scripts/preflight.py
python scripts/init_campaign.py --campaign baseline_reviewed_01
```

`WORK` doit être défini par l’environnement Jean Zay. Le préflight complet recalcule la géométrie sur **le CSV effectivement présent dans TRAIN**, vérifie ses hashes, les domaines, les 720 labels, la revue et les versions. Il doit afficher `READY`, sinon la création de campagne échoue. Le nom ci-dessus est un exemple de chemin de campagne, pas une campagne créée dans la livraison.

`init_campaign.py` crée exclusivement `runs/<campagne>/`, un manifeste de campagne et un instantané des IDs/chemins/hashes acceptés. Toute existence préalable bloque. Aucun checkpoint externe n’est accepté.

## 3. Entraîner les 50 experts

La seule entrée de soumission documentée est :

```bash
python scripts/submit_campaign.py --campaign baseline_reviewed_01
python scripts/submit_campaign.py --campaign baseline_reviewed_01 --submit
```

La première commande vérifie sans soumettre. La seconde exige explicitement `--submit`, refait le préflight puis soumet trois arrays 0–49 : PRIMARY, PREFIT après succès du PRIMARY complet, JOINT après succès du PREFIT complet. Les IDs et commandes sbatch sont sauvegardés immédiatement. Les fichiers Slurm ne doivent pas être soumis directement pour contourner ce contrôle préalable.

Chaque job refait son préflight et réserve son propre dossier d’étape par création exclusive. Un échec laisse les fichiers en place; aucune reprise implicite, suppression ou écrasement n’est proposée. Examiner la cause avant toute nouvelle campagne. Le code interdit également la soumission globale si des étapes existent déjà.

Les commandes directes correspondantes sont `scripts/train_primary.py`, `train_prefit.py`, `train_joint.py`, avec `--campaign`, `--chart` (nom ou index) et `--device cuda`. Les steps, tailles, coefficients et seeds viennent des configs; aucun override de budget n’est exposé. PREFIT reprend uniquement le champ du PRIMARY de cette campagne. JOINT reprend le dernier PREFIT avec RNG restauré. Le meilleur JOINT est choisi par la loss TRAIN; les TEST n’interviennent jamais.

Les checkpoints contiennent les états champ/ci, optimiseur, scheduler, RNG et IDs des ancres. Les répertoires COMPLETED portent `COMPLETE.json`, hashes de tous les fichiers, config, campagne, prédécesseur et compte des collocations PDE. Le fichier `model_best.pt` peut évoluer **pendant une nouvelle étape qui en est propriétaire**; aucun run préexistant ne peut être rouvert pour cela.

## 4. Contrôles et assemblage

Pour chaque expert, contrôler les trois étapes, puis les diagnostics TRAIN :

```bash
python scripts/validate_checkpoint.py --campaign baseline_reviewed_01 --chart MID --stage primary
python scripts/validate_checkpoint.py --campaign baseline_reviewed_01 --chart MID --stage prefit
python scripts/validate_checkpoint.py --campaign baseline_reviewed_01 --chart MID --stage joint
python scripts/diagnose_train.py --campaign baseline_reviewed_01 --chart MID
```

Répéter pour les 50 noms de l’index. Les diagnostics mesurent ci, omega, p/q, champs dérivés et Gamma aux ancres TRAIN; ils ne remplacent aucun checkpoint. Les métriques sont calculées avec les fonctions historiques et les défauts figés du validateur global, support y=12 et masque amplitude=.02. Il s’agit d’un protocole diagnostique explicite, distinct des anciennes grilles par expert.

```bash
python scripts/assemble_atlas.py --campaign baseline_reviewed_01
```

L’assemblage revalide tous les checkpoints/étapes, exige exactement les 50 experts et écrit un catalogue figé et une synthèse. Routage : aire minimale, distance au centre normalisée, puis chart_id, tolérance historique 5e−10. Aucune sélection du meilleur expert sur TEST.

## 5. Évaluation hors ancres

Après gel des 50 checkpoints et acceptation scientifique des références de test, utiliser uniquement `scripts/evaluate_final.py` suivant `VALIDATION_PLAN.md`. Aucun de ces programmes n’a été lancé sur des données réelles durant la préparation.

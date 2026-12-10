# Contrat d’acceptation des références N720

Le handoff donne les chemins, mais **pas le producteur, le schéma réel des JSON/NPZ ni les critères d’acceptation scientifique**. Le paquet définit une interface canonique explicite, sans prétendre que les fichiers en cours de calcul la respectent. Aucun adaptateur permissif ne traduit automatiquement `success=True` en validation scientifique.

Le lecteur attend exactement `$WORK/KH_C50_N720_DATASETS_v1/TRAIN/ANCHORS_720_SPECTRAL_MODAL_COORDINATES.csv`, conforme au SHA du handoff. Dans `TRAIN/classical/TRAIN_720/`, un `ACCEPTED_LABELS.json` doit contenir :

- `coordinate_sha256`, `mode_convention`, `accepted_by`, `scientific_evidence`;
- `labels` : 720 entrées exactement, avec `anchor_id`, chemins relatifs `json`/`npz` et `json_sha256`/`npz_sha256`.

La revue doit épingler le SHA256 de ce manifeste dans `configs/global/release.json`. Le schéma détaillé est dans `configs/global/label_contract.json`. Chaque JSON décrit le même ID, Mach, eta, alpha, ci, la convention et le statut `SCIENTIFICALLY_ACCEPTED`. Chaque NPZ non pickle contient les mêmes scalaires/ID et les vecteurs `y`, `p`, `q`, avec **q=dp/dy physique**, pas Q=q/alpha. Les labels ci et les modes doivent correspondre au même eigenpair. Les tableaux de pression et dérivée sont complexes, finis et non nuls; y est réel, strictement croissant et couvre les deux côtés de zéro.

Les contrôles vérifient les hashes, l’identité des coordonnées à 1e−10, la cohérence ci entre JSON et NPZ, les types, formes, finitude et conventions. **Ils ne démontrent pas la justesse physique** ni la convergence du solveur. Ces conclusions doivent provenir de l’audit scientifique des labels, identifié dans `scientific_evidence`. Le préflight reste bloqué tant que ce contrat n’a pas été rapproché du schéma réel et accepté. Aucun seuil de convergence de solveur n’est inventé.

Si les NPZ réels stockent p/gamma, u/v ou une autre normalisation, leur conversion vers q doit être démontrée à partir du producteur avant tout changement d’interface. Le code ne la devine pas, n’interpole pas un profil manquant et ne fabrique pas de pseudo-label. `PILOT_5_UNVALIDATED_v1` n’est jamais une source de données.

La seule interface TRAIN est le chemin fixe ci-dessus. Aucune option `--dataset` ou `--init-checkpoint` ne permet d’y substituer un autre jeu. Les chemins relatifs sortant de la racine par `..`, chemin absolu ou symlink sont refusés. Les 720 références sont recontrôlées à chaque étape; les données sont à geler en lecture seule sur Jean Zay pour éviter des modifications concurrentes pendant un job.

L’évaluation finale dispose d’une interface séparée avec `test_id` au lieu de `anchor_id`, 2 000 références et un SHA de manifeste accepté fourni explicitement. Ce manifeste ne fait jamais partie des entrées du training ou de sa sélection.

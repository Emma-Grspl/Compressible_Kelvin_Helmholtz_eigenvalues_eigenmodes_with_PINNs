# Restauration minimale des dépendances scientifiques

Ce dossier prépare la restauration des **23 dépendances `MISSING_LOCAL`** du dépôt de publication. Il ne lance aucune connexion, aucun transfert, aucun calcul scientifique et ne modifie aucune campagne figée.

## 1. Copier le plan vers Jean Zay

```bash
scp -r RESTORATION_PLAN_V1 usv13rn@jean-zay.idris.fr:$WORK/KH_SUBSONIC_RESTORATION_PLAN_V1
```

## 2. Recherche WORK + STORE sur `prepost`

```bash
cd "$WORK/KH_SUBSONIC_RESTORATION_PLAN_V1"
sbatch --partition=prepost HPC_SEARCH.sh
```

Le script recherche d’abord les chemins exacts, puis les basenames dans des racines subsoniques restreintes. Pour les cibles encore sans correspondance exacte, il inspecte au plus 200 archives TAR par défaut, sans extraction dans les dossiers scientifiques. Ajuster explicitement `MAX_TAR_ARCHIVES` seulement après revue. Les arbres supersoniques, CGL, Part II/III, N340/C49 et logs sont écartés.

## 3. Revue du rapport

Examiner `HPC_SEARCH_RESULTS.csv`. Seul `EXACT_SHA256` est admissible. Toute divergence reste dans le rapport et n’est jamais substituée.

## 4. Paquet certifié minimal

```bash
sbatch --partition=prepost HPC_PACKAGE.sh RESTORE_TARGETS.csv   "$WORK/KH_SUBSONIC_RESTORE_SEARCH_<timestamp>/HPC_SEARCH_RESULTS.csv"   "$WORK/KH_SUBSONIC_RESTORE_PACKAGES"
```

Le paquet refuse les fichiers dépassant 10 MiB, les poids/datasets binaires, les chemins N340/C49, les sources hors WORK/STORE et tout hash divergent. Un paquet partiel peut être créé, mais le job sort avec le code 2 et liste les refus dans `PACKAGE_REJECTED.csv`.

## 5. Transfert vers le Mac

```bash
JZ="usv13rn@jean-zay.idris.fr"
REMOTE="$WORK/KH_SUBSONIC_RESTORE_PACKAGES/KH_SUBSONIC_RESTORE_<timestamp>.tar.gz"
STAGING="/Users/emma.grospellier/Documents/KH_Subsonic/KH_SUBSONIC_RESTORE_STAGING_V1"
mkdir "$STAGING"  # nouveau dossier uniquement
scp "$JZ:$REMOTE" "$STAGING/"
scp "$JZ:${REMOTE}.sha256" "$STAGING/"
cd "$STAGING"
shasum -a 256 -c "$(basename "$REMOTE").sha256"
tar -tzf "$(basename "$REMOTE")" | sed -n '1,200p'
tar -xzf "$(basename "$REMOTE")" --no-same-owner
```

Alternative `rsync` :

```bash
rsync -av --checksum --ignore-existing "$JZ:$REMOTE" "$STAGING/"
rsync -av --checksum --ignore-existing "$JZ:${REMOTE}.sha256" "$STAGING/"
```

## 6. Vérification locale en lecture seule

```bash
python3 "/Users/emma.grospellier/Documents/KH_Subsonic/KH_SUBSONIC_PUBLICATION_V1/RESTORATION_PLAN_V1/LOCAL_VERIFY.py"   --package-dir "$STAGING/KH_SUBSONIC_RESTORE_<timestamp>"   --staging-root "$STAGING"   --report "$STAGING/LOCAL_VERIFY_REPORT.json"
```

Le vérificateur exige 23 cibles uniques, 23 fichiers de payload, les SHA et tailles attendus, aucun fichier supplémentaire, aucun symlink et aucune collision avec les destinations de publication.

## 7. Intégration

Attendre une validation explicite après un rapport `complete: true`. Suivre `INTEGRATION_PLAN.md`. La destination est un nouveau miroir `restored_dependencies/historical_layout/`; les snapshots P0–P4 ne sont pas modifiés.

## Interdictions

- aucun téléchargement des 27,97 Go d’actifs HPC ;
- aucun checkpoint, NPZ de référence ou résultat N340/C49 ;
- aucun entraînement, shooting, évaluation ou figure ;
- aucun écrasement, suppression, hardlink ou symlink ;
- aucune substitution d’une alternative locale divergente.

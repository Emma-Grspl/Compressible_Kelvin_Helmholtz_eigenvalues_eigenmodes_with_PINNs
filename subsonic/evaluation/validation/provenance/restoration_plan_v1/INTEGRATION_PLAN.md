# Plan d’intégration

## Principe

Les 23 fichiers certifiés seront intégrés uniquement sous `restored_dependencies/historical_layout/`. Aucun fichier de `src/`, `experiments/`, `data/` ou `results/` n’est écrasé. Les snapshots P0–P4 et leurs scripts restent byte-identical.

Le chemin futur de chaque fichier est donné dans `RESTORE_TARGETS.csv`, colonne `publication_destination`. Ce miroir conserve le chemin historique complet et permet de construire ultérieurement un environnement de reproduction ou un overlay distinct, sans injecter silencieusement des fichiers dans les campagnes figées.

## Staging Mac

Utiliser un dossier frère, hors du dépôt :

```bash
PUB="/Users/emma.grospellier/Documents/KH_Subsonic/KH_SUBSONIC_PUBLICATION_V1"
STAGING="/Users/emma.grospellier/Documents/KH_Subsonic/KH_SUBSONIC_RESTORE_STAGING_V1"
mkdir "$STAGING"                 # doit échouer s’il existe déjà
```

Après transfert, vérifier le SHA de l’archive, afficher son contenu, refuser tout chemin absolu ou `..`, puis extraire dans un nouveau sous-dossier de staging. Exécuter `LOCAL_VERIFY.py` avant toute copie.

## Copie d’intégration, après validation explicite

La copie ne doit être faite qu’après un rapport `complete: true`. Pour chaque ligne du manifeste, créer le répertoire parent de `publication_destination`, vérifier que la destination n’existe pas, copier avec métadonnées, puis recalculer le SHA256. Ne pas utiliser `--delete`, `--remove-source-files`, hardlinks ou symlinks.

Commande indicative par fichier (à ne pas exécuter avant validation) :

```bash
test ! -e "$PUB/restored_dependencies/historical_layout/<historical_path>"
mkdir -p "$PUB/restored_dependencies/historical_layout/<parent>"
cp -p "$STAGING/<package>/payload/files/<historical_path>"   "$PUB/restored_dependencies/historical_layout/<historical_path>"
shasum -a 256 "$PUB/restored_dependencies/historical_layout/<historical_path>"
```

Les cinq alternatives locales à SHA divergent restent exclues. Aucun fichier restauré n’est copié dans un chemin historique à l’intérieur d’une release figée.

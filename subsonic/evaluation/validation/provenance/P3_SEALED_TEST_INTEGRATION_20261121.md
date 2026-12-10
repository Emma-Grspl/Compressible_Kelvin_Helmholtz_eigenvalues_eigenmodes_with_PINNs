# Intégration définitive des références TEST P3 — 2026-11-21

## Résultat

Statut final : **PASS**.

Les références scellées TEST P3 sont installées dans
`data/p3/sealed_test2000_v1/`. L'arborescence, les noms et les octets des
4 005 fichiers reçus ont été conservés. La copie de transit
`incoming_P3_SEALED_TEST_20261121/` a été supprimée seulement après validation
complète de la destination et archivage de son manifeste.

## Audit préalable et simulation

Le chemin cible était absent. Aucune collision n'a donc nécessité de décision
ou d'écrasement. Les autres sous-arbres P3 déjà présents — métadonnées d'atlas,
coordonnées, campagnes, résultats et 50 checkpoints — ont été laissés en place.

Une copie exacte de `REFERENCE_INVENTORY.tsv` existait déjà sous
`data/p3/sealed_test_metadata/sealed_test2000_v1/`; son SHA256 est identique à
celui du fichier reçu. Elle n'était pas située au chemin cible et n'a pas été
remplacée. La copie reçue fait partie des cinq métadonnées globales du jeu et a
donc été conservée dans l'arborescence canonique.

La simulation `validation/provenance/p3_sealed_test_integration_20261121/SIMULATION.json`
a enregistré 4 005 actions `COPY_NEW`, zéro collision et zéro fichier non
manifesté. Les 4 005 SHA256 source ont été recalculés avant la copie. Le plan
détaillé se trouve dans `INTEGRATION_PLAN.csv` dans le même dossier.

## Intégrité de la destination

Les cardinalités observées sont :

- 2 000 NPZ dans `labels/` ;
- 2 000 JSON individuels dans `labels/` ;
- 5 fichiers de métadonnées globales ;
- 4 005 fichiers au total ;
- 800 125 878 octets au total.

Les 4 005 fichiers ont été relus à destination et comparés au manifeste reçu :
4 005 SHA256 conformes, zéro absence, zéro fichier supplémentaire, zéro
différence de taille et zéro différence de contenu. La preuve complète est
`validation/integrity/p3_sealed_test_20261121/DESTINATION_SHA256_VERIFICATION.json`.

Le manifeste source a été conservé sans modification dans
`validation/integrity/p3_sealed_test_20261121/SOURCE_SHA256.tsv`. Son SHA256 est
`80399208c9fe5066aceeca134a07544402c87c1bc148696045c6c15c7ad051ee`.
`ORIGIN.json` dans le même dossier consigne la provenance Jean Zay et le marqueur
de validation Mac `P3_SEALED_TEST_MAC_SHA_PASS`.

## Comparaison P0 classique et P3

La correspondance des points n'a pas été déduite de l'ordre des fichiers.
Chaque point P3 a été relié au P0 classique par les trois preuves contenues dans
son JSON : `test_id`, `adapter.source_npz` et
`adapter.source_npz_sha256`. Les 2 000 SHA256 source indiqués ont tous été
confirmés contre les NPZ classiques locaux.

Le schéma P0 observé est `p`, `q`, `rho`, `u`, `v`, `y`. Le schéma P3 ajoute
`Mach`, `alpha`, `ci`, `eta`, `test_id`. Pour les six champs communs, les 12 000
couples de membres NPY ont été comparés intégralement :

- égalités exactes de représentation : 12 000 ;
- différences de représentation numérique avec valeurs égales : 0 ;
- différences de valeurs physiques : 0.

Les champs communs sont donc identiques octet pour octet pour les points
explicitement appariés. Cette égalité ne rend pas les jeux interchangeables par
défaut : le schéma augmenté, les labels et le rôle d'évaluation scellée P3 sont
distincts. Le rapport machine complet est sous
`validation/scientific/p0_p3_reference_comparison/`.

## Chemins et dépendances mis à jour

- `src/atlas/paths.py` expose la racine canonique P3 et résout un profil à
  partir d'un identifiant `T2000_NNNN` validé ;
- `scripts/verify/integrate_p3_sealed_test.py` fournit les modes simulation,
  copie exclusive et vérification ;
- `scripts/verify/compare_p0_p3_references.py` reproduit l'appariement et la
  comparaison sans dépendance NumPy ;
- `scripts/verify/verify_repository.py` contrôle les cardinalités, les SHA256
  P3 et le rapport de comparaison ;
- `scripts/verify/build_repository_manifests.py` ajoute les 4 005 migrations P3
  et classe les données comme références scientifiques figées ;
- `reproducibility/P3_SEALED_TEST_PATH_MAP.csv` relie les chemins historiques
  Jean Zay et de transit au chemin local portable ;
- `reproducibility/PATH_MIGRATION_MAP.csv` contient désormais les 21 600
  opérations historiques et les 4 005 intégrations P3 ;
- `reproducibility/FILE_MANIFEST_SHA256.csv` a été reconstruit après
  intégration et classe les 4 005 fichiers comme références P3 figées ;
- `reproducibility/ARTICLE_TO_SOURCE_MAP.md`,
  `reproducibility/REPRODUCIBILITY_MATRIX.csv`, le README et la documentation
  d'équivalence P3 ont été actualisés.

Les chemins absolus Jean Zay contenus dans les JSON et scripts historiques ont
été conservés comme provenance. Aucun manifeste scientifique historique figé
n'a été réécrit.

## Contrôles de non-régression

`scripts/verify/verify_repository.py` retourne **PASS** avec :

- 720 références TRAIN classiques et 2 000 TEST classiques, toutes ouvrables ;
- 15 checkpoints P1/P2 conformes à leurs SHA256 ;
- 50 checkpoints d'inférence P3 accessibles et conformes à l'ATLAS ;
- 1 984 succès conjoints sur 2 000 pour P3 ;
- 42 000 évaluations P4 ;
- 834 points reclassés après rescoring ;
- 21 configurations vérifiées ;
- transfert V2 historique de 2 963 fichiers toujours conforme ;
- JSON, CSV, TSV et sources Python ouvrables ou syntaxiquement valides.

Aucun entraînement, calcul de shooting, transfert Jean Zay, régénération de
résultat scientifique ou génération massive d'assets n'a été exécuté.

## Blocages

Aucun blocage restant pour l'intégration et les contrôles demandés. La
désérialisation PyTorch et une inférence numérique P3 ne font pas partie de
cette opération ; l'accessibilité des 50 checkpoints a été validée par
présence, résolution de chemin et SHA256, conformément à la validation locale
existante.

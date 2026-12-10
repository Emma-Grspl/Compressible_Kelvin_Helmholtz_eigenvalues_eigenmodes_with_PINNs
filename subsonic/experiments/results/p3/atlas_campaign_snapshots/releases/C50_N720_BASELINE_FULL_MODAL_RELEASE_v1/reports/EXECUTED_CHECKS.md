# Contrôles exécutés pour v2

- 24 tests découverts : **22 réussis, 2 ignorés** faute de PyTorch, aucun échec. Les deux tests ignorés couvrent les gradients ci et le chargement/aller-retour des 50 architectures.
- 39 fichiers Python runtime/tests compilés en mémoire; syntaxe des trois launchers Slurm valide.
- Géométrie : 720 ancres uniques, 50 experts, 864 affectations, minimum 10 et maximum 52 ancres. Aucun TEST ouvert.
- Comparaison complète des 50 configurations avec les copies v1 : seules quatre valeurs epochs changent, outre leur provenance et suppression des blocages correspondants. Les sources numériques sont identiques.
- Adaptateur : cinq fixtures créées par les fonctions du producteur (solveurs substitués), conservation exacte des tableaux et statuts, conversion reproductible, rejet d’écrasement, doublon, mauvais hash, coordonnées altérées, mauvais index, NPZ absent et statut FAILED. Un accord provisoire ou une demande de revue spectrale ne devient jamais automatiquement accepté. Les décisions explicites sont liées aux hashes; les lots incomplets et pilotes ne sont pas acceptables.
- Isolation : graphe d’import des entrées TRAIN exempt des programmes/chemins TEST.
- Filiation : reçus synthétiques PRIMARY→PREFIT→JOINT, rejet d’un mauvais hash de parent et d’un parent modifié. Aucun chargement de checkpoint réel ni pas d’optimiseur.
- Préflight complet : **BLOCKED attendu**, sans WORK distant, références acceptées, gel distant, PyTorch, versions et revue de release. Le lock local est valide; aucun budget N3 inconnu ne subsiste.
- Préservation v1 : les 265 fichiers, dont le ZIP et les caches, correspondent exactement aux empreintes relevées au début de la préparation v2.

Environnement local : Python 3.12.14, NumPy 2.3.5, pandas 2.2.3. Les versions sont celles des contrôles, pas des versions historiques certifiées ni une prescription pour Jean Zay. Aucune installation de PyTorch n’a été effectuée.

**Limite non levée : zéro fichier de référence réel et zéro pilote réel examiné.** Les sorties distantes et la révision producteur effectivement exécutée restent à rapprocher du code fourni. La revue indépendante de v1 mentionnée par l’utilisateur est une preuve rapportée, non reproduite ici.

Les journaux machine sont dans `audits/UNIT_TESTS.txt`, `LOCAL_CHECKS.json`, `PREFLIGHT_LOCAL.json`, `V1_PRESERVATION.json`, `NUMERICAL_SOURCE_PRESERVATION.json`, `REFERENCE_AVAILABILITY.json`. La liste par fichier des différences est `V1_V2_FILE_DIFF.tsv`; elle exclut sa propre empreinte et les artefacts finaux de packaging.

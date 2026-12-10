# État non résolu avant exécution HPC

Aucune connexion SSH ni recherche Jean Zay n’a été lancée pendant cette mission. Les 23 localisations sont donc **non résolues avant exécution** de `HPC_SEARCH.sh`.

## Répartition

- 5 sources exécutables P1/P2 : SHA connus, alternatives locales divergentes explicitement rejetées.
- 2 helpers d’audit P1 : SHA connus, aucune alternative locale.
- 14 membres manquants du package lock P3 : SHA et tailles connus.
- 2 CSV de coordonnées TRAIN/TEST : SHA et tailles connus, à maintenir strictement séparés.

`HPC_SEARCH_RESULTS.csv` et `HPC_SEARCH_SUMMARY.md`, produits sur Jean Zay, deviendront l’autorité de localisation. Un fichier n’est résolu que si son statut est `EXACT_SHA256`. Les candidats `HASH_DIVERGENT`, `SIZE_DIVERGENT`, `READ_ERROR` ou `NOT_FOUND` restent exclus du paquet.

Le résiduel P1/P2 déjà exact n’est pas une cible. Le lock d’environnement non certifié n’est pas restaurable par hash et doit faire l’objet d’une reconstruction séparée.

# Reproductibilité et blocages de la livraison

**BLOCKED — pas encore une baseline libérée pour entraînement.** Le paquet fournit des scripts complets et 50 configurations sourcées, sans checkpoint, labels réels, nouvelle campagne ni soumission. Les quatre budgets manquants ne sont pas remplacés par des nombres plausibles.

## Blocages scientifiques et opérationnels

| Blocage | État / conséquence |
| --- | --- |
| N3_LOW PRIMARY epochs | UNKNOWN, `null` : aucun budget standard retrouvé |
| N3_LOW JOINT epochs | UNKNOWN, `null` : le raffinement spécial à 1 000 epochs n’est pas une preuve |
| N3_HIGH PRIMARY epochs | UNKNOWN, `null` |
| N3_HIGH JOINT epochs | UNKNOWN, `null` |
| Labels spectraux et modaux 720/720 | Absents localement; calcul distant non inspecté. Aucun statut READY revendiqué |
| Schéma du producteur et acceptation scientifique | Non fournis; contrat strict proposé, à rapprocher des vrais fichiers et faire accepter. Pas de statut automatique fondé sur un simple succès numérique |
| Défauts des parsers primaires | Valeurs connues dans les sources, mais pas toutes attestées dans l’argv historique. Politique d’adoption explicite exigée pour cette nouvelle baseline |
| Versions et exécution PyTorch | PyTorch absent des deux environnements Python locaux inspectés. Compilation et tests NumPy/stdlib possibles; forward/autograd non validés localement |
| Jean Zay compte/partition/module | Valeurs historiques recopiées; disponibilité actuelle non vérifiée. Gate fausse jusqu’au contrôle cible |
| Revue et release | `release.json` non libéré, hashes des labels et du gel distant non renseignés, versions exactes non épinglées |

Les capacités et paramètres locaux N3 connus sont transférés explicitement vers la méthode standard demandée. Ce transfert est une décision de la **nouvelle** baseline, pas la découverte d’une chaîne historique standard N3 qui aurait déjà existé.

## Ce qui est effectivement livré

Les 50 rapports A–H et la matrice ont été examinés, les commandes primaires rapprochées des parsers et les sources mathématiques lues. Le dossier contient les 50 rapports comme preuves de revue et 48 launchers primaires copiés. Les paramètres primaires et conjoints sont séparés. Les défauts des parsers ne sont jamais silencieusement assimilés aux paramètres effectivement exécutés historiquement.

Les 50 configurations et la chaîne PRIMARY/PREFIT/JOINT sont complètes structurellement. Seuls les champs inconnus restent bloquants au lieu d’être inventés. L’entraînement primaire commence sans chargement de poids. L’API ne propose aucun chemin de checkpoint d’initialisation. La reprise ultérieure passe par `verify_stage`, des hashes et la filiation de la campagne.

La géométrie locale est reconstruite depuis les octets gelés du handoff et doit être revérifiée par le même code sur le CSV réel de Jean Zay. Les 2000 coordonnées TEST n’étant pas fournies localement, leur non-intersection reste une preuve de l’audit remis, puis un contrôle du seul programme final; aucun trainer ne les ouvre.

## Limites de certification

- Les snapshots historiques fixent les fonctions et choix lisibles, pas toutes les révisions exécutées ou les généalogies des anciens poids.
- Une compilation Python réussie ne prouve pas les imports PyTorch, le bon fonctionnement CUDA ni la convergence. Les tests tensoriels livrés doivent être exécutés dans l’environnement cible avant release; aucun entraînement de validation n’a été lancé ici.
- La disponibilité et justesse des labels classiques nécessitent le contrôle externe de leur producteur et de ses critères scientifiques. Les checks locaux d’identité/finitude ne sont pas une revalidation du solveur.
- Le gel des versions, données et seeds permet de documenter une reproduction; il ne garantit pas d’identité bit à bit entre GPU/environnements. Le protocole standard historique n’imposait pas tous les réglages déterministes.
- Le taux historique 2021/2048 n’est pas un objectif garanti ni un résultat de cette baseline. Les erreurs N720 ne seront connues qu’après entraînement et évaluation finale.

Le détail des contrôles exécutés est dans `audits/LOCAL_CHECKS.json`, `audits/UNIT_TESTS.txt`, `audits/PREFLIGHT_LOCAL.json` et `audits/HISTORICAL_INTEGRITY.json`. Les références proposées pour lever les blocages sont des besoins de preuve, sans proposition de paramètres de remplacement.

## Écart de métadonnées constaté pendant le contrôle de préservation

La comparaison avec les empreintes du précédent audit retrouve un écart uniquement pour `C50_N340_HISTORICAL_ATLAS_RECONSTRUCTION/.DS_Store`, fichier de métadonnées Finder. Son origine et sa date de modification par rapport au début de cette mission ne sont pas établies. Il n’a été ni corrigé ni supprimé. Les sources scientifiques, copies historiques et autres artefacts contrôlés correspondent aux empreintes précédentes; le détail de cette réserve figure dans `audits/HISTORICAL_INTEGRITY.json`.

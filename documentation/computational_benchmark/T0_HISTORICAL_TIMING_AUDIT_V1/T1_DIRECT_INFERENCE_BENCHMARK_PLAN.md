# T1 — Plan minimal du benchmark d'inférence directe

## Objectif

Mesurer sous un contrat commun `routing + spectral neural + modal neural` sans scoring, sur CPU, modèles préchargés et grille physique de 241 points. Le temps de chargement est séparé. Aucune exécution n'est autorisée par T0.

## Population et plan principal

- sous-sonique : les 18 000 points gelés, neuf configurations `(budget, seed)` de 2 000 points ;
- supersonique : les 6 000 points nearest-anchor définitifs, trois atlas de 2 000 points ;
- grille modale commune : 241 points sur `[-12,12]` ;
- routage autonome final inclus dans le timer, même si la route attendue est connue pour le contrôle ;
- un thread CPU ; mêmes nœuds/modèles CPU pour les deux régimes ; affinité et variables BLAS/Torch persistées ;
- checkpoints chargés avant warmup ; SHA-256 vérifié ;
- cinq warmups par expert chargé ; sept répétitions individuelles par point ;
- rapporter médiane, dispersion et toutes les durées brutes compactes ; ordre de points déterministe et consigné.

Le benchmark individuel est le résultat principal. Une mesure batch/throughput peut être ajoutée, mais doit être séparée et ne doit pas remplacer la latence single-point.

## Chronométrage

Pour chaque répétition :

1. démarrer ;
2. router le point ;
3. produire la valeur propre neuronale ;
4. arrêter `spectral` ;
5. reconstruire les champs neuronaux sur 241 points ;
6. arrêter `modal` et `total` ;
7. effectuer hors timer les contrôles scientifiques.

Le chargement par checkpoint et le coût de préparation globale sont mesurés dans une table distincte. Ne pas inclure lecture de référence, alignement, métriques, I/O de sortie ni validation dans la latence principale.

## Reproductibilité et sorties compactes

- un fichier parquet/CSV compact par tranche, puis une agrégation unique ; pas un fichier par point ;
- identifiants de point, régime, configuration, expert routé, SHA checkpoint, répétition, timers, hôte, CPU, versions, threads ;
- manifeste de reprise atomique par tranche, jamais d'écrasement d'une tranche validée ;
- quelques logs bornés ; manifeste SHA-256 final ; archive STORE seulement après validation.

## Validation avant campagne

- 450 checkpoints subsoniques : chemin et SHA conformes à l'inventaire ;
- checkpoints nearest-anchor supersoniques : chemin, SHA et routage conformes au registre ;
- même grille 241 et mêmes types numériques ;
- égalité des sorties du driver de timing et du driver scientifique hors timer sur un pilote ;
- aucune dérive de route ;
- versions Python, NumPy, SciPy, Torch, CPU et thread env capturées.

## Enveloppe de coût, non contractuelle

Le direct subsonique historique implique environ `18 000 × 7 × 73 ms = 9 204 s`, soit 2,56 h séquentielles, mais cette valeur vient de quatre threads et d'environ 4 848 points. Le proxy supersonique 241 points donne environ `24 000 × 7 × 11 ms = 1 848 s` pour l'ensemble cible si transféré naïvement. L'enveloppe exploratoire est donc **0,5 à 3,3 node-hours** avec 25 % de marge, hors chargements et I/O. Elle doit être remplacée après un pilote ; ce n'est pas une réservation ni une promesse de temps.

## Critères de passage T1

T1 peut démarrer seulement si le preflight lecture seule passe, si les checkpoints sont complets, si le même type de nœud CPU est disponible et si le pilote reproduit les sorties gelées. Aucun job n'est créé par ce plan.

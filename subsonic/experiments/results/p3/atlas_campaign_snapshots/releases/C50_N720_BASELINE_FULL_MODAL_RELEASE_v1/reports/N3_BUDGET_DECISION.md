# Décision de baseline v2 : budgets N3

La demande v2 prescrit la proposition suivante : **30 000 epochs PRIMARY et 30 000 epochs JOINT pour N3_LOW et N3_HIGH**. Elle est inscrite dans les quatre champs correspondants des configurations.

C’est une **décision scientifique de la nouvelle baseline**, pas une valeur historique retrouvée ou certifiée. La justification est l’analogie avec NEUTRAL3_LOWM : même bande eta [0.92, 0.98], n_train=8192, largeur384, profondeur8, 16 fréquences; la configuration de comparaison contient également 30 000 epochs dans les deux phases. Les domaines Mach diffèrent. Cette analogie ne démontre ni une même difficulté numérique, ni une convergence garantie des deux N3.

| Expert | Mach | eta | PRIMARY v1 → v2 | JOINT v1 → v2 |
| --- | --- | --- | --- | --- |
| N3_LOW | [0.35, 0.55] | [0.92, 0.98] | null → 30 000 | null → 30 000 |
| N3_HIGH | [0.50, 0.70] | [0.92, 0.98] | null → 30 000 | null → 30 000 |
| NEUTRAL3_LOWM (comparaison) | [0.10, 0.40] | [0.92, 0.98] | 30 000 inchangé | 30 000 inchangé |

Aucun autre budget, seed, coefficient, LR, réseau, optimiseur, scheduler, point de collocation, domaine ou seuil n’a été modifié. Le préfit reste de 3 000 pas. Les quatre modifications sont vérifiées automatiquement contre les configurations v1 conservées dans la provenance. Le label de provenance est `NEW_BASELINE_SCIENTIFIC_DECISION_NOT_CERTIFIED_HISTORY`.

Le protocole spécial historique N3 (champ figé, reprise des deux branches, Gamma) demeure exclu conformément à la baseline v1. Ces budgets ne le rétablissent pas. La configuration v1 et ses valeurs inconnues restent intégralement conservées dans le dossier v1 original et dans les preuves de version de cette livraison.

# T0 — Recensement des reconstructions modales

## Population subsonique finale

| Population | Tentatives | Racines certifiées | Modes C1 | Succès conjoints | Sans racine | Échec spectral après racine |
|---|---:|---:|---:|---:|---:|---:|
| PINN-seeded | 18 000 | 18 000 | 18 000 | 17 991 | 0 | 9 |
| Random single-start | 6 000 | 4 581 | 4 581 | 4 580 | 1 419 | 1 |
| Total | 24 000 | 22 581 | 22 581 | 22 571 | 1 419 | 10 |

La population **à chronométrer pour une reconstruction fixed-root exhaustive est 22 581**, sous réserve de disposer pour chacune des métadonnées exactes nécessaires au replay indépendant. Il ne faut ni chronométrer les 1 419 non-racines comme des modalités nulles, ni utiliser une référence classique pour sélectionner une racine.

## Statuts de support scientifique

| Statut historique | Nombre | Interprétation correcte |
|---|---:|---|
| `SCORED` | 12 324 | métrique disponible sur le support historique |
| `REF_WINDOW_NOT_COVERED` | 10 257 | mode numériquement certifié ; référence historique insuffisante |
| `NO_CERTIFIED_ROOT` | 1 419 | aucune racine certifiée pour cette tentative |

Les 10 257 modes ont été rescored sur le support étendu sans modification des racines. Ils ne constituent donc ni 10 257 échecs numériques ni 10 257 nouveaux shootings.

## Disponibilité locale

- le close-out affirme 22 581 modes recontrôlés, mais ne persiste pas leur durée ;
- les CSV C1 condensés contiennent les résultats et le temps spectral, pas toutes les métadonnées détaillées de l'acceptation/fallback nécessaires à un replay autonome incontestable ;
- huit liens symboliques vers des résultats Lustre sont cassés localement ;
- seuls 133 backups modaux partiels et un dérivé de 890 références sont présents dans le paquet local audité ;
- les racines figées peuvent être réutilisées uniquement pour une reconstruction indépendante exacte et validée, jamais pour sélectionner la référence ou réoptimiser la racine.

## Population supersonique nearest-anchor

La table pointwise finale contient 12 000 tentatives. Pour les trois atlas PINN-seeded : 5 871 racines, 5 847 succès conjoints. Pour les trois réalisations random : 3 095 racines, 3 079 succès conjoints. Les durées modales sont persistées sur le Xeon Gold 6248 ; une valeur nulle sur une ligne sans racine signifie « non exécuté ».

## Décision de replay

1. Ne lancer aucun replay avant vérification en lecture seule du paquet de racines subsoniques sur Jean Zay.
2. Si les 22 581 racines possèdent toutes les coordonnées, le root accepté, le fallback, le matching point, la grille et les tolérances : autoriser un pilote fixed-root déterministe.
3. Sinon : produire d'abord un paquet de replay autonome par copie validée, sans refaire de shooting et sans altérer les historiques.
4. Évaluer le pilote contre les certificats C1 archivés ; tout écart de classification bloque l'exhaustif.

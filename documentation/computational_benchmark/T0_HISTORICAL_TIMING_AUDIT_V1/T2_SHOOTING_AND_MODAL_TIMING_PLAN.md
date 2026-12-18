# T2 — Plan de timing shooting et reconstruction modale

## Décision progressive

### Option A — Réutilisation historique, coût nul

Réutiliser les 24 000 timings spectraux subsoniques et les 12 000 timings nearest-anchor supersoniques, avec qualification explicite du matériel et des périmètres. Cette option permet des statistiques intra-régime mais ne ferme ni le coût modal subsonique ni une comparaison inter-régimes homogène.

### Option B — Pilote stratifié déterministe, recommandée

- 12 strates subsoniques : neuf PINN-seeded et trois random ;
- 64 racines certifiées par strate, sélectionnées avant toute inspection de timing : **768 reconstructions fixed-root** ;
- échantillonnage stratifié par quantiles préfigés de difficulté spectrale, avec seed de sélection consignée ;
- éventuellement 32 points par strate, soit 384 points, pour un contrôle spectral same-hardware séparé ;
- répéter les reconstructions fixed-root sept fois après warmup, un thread, grille 241 ;
- comparer les sorties et les huit contrôles C1 aux archives avant toute extension.

Toute différence de racine, masque, grille, alignement, classification C1 ou tolérance bloque l'option C.

### Option C — Exhaustif par composante

1. Chronométrer exactement les 22 581 reconstructions subsoniques fixed-root si et seulement si les racines et métadonnées autonomes sont retrouvées et validées.
2. Réutiliser les timings spectraux historiques avec qualification si l'objectif est de combler uniquement le composant modal.
3. Si l'article exige une comparaison end-to-end same-hardware, rerun séparément les 24 000 tentatives single-start subsoniques avec les mêmes implémentations et seeds, une fois par point, puis employer un sous-échantillon répété pour quantifier le bruit. Cette étape demande une autorisation future distincte.

## Périmètres obligatoires

- spectral : initialisation réelle + inférence seed réelle, si elle est réellement exécutée + solveur/fallbacks + certificat spectral ;
- modal : reconstruction fixed-root + certificat numérique modal ;
- scoring scientifique et lecture de référence hors timer ;
- échecs inclus dans les sommes de coût ;
- no-root séparé, jamais converti en modal de durée nulle ;
- multistart : cumul des tentatives dans l'ordre jusqu'au premier certificat numérique, sans `TEST`.

## Random et reproductibilité

Les trois seeds et les 6 000 `seed_ci` subsoniques sont réutilisables. La loi génératrice finale est non confirmée ; il est interdit de la recréer par supposition. Les plans multistart peuvent être recomposés depuis les tentatives single-start existantes si l'ordre et toutes les durées sont disponibles, sans nouveau shooting.

## Enveloppes de coût, hypothèses explicites

- modal exhaustif : proxy supersonique très large de 0,25 à 1,0 s par reconstruction, soit 1,6 à 6,3 h CPU séquentielles pour 22 581 ; avec 25 % de marge, environ **2 à 8 node-hours**. Ce proxy est non vérifié pour le sous-sonique ; le pilote doit le remplacer.
- rerun spectral subsonique éventuel : somme historique 42 835 s, soit 11,9 h, avant modal et marge. L'end-to-end exhaustif est donc grossièrement **14 à 20 node-hours** séquentielles. Le transfert matériel est incertain.

## Blocages actuels

- paquet local exhaustif de racines subsoniques détaillées absent ou lié à des chemins Lustre cassés ;
- temps modal subsonique absent ;
- loi random finale non retrouvée, bien que les échantillons soient figés ;
- CPU historique subsonique inconnu ;
- aucun droit de lancer un job, shooting ou replay dans T0.

## Critère d'autorisation future

Une future campagne T2 exige : preflight PASS, manifeste d'entrée hashé, population figée, pilote C1 sans divergence, estimation révisée, ressources validées, plan de reprise compact et autorisation explicite. Aucun `--mem`, `--mem-per-cpu` ou GPU ne doit être inventé ; les ressources viennent des politiques Jean Zay constatées au moment autorisé.

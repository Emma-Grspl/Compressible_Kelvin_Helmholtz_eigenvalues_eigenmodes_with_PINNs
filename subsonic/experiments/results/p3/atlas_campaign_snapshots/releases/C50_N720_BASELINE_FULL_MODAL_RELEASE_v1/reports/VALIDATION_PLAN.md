# Validation spectrale, modale et hors ancres

## Séparation des rôles

- PRIMARY : loss physique avec ci fixé par IDW des ancres TRAIN locales. Le champ est aléatoire au départ.
- PREFIT : loss ci sur le même sous-ensemble TRAIN, réseau ci neuf, 3 000 pas.
- JOINT : loss physique + 1 000 × loss ci sur ce même sous-ensemble; aucun Gamma, pas de labels modaux dans le gradient.
- Sélection : minimum de loss d’entraînement observée, sans TEST ou labels externes.
- Diagnostics TRAIN après sélection : erreurs spectrales et modales, informatives, sans changement du checkpoint retenu.
- Hors ancres : les 2 000 TEST sont ouverts seulement par le programme final séparé, après gel de l’atlas. Ils ne constituent pas un jeu de développement.

L’audit fourni atteste zéro intersection TRAIN/TEST; les coordonnées TEST ne sont pas jointes à la livraison et n’ont pas été ouvertes ici. Leur SHA attendu est consigné. Le programme final reverra hash, 2 000 IDs/coordonnées uniques, absence d’intersection exacte et acceptation scientifique des références. Le mapping TRAIN relancé localement n’est pas présenté comme une nouvelle vérification de ces 2 000 lignes absentes.

## Métriques figées

Les fonctions de phase/alignment, intégration trapézoïdale, overlap complexe, rel-L2, reconstruction des champs et masque sont extraites des sources historiques. Les labels q doivent représenter dp/dy. Le champ pQscaled est converti par q=alpha Q avant comparaison. Un unique facteur complexe calculé sur p aligne aussi q; les erreurs ci et omega sont indépendantes de cet alignement.

Rapporter ci absolu, relatif régularisé (plancher .05), omega absolu, p/q rel-L2 et overlaps, puis rho/u/v/Gamma dérivés avec le nombre de points finis. Le masque utilise les défauts documentés du validateur global : |y|≤12 et amplitude relative .02, avec son repli historique si moins de 20 points. Les profils stockés doivent permettre de contrôler la couverture de ce support; une grille tronquée serait une limite à mentionner et à traiter lors de l’acceptation des labels.

Les six seuils historiques sont consignés comme diagnostic commun : ci_abs≤.01, ci_rel_reg≤.1, omega_abs≤.002, p_rel≤.35, p_overlap≥.9, q_overlap≥.8. Aucune optimisation de ces seuils n’est autorisée dans le programme. La nouvelle évaluation porte sur d’autres coordonnées et labels; elle ne revalide pas à l’identique 2021/2048 et ne promet aucun taux de succès.

## Programme final séparé

Après `assemble_atlas.py`, les programmes scellés séparés sont :

```bash
python scripts/adapt_sealed_references.py --campaign baseline_reviewed_01 --snapshot final_01
python scripts/record_reference_acceptance.py --bundle runs/baseline_reviewed_01/sealed_references/final_01 --decisions /chemin/decisions_test.json
python scripts/evaluate_final.py --campaign baseline_reviewed_01 --reference-snapshot final_01 --accepted-test-manifest-sha256 EMPREINTE_DU_MANIFESTE_ACCEPTE
```

L’adaptateur exige l’atlas final, ses 50 experts et leurs checkpoints vérifiés avant de lire `$WORK/KH_C50_N720_DATASETS_v1/TEST/TEST_2000_SEALED_COORDINATES.csv` et `TEST/classical/SEALED_TEST_2000/`. Il écrit dans la campagne, jamais dans TEST. L’évaluateur lit les copies acceptées sous `runs/<campagne>/sealed_references/<snapshot>/` et revérifie les hashes des originaux. La chaîne majuscule est le SHA réel du manifeste accepté. Ces programmes ne sont importés ni par les trainers ni par l’adaptateur TRAIN. Aucun TEST n’a été ouvert pour préparer v2.

Le répertoire `final_evaluation/` est réservé avant l’ouverture du jeu scellé. Une deuxième exécution est refusée; un échec reste visible. Chaque erreur de référence ou d’inférence est enregistrée et compte comme échec dans le dénominateur 2 000, jamais comme point omis. Aucun fichier d’entraînement ou catalogue n’est modifié. Les résultats finaux comprennent métriques par point, expert routé, erreurs, score avec dénominateur complet et empreinte de l’atlas évalué.

Le résultat final peut être analysé scientifiquement, mais ne doit pas servir à ajuster cette baseline puis réannoncer une performance sur le même TEST comme test indépendant. Aucune campagne alternative ou procédure d’ablation n’est préparée dans ce paquet.

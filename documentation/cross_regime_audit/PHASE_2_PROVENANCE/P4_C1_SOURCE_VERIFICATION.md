# Vérification des sources exécutées P4 C1

**Date :** 2026-12-12  
**Racine :** `/Users/emma.grospellier/Documents/ARTICLE_KH`  
**Périmètre :** inspection statique et SHA-256 ; aucune exécution scientifique.

## Verdict

La réserve « sources C1 exécutées absentes » est **levée** pour les cinq fichiers demandés. Leur contenu correspond octet pour octet aux empreintes enregistrées avant l'exécution. La recherche spectrale C1 réutilise réellement le cœur Riccati supersonique canonique : le fichier `p1_riccati_physical_v1.py` récupéré et celui de `supersonic/benchmarks/shooting/PIPELINE/` ont le même SHA-256 `655695d1fe44b2fd6094292cc587371674a7fc9029751d94943135d93fcad8cf` et `cmp` ne trouve aucune différence.

La parité n'est toutefois pas totale : le wrapper subsonique réduit l'optimisation à `c_i`, impose `c_r=0` dans chaque appel de l'objectif, remplace `c_i,max=0.2` par `1.0`, et utilise `x_scale=1` en dimension un. Ce sont des adaptations explicites, pas un solveur arbitraire différent.

## 1. Intégrité de l'archive

- TAR : `subsonic/provenance/KH_SUB_P4_PROVENANCE_20261212_V1/KH_SUB_P4_PROVENANCE_20261212_V1.tar`, SHA-256 `b30841cb6a9549502c58192366b32837f0b9a85f00da2b5354644eb040f8a874` ;
- manifeste : `subsonic/provenance/KH_SUB_P4_PROVENANCE_20261212_V1/extracted/ORIGINAL_FILES.json`, SHA-256 `c79600230b34c34846b72e798753f120cc7e41807876ac83c27aeb59c780f63e` ;
- checksums extraits : `subsonic/provenance/KH_SUB_P4_PROVENANCE_20261212_V1/extracted/CHECKSUMS.sha256`, SHA-256 `37d03a77594b3691e7b77ecc5105b077ea5f6ffebe6d0f9d815feac29008734c` ;
- `SHA256_CHECK.log` indique `OK` pour les neuf sources/plans et les 400 checkpoints ; un recomptage indépendant confirme 400 fichiers, zéro absence, zéro différence de taille et zéro différence SHA.

## 2. Cinq sources demandées

| Source | SHA-256 attendu et observé | Rôle | Statut |
|---|---|---|---|
| `extracted/code/kh_sub_shooting_1d.py` | `d4e51272fa5eb70e4cd828c2b959e72c7f687435a3978474174ebed03bc1bad0` | adaptation spectrale 1D | vérifié directement |
| `extracted/code/kh_sub_modal_fixedroot_v1_1.py` | `b7345620b58ed9a14c3bf07a7238897e5bf6afaf06539b4f804638bbc48e2118` | reconstruction nominale/stricte à racine figée | vérifié directement |
| `extracted/code/closeout.py` | `f2de1da6c863e0aedc8cf7eca5944070fbf13d74224b109f4879e9f070faf8a5` | rescoring et closeout en lecture seule | vérifié directement |
| `extracted/code/witness.py` | `7319cd1b1e8722bb1a80ab5338b9653014ad7816f324dcec711f736806e4b8f2` | témoins déterministes fixed-root | vérifié directement |
| `extracted/code/discover_direct.py` | `81e3e1c12895f1e91a92ed8d51d88d3a198ea4a66f14b58b9f9968f9e02862fe` | inventaire des profils directs historiques | vérifié directement |

La comparaison est faite contre `extracted/INPUT_CODE_SHA256.json`, lui-même identique dans son contenu scientifique au preflight historique `subsonic/experiments/results/p4/KH_SUB_P4_HARMONIZED_20261212_V1/02_P4/P4_PROTOCOL_CLOSEOUT_V1_20261211/01_PREFLIGHT/INPUT_CODE_SHA256.json` (SHA de ce dernier : `c76fed4b1f6593a0aec5f4d3c0b2f64f6701921200649d181677f9573ffe5d1f`).

## 3. Recherche spectrale réellement exécutée

### Éléments strictement communs

Le cœur partagé `p1_riccati_physical_v1.py`, lignes 171–217 et 220–279, fournit :

- `gamma_rhs` pour `gamma=p_y/p=kappa+i q` ;
- deux intégrations `solve_ivp`, gauche et droite, jusqu'à `matching_y` ;
- la méthode passée par configuration, ici DOP853 ;
- le résidu **non renormalisé** `[kappa_L-kappa_R, q_L-q_R]` ;
- la pénalisation `[1000,1000]` en cas d'échec d'intégration.

Le wrapper subsonique, lignes 43–59, vérifie les paramètres supersoniques figés et les cinq fallbacks :

1. nominal : `L=20`, `y_m=1`, `max_step=.50`, `rtol=1e-9`, `atol=1e-11` ;
2. strict L30 : `30,1,.25,1e-10,1e-12` ;
3. strict L40 : `40,1,.20,1e-11,1e-13` ;
4. strict L30/y0.5 ;
5. strict L30/y1.5.

Les lignes 143–170 emploient `scipy.optimize.least_squares(method='trf', jac='3-point')`, les mêmes tolérances `1e-11`, `max_nfev=100`, une nouvelle évaluation du résidu à la solution, le seuil `||r||_2<=1e-8`, et rejettent les solutions actives aux bornes de `c_i`. Les lignes 173–215 essaient les fallbacks dans l'ordre et s'arrêtent à la première racine certifiée. **Statut : vérifié directement.**

### Adaptations subsoniques

- `c_r=0` est imposé pendant chaque évaluation par `objective([0,z])`, lignes 135–142 ; ce n'est pas une projection après optimisation.
- Seul `c_i` est optimisé ; le Jacobien TRF est donc une matrice 2×1, contre 2×2 côté supersonique.
- Les transformations log/linéaire, le switch `1e-3`, `ci_factor=100` et les pas de différence restent ceux du cœur supersonique, lignes 106–133.
- `c_i,max` vaut `1.0` au lieu de `0.20`, lignes 88–92. Le commentaire de la source la qualifie de borne physique provisoire issue de l'intervalle P4 historique. Elle est bien la borne exécutée, mais sa nécessité physique générale n'est pas démontrée.
- `x_scale=1.0` remplace le vecteur d'échelle 2D ; c'est la conséquence de l'optimisation unidimensionnelle.

**Verdict : VALIDÉ AVEC RÉSERVES.** Même ODE, intégrateur, résidu, optimiseur, tolérances et fallbacks ; dimension spectrale et borne supérieure adaptées.

## 4. Reconstruction modale

`kh_sub_modal_fixedroot_v1_1.py`, lignes 28–37, vérifie les SHA du plan et du reconstructeur supersonique. Le reconstructeur partagé `solve_reconstruct_dense_supersonic_modes.py`, SHA-256 `ce5713e67e07e1284eccb2411407289f7a3871b9c55604b404d92afc3cb945c2`, est également présent byte-identique dans les archives supersoniques.

Pour chaque racine certifiée, les lignes 72–120 :

- exigent `c_r=0`, `0<=M<1`, `alpha>0`, `c_i>0` ;
- calculent une reconstruction nominale et une stricte, toutes deux DOP853 ;
- n'utilisent que la région numérique centrale et l'interpolent sur 241 points de `[-12,12]` ;
- reconstruisent `p_y=gamma p` ;
- comparent nominal et strict après un alignement complexe issu de la pression ;
- n'accèdent à aucune référence TEST.

Le cœur reconstruit `p` via l'intégrale de `q=Im(gamma)`, rattache les branches par le logarithme d'amplitude et vérifie des exposants far-field décroissants (`subsonic/provenance/KH_SUB_P4_PROVENANCE_20261212_V1/extracted/code/solve_reconstruct_dense_supersonic_modes.py`, lignes 101–327).

## 5. Séparation TEST / solveur / score

La séparation est désormais démontrée par code :

- `kh_sub_shooting_1d.py:218-234` exige exactement les colonnes `point_id,Mach,alpha,seed_ci`; toute colonne de référence rend l'entrée invalide ;
- `:243-251` écrit explicitement `reference_used_for_root_selection=False`, `modal_certification_performed=False`, `scientific_scoring_performed=False` ;
- `kh_sub_modal_fixedroot_v1_1.py:72-120` reconstruit uniquement depuis la racine ;
- `closeout.py:144-164,167-239` ne charge la référence que lors du scoring ultérieur ;
- `witness.py:73-120` réintègre des racines figées sans label TEST.

La réserve « fuite TEST possible dans le solveur subsonique » est donc **levée** pour les sources récupérées.

## 6. Réserves qui subsistent

1. L'archive place les sources exécutées à plat sous `extracted/code/`, tandis que leurs imports historiques utilisent `scripts.evaluation.*`. Le helper asymptotique exact, SHA `8f73f6377f6b7ae52316345f358f7446a0dd657ce540caad35295ee477af89ed`, existe dans le dépôt supersonique canonique, mais l'adaptateur d'import minimal mentionné dans la docstring du reconstructeur n'est pas un objet séparé du manifeste récupéré. L'inspection scientifique est complète ; un replay autonome demanderait un assemblage documenté, sans lien symbolique approximatif.
2. Les horaires et dépendances Python de l'environnement Jean Zay ne sont pas un lock logiciel complet.
3. La source elle-même indique que les huit checks C1 ne reproduisent pas « chaque aspect » du certificateur modal historique supersonique. La parité du noyau de reconstruction ne vaut pas identité des certificateurs.

## Décision

| Question | Décision |
|---|---|
| Authenticité des cinq sources | **VALIDÉ** |
| Cœur Riccati / DOP853 commun | **VALIDÉ** |
| Résidu complexe et TRF communs | **VALIDÉ AVEC RÉSERVES** — optimisation 1D |
| Fallbacks | **VALIDÉ** |
| Absence de labels TEST dans la recherche | **VALIDÉ** |
| Identité intégrale des solveurs | **NON DÉMONTRÉE** — adaptations explicites |
| Replay autonome depuis le seul dossier extrait | **VALIDÉ AVEC RÉSERVES** — imports historiques à réassembler |

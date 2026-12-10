# Audit de la méthodologie neuronale supersonique

**Statut :** audit documentaire et d’implémentation, 2026-12-10. Aucun entraînement, aucune inférence et aucun solveur n’ont été exécutés. Le repository subsonique n’a pas été modifié.

**Portée.** L’atlas final comprend 17 experts locaux et trois réalisations de leurs poids : `REFERENCE`, `SEED_2345` et `SEED_3456`. Les faits communs aux 51 modèles sont vérifiés dans `06_MANIFESTS/MODEL_REGISTRY.csv`, les 51 `resolved_config.json` et les sources archivées sous `02_PIPELINES/SHARED_DEPENDENCIES/objects/`. Les paramètres historiques non récupérés sont signalés comme tels.

## Résumé essentiel pour le corps principal

- L’inférence spectrale est une régression locale de `(alpha, M)` vers `(c_r,c_i)`. Elle n’utilise pas la variable `eta` du projet subsonique.
- Seize experts utilisent une représentation de Riccati `(kappa,q,log A)` et PINN_02 prédit directement `(Re p, Im p, Re p_y, Im p_y)` avec une dérivée interne mise à l’échelle.
- Chaque expert comporte un réseau spectral, deux sous-réseaux modaux et un gate interne. Le routage entre les 17 experts est une table déterministe figée, pas un routage doux de type mixture of experts.
- L’atlas de référence a été sélectionné pendant le développement avec REF2000. REF2000 est disjoint des 246 coordonnées classiques d’entraînement, mais ce n’est pas un jeu de validation vierge.
- Les critères d’acceptation sont cinq tests spectraux S5 et trois tests modaux S8. Ils testent l’accord aux références FIX1, pas la seule convergence numérique.

## A1. Formulation spectrale

### Entrées et transformations

Pour chaque domaine local `[alpha_min,alpha_max] x [M_min,M_max]`, les coordonnées sont normalisées par

`a = 2(alpha-alpha_min)/(alpha_max-alpha_min)-1`,

`m = 2(M-M_min)/(M_max-M_min)-1`.

Le réseau reçoit exactement `z_s=(a,a^2,a^3,m,m^2,a m)`. Source : `SpectralNet2D.forward` dans `02_PIPELINES/SHARED_DEPENDENCIES/objects/3ebb0362c92853c0d7bafcb3bab7a7b2c00c4a471d45765a0d289e1f675556f7/kh_supersonic_global_kappa_q_logamp.py`. **Statut : vérifié.**

Le MLP possède trois couches cachées `tanh`. La largeur standard est 96; PINN_01 utilise 144. La sortie brute a deux composantes. `build_mlp` applique une initialisation Xavier normale avec le gain `tanh`, des biais nuls, et un gain de sortie 0.25. Sources : `build_mlp`, `SpectralNet2D`, colonnes `spectral_width`, `spectral_depth` du registre. **Statut : vérifié pour les 51 modèles.**

### Sorties contraintes

Avec `r=(r_1,r_2)` :

`c_r = (c_r,min+c_r,max)/2 + (c_r,max-c_r,min)/2 tanh(r_1)`,

`c_i = c_i,floor + c_i,max sigmoid(r_2)`.

Tous les fichiers de configuration actifs donnent `c_r,min=-0.1`, `c_r,max=0.65`, `c_i,floor=1e-6`, `c_i,max=0.25`. La plage effective est donc `-0.1<c_r<0.65` et `1e-6<c_i<0.250001`; le champ nommé `ci_max` est une amplitude ajoutée au plancher, pas la borne supérieure absolue. La positivité de `c_i` est imposée par construction. **Statut : vérifié.**

La transformation dépend des bornes locales uniquement par la normalisation des entrées. Les bornes de sortie sont communes. Aucune transformation `eta` n’apparaît. **Contradiction à éviter :** ne pas transposer la paramétrisation spectrale subsonique.

### Taille

Le réseau spectral standard contient 19 490 paramètres; celui de PINN_01, 43 058. Ces nombres résultent directement des dimensions 6–96–96–96–2 et 6–144–144–144–2, biais inclus. **Statut : vérifié analytiquement à partir des architectures; aucun checkpoint n’a été chargé.**

## A2. Formulation modale

### Représentation Riccati — 16 experts

Les variables sont

`gamma=p_y/p=kappa+i q`, `kappa=d log|p|/dy`, `q=d arg(p)/dy`,

et `log_amp=log|p/p(0)|`. Le forward soustrait la valeur brute de `log_amp` à `xi=0`; il ne recentre ni `kappa` ni `q`. Source : `KHSupersonicGlobalPINN.forward`. **Statut : vérifié.**

La coordonnée compacte satisfait

`y=s xi/(1-xi^2)`, `dy/dxi=s(1+xi^2)/(1-xi^2)^2`, `s=3`, `|xi|<=0.985`.

Les entrées modales sont `x=xi/xi_max`, `a`, `m`, `a m`, puis `sin(pi k x)` et `cos(pi k x)` pour `k=1,...,12`, soit 28 entrées. Sources : `SpatialFourierEncoding.forward`, `ModalNet2D.forward_raw`, `xi_to_y`, `dy_dxi`. **Statut : vérifié.**

Chaque sous-réseau est un MLP `tanh` de profondeur 7, largeur 256 et sortie 3. Deux sous-réseaux, `low` et `high`, sont combinés. Chaque sous-réseau contient 402 947 paramètres; les deux en contiennent 805 894.

Pour reconstruire la pression sur le maillage d’évaluation ordonné `y_j`, le scorer calcule

`phi_j = integral_0^{y_j} q(y) dy`

par règle trapézoïdale cumulative et recentrage au point milieu, puis

`p_j=exp(clip(log_amp_j,-70,70)+i phi_j)`, `p'_j=p_j(kappa_j+i q_j)`.

Source : reconstruction du scorer `02_PIPELINES/SHARED_DEPENDENCIES/objects/9307c878db0c3b228f8f173036d6fc127be0787cd8a651b5a38505ac57b2344d/kh_sup_n120_composite_modal_s8_v1.py`. **Statut : vérifié pour l’évaluation S8.** Le clipping est une protection d’inférence/scoring, pas une définition de la cible d’entraînement.

### Représentation directe — PINN_02 uniquement

`ModalDirectNet2D` conserve le même encodeur, les deux sous-réseaux 28–256×7 et le gate, mais porte la sortie modale à quatre composantes. Dans la variante sélectionnée `p_scaled`, les deux premières sorties sont `Re p, Im p`; les deux dernières sont `Q=(p_y)/alpha`. Le forward rend la dérivée physique `p_y=alpha Q`. Source : `KHSupersonicDirectPINN` dans `02_PIPELINES/SHARED_DEPENDENCIES/objects/f98d134c0f81494ddd7ecef06f13cc2047221dbe9157183d60373943f9ad0049/kh_direct_model_v1.py`. **Statut : vérifié.**

La jauge impose `p(0)=1+0i` en soustrayant la pression brute au centre puis en ajoutant 1 à la partie réelle. La dérivée n’est pas recentrée. Les champs Riccati hérités et `alpha_split/alpha_gate_width` qui ne sont pas lus par ce chemin ne doivent pas être décrits comme pertes ou mécanismes actifs. **Statut : vérifié; voir aussi `09_ARTICLE_ASSETS/PINN02_ACTIVE_CONFIGURATION_AUDIT.md`.**

## A3. Architectures et mécanismes de combinaison

Le gate interne reçoit seulement `(a,m)`, passe par `2–32–32–1` avec `tanh`, puis `sigmoid`. Si `g` est sa sortie,

`h=(1-g)h_low+g h_high`.

Il combine les trois champs Riccati ou les quatre champs directs, point par point. Source : `KHSupersonicGlobalPINN._combine_modal_experts`. Le gate compte 1 185 paramètres. Le modèle standard compte donc 826 569 paramètres; PINN_01 850 137; PINN_02 direct 827 083. **Statut : vérifié analytiquement.**

Le terme « expert » a deux niveaux qu’il faut distinguer : 17 experts locaux dans l’atlas, chacun avec deux sous-réseaux modaux internes. Le routeur inter-experts est déterministe; seul le mélange intra-expert est doux. **Statut : vérifié.**

## A4. Contraintes physiques

### Riccati

Avec `U=tanh y`, `U_y=sech^2 y`, `d=U-c_r`, `U-c=d-i c_i` et `R=1-M^2(U-c)^2=R_r+iR_i`, le code forme

`t_r=kappa_y+kappa^2-q^2-alpha^2 R_r`,

`t_i=q_y+2 kappa q-alpha^2 R_i`,

`r_kappa=d t_r+c_i t_i-2U_y kappa`,

`r_q=d t_i-c_i t_r-2U_y q`,

`r_A=(log_amp)_y-kappa`.

Les dérivées par rapport à `xi` sont obtenues par autograd puis divisées par `dy/dxi`. Source : `riccati_regularized_residuals` dans `02_PIPELINES/SHARED_DEPENDENCIES/objects/0f4c059143191083f13b7cadf4279c609ed8d0a3ddd4d032f7eaf4a2bd8ed2e5/kh_supersonic_riccati_residual.py`. **Statut : vérifié.**

Les échelles, détachées du graphe, sont

`S_R=1+|d|sqrt(t_r^2+t_i^2+1e-14)+2|U_y|sqrt(kappa^2+q^2+1e-14)`,

`S_A=1+|kappa|`.

La perte physique moyenne utilise `(r_kappa/S_R)^2`, `(r_q/S_R)^2`, `(r_A/S_A)^2`. Aux deux extrémités, `kappa` et `q` sont comparés aux exposants asymptotiques de `asymptotic_riccati_gammas`; la racine est choisie par `principal_sqrt_positive_real`. Les pertes de bord ne sont pas divisées par `S_R`. Il n’existe aucune contrainte de parité ou de symétrie. **Statut : vérifié.**

Pondérations standard : Riccati réel 1, imaginaire 1, compatibilité amplitude 5, chaque bord 10, chacune des trois supervisions modales 1, spectre 50. Pour PINN_04, le poids spectral est porté à 200; cette modification de poids n’est toutefois pas sa seule exception spectrale, car la campagne ciblée remplace aussi les dénominateurs de normalisation comme détaillé en A5. Sources : `loss_weights_json` du registre, `compute_losses` et la campagne ciblée épinglée. **Statut : vérifié.**

### Directe

Le code pose `p` et `q_p=p_y` à la sortie, calcule `p_y` et `(q_p)_y` par autograd, puis

`r_comp=p_y-q_p`,

`r_ODE=(U-c)(q_p)_y-2U_y q_p-alpha^2(U-c)R p`.

Les échelles détachées sont `1+|p_y|+|q_p|` et `1+|U-c||(q_p)_y|+2|U_y||q_p|+alpha^2|U-c||R||p|`. Les bords imposent `p_y-gamma_infty p=0` aux deux côtés. Les poids actifs sont ODE réel/imaginaire 1, compatibilité 5, bords réel/imaginaire 10, pression/dérivée modales 1 et spectre 50. Source : `compute_losses` dans `02_PIPELINES/SHARED_DEPENDENCIES/objects/7b7aaf5e3591a95c958c265fa93f7b3a805da88ec1bb4e16e7e60bf436a08c27/kh_direct_training_v1.py`. **Statut : vérifié.**

## A5. Supervision classique

### Spectre

Pour chaque Mach local, le code utilise

`L_spec=MSE((c_r-c_r*)/s_r)+MSE((c_i-c_i*)/s_i)+0.25 MSE(log(c_i+1e-6)-log(c_i*+1e-6))`,

avec `s_r=max(range(c_r*),0.05)` et `s_i=max(range(c_i*),0.02)`. Source : `load_spectral_targets`, `spectral_loss`. La supervision logarithmique stabilise les faibles `c_i`; elle ne remplace pas la supervision linéaire. **Statut : vérifié.**

**Exception PINN_04 (`P04_SPEC`).** La campagne finale ciblée injecte, dans le processus d’entraînement, une fonction `spectral_loss_new` utilisée au préfit spectral et à l’étape conjointe. Elle conserve le terme logarithmique et son coefficient 0.25, mais remplace les échelles globales précédentes par des dénominateurs dépendant de chaque cible :

`d_r=clamp(|c_r*|,0.05,0.10)`, `d_i=clamp(|c_i*|,0.05,0.10)`,

`L_spec^P04=MSE((c_r-c_r*)/d_r)+MSE((c_i-c_i*)/d_i)+0.25 MSE(log(c_i+1e-6)-log(c_i*+1e-6))`.

Le multiplicateur externe de cette perte passe simultanément de 50 à 200. La copie `02_PIPELINES/REFERENCE/PINN_04/trainer.py` conserve la fonction historique standard parce que le remplacement a lieu dynamiquement (`trainer.spectral_loss = spectral_loss_new`) dans `02_PIPELINES/SHARED_DEPENDENCIES/objects/b17e9cbfa97e77688523654d32489e57efbf9d33f66f50fc93ee0f178b56a2bb/campaign.py`, dont le SHA-256 est confirmé par `08_RUNTIME/WORK/KH_SUP_FINAL_TARGETED_SUB2SUP_V1_20261207/PLAN.json`. Il serait donc incorrect de décrire PINN_04 comme une simple variante de poids spectral. **Statut : vérifié dans la campagne exécutée et sa provenance épinglée.**

### Modes Riccati

Chaque mode complet fournit 128 positions déterministes, uniformément indexées sur les points disponibles dans `|y|<=40`. Les cibles sont `kappa`, `q`, `log|p/p(0)|`; le masque d’amplitude impose `log_amp>-12`. Les écarts sont divisés par `max(std(kappa),0.02)`, `max(std(q),0.02)` et `max(std(log_amp masque),0.5)`. Source : `n160_modal_loader.py`, fonctions `load_all_modal_targets` et `compute_modal_supervision`. **Statut : vérifié pour les pipelines sélectionnés.**

### Mode direct

Les mêmes 128 positions et la même jauge complexe sont utilisées. La dérivée cible est reconstruite par `p_y=p(kappa+i q)`. Les RMS complexes ont des planchers 0.10 pour `p` et 0.02 pour `p_y`; le masque reste `log_amp>-12`. Source : `load_all_modal_targets`, `compute_modal_supervision` dans `02_PIPELINES/SHARED_DEPENDENCIES/objects/7b7aaf5e3591a95c958c265fa93f7b3a805da88ec1bb4e16e7e60bf436a08c27/kh_direct_training_v1.py`. **Statut : vérifié.**

Le contrat triplet est respecté : `c_r`, `c_i` et le mode proviennent des mêmes coordonnées classiques complètes. Le registre compte 358 allocations locales pour 246 coordonnées uniques. Il n’existe pas d’ancre purement spectrale comptée comme mode complet. **Statut : vérifié dans le registre et les loaders.**

## A6. Construction de l’atlas et routage

Les 17 rectangles couvrent des sous-domaines de `1<=M<=2` et environ `0.04695<=alpha<=0.36`, avec recouvrements. Le détail exact de chaque rectangle et de ses 12 à 40 ancres est dans `06_MANIFESTS/MODEL_REGISTRY.csv`. Les bornes ont été adaptées aux régions de développement; le repository ne contient pas une règle algorithmique unique prouvant que ces dimensions sont optimales. **Statut : géométrie vérifiée; critère causal/optimal non établi.**

Les 246 coordonnées classiques uniques, 358 allocations et zéro intersection exacte avec les 2 000 coordonnées FIX1 sont certifiés par les manifestes. Le domaine spatial neural est commun : `|xi|<=0.985`, soit un domaine `y` compactifié non borné analytiquement mais tronqué numériquement à la valeur correspondante. **Statut : vérifié.**

Le benchmark final ne choisit pas dynamiquement l’expert le plus proche. `03_REFERENCES/FIXED_ROUTING_2000.csv`, copié depuis `08_RUNTIME/WORK/KH_SUP_COMPOSITE_1912_DEV_V3_20261201/POINTWISE_2000_DEV_COMPOSITE_1912_V3.csv`, donne directement l’expert et le checkpoint de chaque `target_id`. L’évaluateur vérifie identifiant, coordonnées et checkpoint puis applique cette table. Effectifs : 38, 32, 6, 27, 49, 176, 178, 153, 231, 61, 56, 115, 271, 235, 153, 107, 112 pour PINN_01 à PINN_17. **Statut : vérifié.**

Le rapport `REPORT_1912_DEV_V3.json` marque explicitement `POSTHOC_REF2000_DEVELOPMENT_ONLY`: des remplacements ciblés ont été choisis après scoring sur REF2000. Les règles générales d’éligibilité, métrique géométrique, égalités et fallback d’un routeur réutilisable ne sont donc pas applicables au benchmark final et ne sont pas complètement récupérées. **Contradiction documentaire :** décrire une table figée post hoc, pas un routeur géométrique autonome.

## A7. Entraînement et optimisation

Trois étapes sont codées : (1) pré-entraînement spectral, réseau modal gelé; (2) physique + supervision modale, spectre gelé; (3) entraînement conjoint. Les valeurs propres présentes dans les résidus sont toujours celles prédites par le réseau spectral courant, pas une interpolation classique injectée. Optimiseur : Adam. Aucune scheduler ni opération `clip_grad_norm_` n’est présente dans les trainers sélectionnés. **Statut : vérifié.**

Le protocole standard récupéré est 2 000 / 4 000 / 4 000 itérations, avec LR spectral/modal/joint-spectral/joint-modal `2e-4/1e-4/5e-5/5e-5`. Exceptions de la réalisation REFERENCE :

| Expert | Modification retenue | Étapes | LR |
|---|---|---|---|
| PINN_01 | largeur spectrale 144 | 2000/4000/4000 | `1.5e-4/1.5e-4/4e-5/7e-5` |
| PINN_02 | représentation directe `p_scaled` | historique exact non récupéré | non récupéré |
| PINN_04 | perte spectrale à dénominateurs pointwise bornés, poids 200, préfit plus long | 6000/4000/4000 | standard |
| PINN_05 | LR conjoint réduit | 2000/4000/4000 | `2e-4/1e-4/2.5e-5/2.5e-5` |
| PINN_07 | LR conjoint 0.75× | 2000/4000/4000 | `2e-4/1e-4/3.75e-5/3.75e-5` |
| PINN_16 | baseline historique seed 12354 | historique exact non récupéré | non récupéré |

Sources : les `TRAINING_PIPELINE.json` concernés. Les nouvelles réalisations 2345 et 3456 utilisent le protocole standard enregistré, y compris pour PINN_02/PINN_16; il ne faut pas le rétroattribuer aux checkpoints historiques REFERENCE. **Statut : vérifié avec lacune historique explicite.**

Les defaults actifs sont 1 024 collocations intérieures et 96 valeurs de bord. L’échantillonnage intérieur mélange 40% uniforme global en `xi`, 25% centre `y~N(0,1.5)`, 25% autour de `atanh(clip(c_r,-0.98,0.98))` avec écart 0.75 et 10% dans les queues. `alpha` est uniforme dans le rectangle; les `c_r` guidant le point critique sont détachés. Le bord utilise un `linspace` en alpha. Source : `sample_interior`, arguments `--n-interior/--n-boundary`. **Statut : vérifié comme configuration exécutée standard; pour PINN_02 historique, 1024/96 est documenté dans la commande récupérée mais le schedule exact reste non certifié.**

Les checkpoints sont choisis au minimum de la perte d’entraînement de l’étape, puis des candidats ont été comparés sur le benchmark de développement. Ce n’est pas une sélection sur holdout vierge. PINN_16 présente une incohérence : un `checkpoint_selection.json` historique mentionne `best_joint_checkpoint.pt`, tandis que le registre/pipeline final et le SHA du fichier sélectionné pointent sur `final_checkpoint.pt`; le SHA final du registre fait autorité pour l’atlas publié. **Statut : contradiction documentée.**

## A8. Chaînes d’inférence et shooting

### Direct PINN

`target_id -> FIXED_ROUTING_2000 -> checkpoint local -> (c_r,c_i) -> champs modaux -> reconstruction p,p_y -> S5/S8`. Aucun solveur classique n’intervient. **Statut : vérifié dans `evaluate_v3.py`.**

### PINN-seeded shooting

Le même atlas fournit seulement la graine spectrale. Les champs modaux neuronaux ne sont pas transmis au solveur. La graine peut être projetée dans les bornes admissibles; 36, 37 et 45 projections sont enregistrées pour les trois campagnes. Le solveur cherche une racine complexe du mismatch Riccati, puis reconstruit le mode classiquement. Les cinq réglages successifs sont `nominal`, `strict_L30`, `strict_L40`, `strict_L30_y0p5`, `strict_L30_y1p5`. Source : `06_MANIFESTS/BENCHMARK_DESIGN_CLARIFICATION.md`, `p1_riccati_physical_v1.py`. **Statut : vérifié.**

### Random shooting

Seeds de campagne : 11939, 24471, 39077. Pour chaque famille/seed/target, le RNG NumPy reçoit l’entier little-endian formé par les huit premiers octets de SHA-256 de `S4AB_4METHODS_V1|<family>|<campaign_seed>|<target_id>`. `c_r^0~U[0.02,0.60]`; `log c_i^0~U[log 1e-4,log 0.15]`. Les paramètres communs incluent DOP853, tolérance racine `1e-8`, `c_i` dans `[1e-12,0.20]`, demi-largeur `c_r=0.20`, `max_nfev=100`. **Statut : réglages exécutés récupérés depuis les sources épinglées; le manifeste historique conserve des placeholders.**

Dans les 12 000 tentatives, `reference_used_for_root_selection=False`. FIX1 sert uniquement au scoring après calcul. Convergence de l’optimiseur, racine acceptée, reconstruction certifiée, S5, S8 et succès conjoint sont des états distincts. **Statut : vérifié.**

## A9. Protocole d’évaluation

### S5 spectral

Les cinq conditions, toutes nécessaires, sont :

1. `|Delta c_r|<=0.01`;
2. `|Delta c_r|/max(|c_r*|,0.05)<=0.10`;
3. `|Delta c_i|<=0.01`;
4. `|Delta c_i|/max(|c_i*|,0.05)<=0.10`;
5. `alpha |Delta c_i|<=0.002`.

Source : `08_RUNTIME/WORK/KH_SUP_COMPOSITE17_FIX1_EVAL_V3_20261207/evaluate_v3.py`. **Statut : vérifié.** Les violations sont non exclusives; seules leurs signatures complètes forment une partition.

### S8 modal

La référence stricte est interpolée linéairement sur 241 points `y in [-12,12]`. Le masque conserve `|p*|>=0.02 max(|p*|)` où le maximum est pris sur le mode de référence complet; au moins 32 points sont requis. Le champ prédit est aligné par

`a=<p_pred,p_ref>/<p_pred,p_pred>`,

avec `vdot`, donc conjugaison du premier argument. Les overlaps sont `|<x,z>|/(||x|| ||z||)`. S8 exige `||a p_pred-p_ref||/||p_ref||<=0.35`, overlap pression `>=0.90`, overlap dérivée `>=0.80`. **Statut : vérifié.**

La base pointwise conserve `p_rel_l2`, `p_overlap`, `dp_overlap` et `mask_n`. Elle ne conserve pas d’erreur relative L2 de la dérivée. Ce résultat demandé est donc **non établi sans nouvelle inférence**, interdite ici.

## Informations à réserver au Supplementary Material

- Les 17 rectangles, seeds, SHA, nombres d’ancres et pondérations : `06_MANIFESTS/MODEL_REGISTRY.csv`.
- Les 128 positions par ancre, planchers de normalisation et masques.
- Les cinq fallbacks de shooting et paramètres de tolérance.
- Les 51 effectifs de paramètres analytiques et détails des schedules.
- Le statut post hoc de la table de routage et la contradiction PINN_16.

## Contradictions et limites documentaires

1. Le champ `ci_max` n’est pas la borne supérieure finale; la sortie maximale est `ci_floor+ci_max`.
2. Le registre générique de PINN_02 conserve des noms de poids Riccati, mais le trainer actif utilise `direct_loss_weights`.
3. PINN_02 et PINN_16 REFERENCE n’ont pas de schedule historique complet certifié.
4. Le routeur final n’est pas déductible des rectangles : c’est une table sélectionnée sur REF2000.
5. Le choix de checkpoint PINN_16 est contradictoire dans une pièce historique; le SHA du registre final est l’identité opérationnelle.
6. La dérivée modale n’a pas d’erreur relative L2 archivée, seulement un overlap.

# Audit scientifique définitif - Section 4.1 P1/P2

Date de l'audit : 2026-11-25  
Périmètre : expériences P1 et P2 destinées à l'article, sans nouvel entraînement, shooting ou passage de modèle.  
Décision : **READY FOR PUBLICATION DRAFT**. Le dernier blocage graphique de la figure P2 a été corrigé et contrôlé sur les rendus PDF et PNG.

## 1. Résultat exécutif

L'implémentation historique exacte de P1/P2 a été retrouvée dans le dépôt de thèse. Les quinze checkpoints article sont bien les cinq `model_best.pt` de P1 physics-only, les cinq de P2 physics-only et les cinq de P2 hybride. Leurs SHA256 concordent avec les manifests du dépôt de publication.

Le résultat le plus important pour la rédaction est le suivant :

- P1 et P2 physics-only n'utilisent aucune valeur propre ni aucun mode classique dans les mises à jour de paramètres ;
- P2 hybride ajoute simultanément une supervision spectrale et une supervision modale de Riccati sur quatre nombres d'onde ;
- le mécanisme historique de sélection est mixte : la perte d'entraînement est candidate à chaque epoch, tandis qu'un score d'audit contenant des références classiques est candidat à l'epoch 1 puis tous les 100 epochs ;
- les quinze checkpoints effectivement retenus correspondent tous à des epochs non auditées et ont donc été retenus par un minimum strict de la perte d'entraînement, pas par le score classique ;
- les évaluations finales présentées ici chargent exclusivement ces quinze checkpoints et utilisent une grille de onze nombres d'onde pour P2.

Le terme « validation indépendante » doit toutefois être évité : les références de sélection et d'évaluation appartiennent à la même famille classique, et les onze nombres d'onde d'évaluation appartiennent à la grille spectrale d'audit. La validation modale finale emploie une reconstruction distincte et des métriques clairement définies, mais elle n'est pas un jeu externe aveugle.

Le dernier blocage éditorial a été levé le 2026-11-25 : les variantes P2 article et dépôt placent désormais une légende partagée sous les panneaux, avec une marge distincte des labels $\alpha$. L'empreinte des artistes scientifiques avant et après adaptation est identique (`602083ccb95bdb7c03cce34e0440a4a1ae07a30921c03ada854e5e905112e546`).

## 2. Hiérarchie des preuves

Les conclusions reposent, par ordre de priorité, sur :

1. le code historique exact du modèle, du résidu et de l'entraîneur ;
2. les lanceurs figés P1/P2 et les quinze historiques d'entraînement ;
3. les quinze checkpoints et leurs SHA256 ;
4. le validateur modal final et ses 115 lignes figées ;
5. les figures article rendues et inspectées visuellement ;
6. les audits antérieurs, utilisés seulement comme sources secondaires.

Cette récupération corrige une limite des audits antérieurs qui indiquaient que le trainer exact n'était plus disponible. Ces audits ne sont pas modifiés ; le présent document les remplace pour la Section 4.1.

### Sources primaires historiques

- Entraîneur : `/Users/emma.grospellier/Thèse/Compressible_Kelvin_Helmholtz_eigenvalues_eigenmodes_with_PINNs/Part_I/code/src/training/kh_subsonic_trainer.py`, SHA256 `20a7b2131711fbce8f66fc7a58de79ab34b02238dbfa0fd8c9351ddc60444c5c`.
- Modèle : `/Users/emma.grospellier/Thèse/Compressible_Kelvin_Helmholtz_eigenvalues_eigenmodes_with_PINNs/Part_I/code/src/models/kh_subsonic_pinn.py`, SHA256 `53cd8296e5de062adabbc4bbb04d8c57fb64f120b9ae14e61af99640b5dd2e50`.
- Résidu : `/Users/emma.grospellier/Thèse/Compressible_Kelvin_Helmholtz_eigenvalues_eigenmodes_with_PINNs/Part_I/code/src/physics/kh_subsonic_residual.py`, SHA256 `fe2de0e535fe47a4b122c23694b202f627eb3f51ed87732decf426906073b588`.
- Lanceur P1 : `results/p1/fixed_M_alpha_snapshot/frozen_campaign/run_p1_single_point_physics_only_20k.py`, lignes 24-146, SHA256 `f917fa3283866be6a5ba771529b4c9fcf72f051d89595bf6b4025543163fe35d`.
- Lanceur P2 : `results/p2/fixed_M_alpha_sweep_snapshot/frozen_campaign/run_p2_fixed_mach_alpha_sweep.py`, lignes 30-340, SHA256 `83e44713cf23554936430a34dbf722d4735fb811dfef4e20bf6412a6da47444a`.

## 3. Formulation commune

### 3.1 Problème physique et variable modale

Les expériences utilisent le profil de base nondimensionnel

\[
U(y)=\tanh y,
\]

avec une vitesse de phase temporelle purement imaginaire (c=i c_i). Le réseau spectral prédit le scalaire positif (c_i). Le réseau modal prédit le champ de Riccati complexe

\[
\gamma(y)=\frac{p_y}{p}=\kappa(y)+i q_R(y).
\]

Le domaine infini est compactifié par

\[
y(\xi)=\frac{L\xi}{1-\xi^2+10^{-8}},\qquad L=3,
\]

où (L) est fixe. Les dérivées en (y) sont obtenues par différentiation automatique en (\xi), puis division par (dy/d\xi). Ces éléments sont codés dans le résidu historique, lignes 9-72 et 216-263.

Le résidu imposé est

\[
\mathcal R_\gamma=
\gamma_y+\gamma^2-
\frac{2U_y}{U-c}\gamma-
\alpha^2\left[1-M^2(U-c)^2\right].
\]

Aux limites, les cibles asymptotiques sont

\[
\gamma_- = +\alpha\sqrt{1-M^2(-1-c)^2},\qquad
\gamma_+ = -\alpha\sqrt{1-M^2(1-c)^2},
\]

avec la racine principale. La pression utilisée pour l'évaluation est reconstruite par intégration de (\gamma), avec la jauge (p(0)=1).

### 3.2 Architecture

Le réseau modal est un mélange déterministe de deux MLP, séparés par le seuil (\alpha=0.4). Chaque expert reçoit (\xi) et (\alpha) normalisé, possède quatre couches cachées de largeur 160 avec activation `tanh`, et produit (\kappa) et (q_R). Aucun encodage de Fourier et aucune symétrie explicite ne sont appliqués.

Le réseau spectral reçoit (\alpha) normalisé, utilise deux couches cachées de largeur 80, puis une sortie positive de type softplus. Pour P1, la plage de nombres d'onde est dégénérée à (\alpha=0.5), si bien que l'entrée spectrale normalisée est constante.

Preuve : modèle historique, lignes 47-204 ; configurations P1/P2 dans les deux lanceurs figés.

### 3.3 Fonction de perte active

Pour P1, la perte active est

\[
\mathcal L_{P1}=\mathcal L_{PDE}
+10\mathcal L_{BC,\kappa}
+20\mathcal L_{BC,q}
+5\mathcal L_{center}
+2\mathcal L_{peak}
+2\mathcal L_{band,\kappa}
+8\mathcal L_{band,q}
+0.5\mathcal L_{c_i,smooth}.
\]

Le terme de lissage spectral est configuré mais structurellement nul dans P1, car tous les échantillons ont le même (\alpha=0.5). Pour P2 physics-only, la même perte est utilisée sans lissage spectral. Pour P2 hybride,

\[
\mathcal L_{P2,hybrid}=\mathcal L_{P2,physics}
+5\mathcal L_{c_i,sup}
+\mathcal L_{\gamma,sup}.
\]

Les composantes physiques sont : résidu de Riccati intérieur, conditions asymptotiques séparées sur (\kappa) et (q_R), ancrage (\kappa(0)=0), pénalité de pente au centre et bandes asymptotiques. Les paramètres spectraux et modaux sont optimisés conjointement par Adam ; il ne s'agit pas de deux entraînements indépendants.

Les paramètres numériques communs sont : 20 000 epochs, taux d'apprentissage $10^{-3}$, clipping de la norme du gradient à 1, 512 points intérieurs, 64 points de bord par côté et graines 1234, 2345, 3456, 4567, 5678. Les 512 points intérieurs sont tirés dans $\xi\in[-0.3,0.3]$, car la fraction centrale vaut 1.

La reconstruction de pression emploie une intégration trapézoïdale depuis le centre et borne l'exposant réel à l'intervalle [-20,20] pour la stabilité numérique. Les pertes de bord utilisent 64 points par côté à $\xi=\pm0.995$ ; les bandes asymptotiques utilisent 32 points par côté entre $|\xi|=0.94$ et 0.995. Les lanceurs activent le mode déterministe. Aucun terme de shooting n'est actif dans la fonction de perte.

### 3.4 Répartition recommandée entre article et supplément

Corps principal : objectif de P1/P2, variables $c_i$ et $\gamma$, équation de Riccati, caractère physics-only ou hybride, quatre ancres P2, optimisation conjointe, cinq graines, règle de sélection, populations et résultats spectraux/modaux.

Supplementary Material : largeurs et profondeurs exactes des MLP, seuil des deux experts, transformation compacte complète, décomposition de tous les termes de bord et du centre, pondérations détaillées, nombres de collocation, masques spatiaux, score d'audit complet et SHA256 des quinze checkpoints.

## 4. Protocoles expérimentaux

### 4.1 P1 physics-only

- (M=0.5), (\alpha=0.5).
- Cinq initialisations aléatoires appariées aux cinq graines.
- Aucune valeur propre classique ni aucun mode classique n'intervient dans la fonction de perte ni dans les mises à jour de paramètres.
- La solution classique sert à l'audit périodique et à l'évaluation finale.

Formulation article autorisée :

> Five physics-only runs were trained at (M=0.5) and (\alpha=0.5) from independent random initializations. No classical eigenvalue or eigenmode entered the parameter updates; the classical shooting solution was used for monitoring and final evaluation.

### 4.2 P2 physics-only

- (M=0.5), (\alpha\in[0.1,0.8]).
- Cinq graines identiques à P1.
- Aucune supervision classique active dans la perte, même si les caches classiques et les positions d'ancrage existent dans la configuration.

### 4.3 P2 hybride

Les quatre ancres de supervision sont

\[
\alpha\in\{0.1,0.287,0.52,0.8\}.
\]

La supervision spectrale est la moyenne des carrés ( (c_i^{pred}-c_i^{ref})^2 ) sur ces quatre ancres. La supervision modale utilise 97 points uniformes en (\xi\in[-0.98,0.98]) par ancre et compare (\kappa) et (q_R) sur le masque

\[
|p_{ref}|\ge 0.15\max |p_{ref}|.
\]

Chaque ancre a le même poids. La perte modale d'une ancre est la demi-somme des MSE sur (\kappa) et (q_R), puis la moyenne est prise sur les quatre ancres. La supervision spectrale et la supervision modale sont donc toutes deux actives à chaque epoch.

Formulation article autorisée :

> The hybrid protocol added both eigenvalue and Riccati-field supervision at four wavenumbers, while retaining the same physics-based residual and asymptotic constraints as the physics-only protocol.

## 5. Sélection exacte des quinze modèles

### 5.1 Algorithme historique

Le gestionnaire du meilleur état initialise le meilleur score à (+\infty) et remplace l'état seulement si le nouveau score est strictement inférieur. Un candidat est examiné à chaque epoch :

- à l'epoch 1 puis tous les 100 epochs, le candidat est le score d'audit post-mise-à-jour ;
- aux autres epochs, le candidat est la perte totale d'entraînement calculée avant la mise à jour de paramètres.

Le score d'audit est

\[
S=10E_{c_i}+E_{env}+0.5E_{phase}+0.25E_{peak},
\]

où le coefficient de l'erreur directe de pression est nul. Les termes de nature et d'échelle différentes sont additionnés sans normalisation supplémentaire. Le checkpoint est écrit immédiatement à chaque amélioration. Les snapshots terminaux et périodiques sont distincts.

Les métriques d'audit sont définies ainsi :

- $E_{c_i}$ est la moyenne des erreurs absolues de $c_i$ sur la grille spectrale d'audit ;
- $E_{env}=\lVert |p_{pred}|-|p_{ref}|\rVert_2/\lVert |p_{ref}|\rVert_2$ ;
- $E_{phase}=\sqrt{\operatorname{mean}(\Delta\phi_{wrap}^2)}/\pi$, sur le masque $|p_{ref}|\ge0.15\max|p_{ref}|$ ;
- $E_{peak}=|y_{\max |p_{pred}|}-y_{\max |p_{ref}|}|$.

Une erreur directe relative de pression est également calculée mais son coefficient dans le score est nul. Les pressions d'audit sont ancrées par $p(0)=1$, interpolées sur une grille commune, puis comparées. Preuve : entraîneur historique, lignes 1149-1269.

Population de référence de sélection :

- P1 charge un cache de 121 entrées dégénérées à $\alpha=0.5$, utilise 31 entrées spectrales dégénérées et 11 entrées modales dégénérées, chaque mode étant représenté sur 801 points ;
- P2 charge 121 références uniformes sur $[0.1,0.8]$, utilise 31 nombres d'onde uniformes pour l'audit spectral et 11 pour l'audit modal ;
- la grille modale P2 est biaisée vers les petits nombres d'onde : 0.1000, 0.12143, 0.14286, 0.16429, 0.18571, 0.20714, 0.22857, 0.2500, 0.43333, 0.61667 et 0.8000.

La grille finale uniforme de onze points est entièrement incluse dans la grille spectrale d'audit à 31 points. Pour la partie modale, seuls 0.1 et 0.8 se recouvrent exactement avec la grille modale d'audit.

Preuve : entraîneur historique, lignes 233-243, 1211-1269 et 2172-2245.

### 5.2 Epochs effectivement retenues

La concordance a été vérifiée entre la sortie spectrale de chaque checkpoint et la colonne `ci_mid` de son historique. Les quinze gagnants se trouvent à des epochs non multiples de 100 ; leur métrique enregistrée est exactement la perte totale.

| Protocole | Seed | Epoch retenue | Base effective de sélection |
|---|---:|---:|---|
| P1 physics-only | 1234 | 19814 | perte totale d'entraînement |
| P1 physics-only | 2345 | 14546 | perte totale d'entraînement |
| P1 physics-only | 3456 | 15323 | perte totale d'entraînement |
| P1 physics-only | 4567 | 19515 | perte totale d'entraînement |
| P1 physics-only | 5678 | 18457 | perte totale d'entraînement |
| P2 physics-only | 1234 | 19566 | perte totale d'entraînement |
| P2 physics-only | 2345 | 19404 | perte totale d'entraînement |
| P2 physics-only | 3456 | 19549 | perte totale d'entraînement |
| P2 physics-only | 4567 | 18798 | perte totale d'entraînement |
| P2 physics-only | 5678 | 19840 | perte totale d'entraînement |
| P2 hybride | 1234 | 19371 | perte totale d'entraînement |
| P2 hybride | 2345 | 19489 | perte totale d'entraînement |
| P2 hybride | 3456 | 19917 | perte totale d'entraînement |
| P2 hybride | 4567 | 19244 | perte totale d'entraînement |
| P2 hybride | 5678 | 19944 | perte totale d'entraînement |

Conclusion de sélection : il serait faux d'écrire que le système historique de sélection ignorait toujours les références classiques. Il est exact d'écrire que **les quinze états finalement retenus ont tous été sélectionnés sur la perte d'entraînement**, car aucun gagnant final ne provient d'une epoch d'audit.

Formulation article autorisée :

> The retained parameters were selected as strict improvements of the training objective along each trajectory. Although classical-reference diagnostics were evaluated periodically for monitoring, none of the fifteen final retained states originated from those audit epochs.

## 6. Métriques finales et populations

Les définitions formelles complètes figurent dans `ARTICLE_P1_P2_METRIC_DEFINITIONS.tex`.

### 6.1 Population

- P1 : 5 évaluations, une par graine, à (M=0.5,\alpha=0.5).
- P2 physics-only : 55 évaluations = 5 graines × 11 nombres d'onde.
- P2 hybride : 55 évaluations sur les mêmes couples `(seed, alpha)`.
- Grille P2 : (\alpha=0.10,0.17,0.24,0.31,0.38,0.45,0.52,0.59,0.66,0.73,0.80).
- Huit valeurs ne sont pas des ancres directes de la perte hybride : 0.17, 0.24, 0.31, 0.38, 0.45, 0.59, 0.66, 0.73.

L'ancre 0.287 n'appartient pas à la grille finale de onze points. Les valeurs 0.10, 0.52 et 0.80 sont à la fois des ancres et des points d'évaluation.

### 6.2 Définitions

- Erreur spectrale : (E_{c_i}=|c_i^{pred}-c_i^{ref}|), différence absolue nondimensionnelle, pas un pourcentage.
- Erreur de pression : erreur relative (L^2) après application du scalaire complexe optimal alignant la pression prédite sur la référence.
- Erreur de Riccati : erreur relative (L^2) directe sur (\gamma), sur le domaine commun.
- Le validateur utilise 801 points en (\xi\in[-0.95,0.95]), reconstruit (p) avec (p(0)=1), puis restreint les comparaisons au domaine commun avec la référence classique.

Les moyennes, médianes, écarts-types et maxima sont descriptifs. Les écarts-types rapportés sont des écarts-types d'échantillon. Aucun test d'hypothèse ni intervalle de confiance n'est revendiqué.

## 7. Résultats P1

La valeur classique est (c_i^{ref}=0.2673259130218137).

| Seed | (c_i^{pred}) | (E_{c_i}) | (E_p) | (E_\gamma) |
|---:|---:|---:|---:|---:|
| 1234 | 0.2525324821 | 0.0147934309 | 0.0166332453 | 0.0511692387 |
| 2345 | 0.2568825185 | 0.0104433945 | 0.0079797551 | 0.0261500309 |
| 3456 | 0.2620120943 | 0.0053138188 | 0.0214505782 | 0.0643886476 |
| 4567 | 0.2533472180 | 0.0139786950 | 0.0162908490 | 0.0508343980 |
| 5678 | 0.2562626898 | 0.0110632232 | 0.0090476547 | 0.0295092043 |
| **Moyenne** | - | **0.0111185125** | **0.0142804164** | **0.0444103039** |
| **Écart-type** | - | **0.0037362742** | **0.0056583785** | **0.0161366566** |

Les cinq trajectoires passent à moins de (5\times10^{-3}) de la valeur classique au moins une fois. Deux trajectoires descendent sous (10^{-4}) : seed 2345 à l'epoch 17000 ((8.03\times10^{-5})) et seed 4567 à l'epoch 6400 ((5.286\times10^{-5})). Ces minima de trajectoire ne sont pas les checkpoints article.

Observation démontrée : la formulation physics-only peut approcher la paire propre ciblée sans supervision classique active, mais l'approximation spectrale n'est pas stabilisée uniformément au cours de l'optimisation.

Interprétation interdite : ces cinq essais ne démontrent pas une incapacité intrinsèque des PINNs physics-only à résoudre le problème.

## 8. Résultats P2

### 8.1 Agrégats sur les 55 évaluations de chaque protocole

| Métrique | Protocole | Moyenne | Médiane | Écart-type | Maximum |
|---|---|---:|---:|---:|---:|
| (E_{c_i}) | physics-only | 0.0241856629 | 0.0221600972 | 0.0162884386 | 0.0587769041 |
| (E_{c_i}) | hybride | 0.0029262713 | 0.0017310096 | 0.0030006589 | 0.0113489092 |
| (E_p) | physics-only | 0.0264089526 | 0.0233430051 | 0.0115800509 | 0.0539401283 |
| (E_p) | hybride | 0.0050973076 | 0.0044267263 | 0.0030582437 | 0.0161257635 |
| (E_\gamma) | physics-only | 0.0971130679 | 0.0894434326 | 0.0559991067 | 0.2780260591 |
| (E_\gamma) | hybride | 0.0222647355 | 0.0161995079 | 0.0140467782 | 0.0629961091 |

### 8.2 Comparaison appariée

Sur les 55 couples `(seed, alpha)`, l'hybride a une erreur plus faible :

- dans 50/55 cas pour (E_{c_i}), différence moyenne hybride moins physics-only = -0.0212593916 ;
- dans 55/55 cas pour (E_p), différence moyenne = -0.0213116451 ;
- dans 55/55 cas pour (E_\gamma), différence moyenne = -0.0748483323.

Il s'agit de comparaisons descriptives appariées, sans test d'hypothèse.

### 8.3 Points non directement supervisés

Sur les huit nombres d'onde qui ne sont pas des ancres directes, soit 40 évaluations par protocole :

| Métrique | Protocole | Moyenne | Médiane | Écart-type | Maximum |
|---|---|---:|---:|---:|---:|
| (E_{c_i}) | physics-only | 0.0210789167 | 0.0195805754 | 0.0141105082 | 0.0514756130 |
| (E_{c_i}) | hybride | 0.0038705085 | 0.0029501567 | 0.0030113325 | 0.0113489092 |
| (E_p) | physics-only | 0.0282370822 | 0.0302746614 | 0.0122193755 | 0.0539401283 |
| (E_p) | hybride | 0.0053207558 | 0.0046670559 | 0.0031061322 | 0.0161257635 |
| (E_\gamma) | physics-only | 0.1017297815 | 0.1053152118 | 0.0552593307 | 0.2514375066 |
| (E_\gamma) | hybride | 0.0224164210 | 0.0175988057 | 0.0126115123 | 0.0552827435 |

Ces résultats autorisent la formulation « at evaluation wavenumbers not directly used as supervision anchors ». Ils n'autorisent pas « independent held-out generalization », car ces nombres d'onde appartiennent à la grille spectrale d'audit classique utilisée pendant l'entraînement.

Enfin, P2 hybride introduit simultanément la supervision spectrale et modale. Les données démontrent l'amélioration du protocole combiné ; elles ne permettent pas d'attribuer séparément un effet causal à l'une ou l'autre supervision.

## 9. Figures auditées

### P1

- Article : `figures/article/p1_seed_sensitivity_article.pdf`.
- Dépôt : `figures/main/p1_seed_sensitivity.pdf`.

La variante article est sans titre, comporte deux panneaux lisibles et place les légendes sous les panneaux. Le panneau (a) compare les cinq prédictions retenues à la référence classique. Le panneau (b) distingue le minimum spectral observé le long de chaque trajectoire de l'erreur du modèle retenu. La formulation « closest trajectory value » doit être comprise comme l'erreur absolue minimale ; la légende fournie dans le fichier TeX l'explicite.

Sources exactes : `P1_FROZEN_2026-09-24_trajectory.csv` pour les minima de trajectoire et `P12_BEST_MODAL_INDEPENDENT_115.csv` filtré sur P1 pour les cinq états retenus. Axe horizontal : seed. Panneau (a) : $c_i$ prédit, référence classique noire et points PINN roses. Panneau (b) : $|\Delta c_i|$ logarithmique, losanges roses pour les minima de trajectoire, cercles rose foncé pour les états retenus et segments gris reliant la même graine. Il n'y a ni meilleure graine choisie ni agrégation cachée.

### P2

- Article scientifiquement et graphiquement certifiée : `figures/article/p2_best_spectral_branches_article.pdf`.
- Version dépôt : `figures/main/p2_best_spectral_branches.pdf`.

La variante article est sans titre et montre les cinq graines appariées, les onze nombres d'onde d'évaluation, la référence classique noire et les quatre ancres par des losanges. La légende commune est entièrement contenue sous les panneaux. Les deux labels d'axe $\alpha$ restent visibles et séparés de la légende ; aucun texte n'est coupé ou superposé.

Sources exactes : les 110 lignes P2 de `P12_BEST_MODAL_INDEPENDENT_115.csv` et `P2_FINAL_anchor_points.csv`. Axe horizontal : nombre d'onde nondimensionnel $\alpha$. Axe vertical : vitesse de phase imaginaire nondimensionnelle $c_i$. Le panneau (a) montre physics-only et le panneau (b) hybride. Chaque style de ligne rose représente une graine retenue ; la courbe noire est la référence classique. Les losanges blancs cerclés de noir indiquent les quatre coordonnées d'ancrage. Les segments entre les onze points ne sont que des guides visuels.

La version dépôt conserve son titre principal et place maintenant une légende partagée sur une ligne sous les deux panneaux, hors des zones de données. Les labels $\alpha$, les ticks et les panneaux disposent de marges distinctes. Les PDF et SVG restent vectoriels et les deux PNG sont exportés à 360 dpi.

### Figures supplémentaires disponibles

- `figures/supplementary/p1_modal_errors.pdf` : compatible avec les cinq `model_best`, car il lit les métriques finales de pression, Riccati et composante imaginaire ; utilisable en supplément.
- `figures/supplementary/p1_training_history.pdf` : compatible comme visualisation des trajectoires complètes et audits enregistrés ; ne pas confondre les points d'audit avec les métriques finales.
- `figures/supplementary/p1_physics_diagnostics.pdf` : historique à l'epoch 10 000 ; ne pas l'utiliser pour une affirmation sur les checkpoints retenus.
- `figures/main/p2_seed_bands.pdf` : compatible avec les 55 évaluations par protocole ; montre médiane et étendue entre graines.
- `figures/supplementary/p2_best_error_heatmaps.pdf` et `figures/supplementary/p2_modal_error_ecdf.pdf` : compatibles avec la table finale des `model_best`.
- `figures/supplementary/p2_anchor_influence.pdf` : fondé sur un résumé terminal historique ; ne pas l'utiliser comme comparaison appariée des `model_best`.

Les légendes prêtes à l'emploi figurent dans `ARTICLE_P1_P2_FIGURE_CAPTIONS.tex`.

## 10. Conclusions autorisées

Les données permettent de soutenir que :

1. un PINN physics-only peut s'approcher de la paire propre cible sans supervision classique dans la perte ;
2. P1 présente une variabilité entre graines et une difficulté de stabilisation de l'identification spectrale ;
3. sur la population archivée, le protocole P2 combinant supervision spectrale et modale donne des erreurs spectrales, de pression et de Riccati inférieures au protocole physics-only ;
4. cette amélioration est observée également aux huit nombres d'onde d'évaluation qui ne sont pas des ancres directes ;
5. les quinze résultats article proviennent des `model_best.pt`, jamais des checkpoints terminaux.

Les données ne permettent pas de soutenir que :

1. les PINNs physics-only sont intrinsèquement incapables de résoudre ce problème ;
2. la validation P2 est un test externe aveugle ou totalement indépendant ;
3. l'amélioration P2 est causée séparément par la seule supervision spectrale ou la seule supervision modale ;
4. les courbes reliant les onze points P2 constituent un balayage spectral dense ;
5. les résultats impliquent une garantie de performance hors de l'intervalle (\alpha\in[0.1,0.8]).

## 11. Limites restantes

Les limites détaillées sont enregistrées dans `ARTICLE_P1_P2_SECTION_41_UNRESOLVED.md`. La nature mixte du sélecteur historique et l'absence d'ablation séparant supervision spectrale et modale limitent la portée des formulations, mais aucun blocage formel ne subsiste pour la rédaction.

## 12. Contrôles réalisés

- lecture du modèle, du résidu, de l'entraîneur et des deux lanceurs historiques ;
- vérification des quinze SHA256 contre les manifests ;
- association des quinze checkpoints aux epochs exactes par concordance avec les historiques ;
- vérification que les quinze epochs retenues sont non auditées ;
- lecture du validateur final et de ses définitions métriques ;
- audit des 115 lignes figées sans réévaluation des modèles ;
- recomposition descriptive des agrégats, sous-populations et paires à partir des lignes figées ;
- rendu et inspection visuelle des PDF P1/P2 ;
- seconde inspection visuelle de la figure P2 corrigée en versions article et dépôt, PDF et PNG ;
- vérification des PNG P2 à 360 dpi et de l'absence d'images raster incorporées dans les PDF/SVG ;
- identité de l'empreinte scientifique P2 avant/après correction de mise en page ;
- aucune modification de checkpoint, résultat scientifique ou manuscrit ; seules les mises en page et les six exports P2 canoniques ont été actualisés ;
- aucun entraînement, shooting, passage de modèle ou commit.

## 13. Décision finale

**READY FOR PUBLICATION DRAFT.**

Le protocole, la sélection, les populations, les métriques, les résultats quantitatifs et les deux figures article sont certifiés. La correction P2 est exclusivement graphique : les données, modèles, graines, coordonnées, courbes, axes, échelles, couleurs et marqueurs sont inchangés.

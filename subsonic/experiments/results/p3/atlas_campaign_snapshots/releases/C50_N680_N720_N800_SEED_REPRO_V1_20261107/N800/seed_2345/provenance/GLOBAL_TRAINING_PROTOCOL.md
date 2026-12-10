# Protocole global de l’atlas historique C50/N340

**Conclusion : une référence d’inférence identifiable, mais un entraînement hétérogène et une généalogie encore partiellement ouverte.** Les 50 checkpoints finaux sont identifiés par leurs chemins dans les résultats et leurs empreintes consignées. Aucune reproduction de l’apprentissage n’a été effectuée ou certifiée. Voir [identité de référence](REFERENCE_IDENTITY_AND_VALIDATION.md).

## Niveaux de preuve

- **CONFIRMÉ** : contenu directement vérifié dans un fichier, ou calcul déterministe sur les fichiers existants. « CONFIRMÉ documentaire » ne signifie pas inspection d’un checkpoint absent.
- **INFÉRÉ** : rapprochement soutenu par plusieurs indices, sans lien binaire/version d’exécution suffisant.
- **INTROUVABLE** : preuve insuffisante dans le périmètre local; aucune conclusion sur la présence actuelle sur Jean Zay.

Tous les liens ci-dessous mènent à des copies inchangées; les chemins originaux restent visibles et figurent dans [FILE_MANIFEST.tsv](../FILE_MANIFEST.tsv). Les citations de fonctions/numéros de ligne désignent le snapshot présent, pas un commit exécuté certifié.

## Chaîne reconstruite

```mermaid
flowchart TD
  S[Sources et launchers primaires candidats] -->|lien output_dir inféré| P[48 champs primaires avec ci IDW fixe]
  P -->|métadonnées de matérialisation| M[pinn_subsonic/models]
  M -->|reprise champ| J[CiAtlasNet neuf puis préfit 3000 pas]
  J --> T[Entraînement conjoint champ et ci]
  T --> F[48 model_state finaux]
  L[Log BASE LOW 616584_0] -. identité binaire non prouvée .-> BL[BASE LOW]
  H[Origine BASE HIGH non résolue] -.-> BH[BASE HIGH]
  BL --> N[Raffinement N3 680387: reprise deux branches, champ figé]
  BH --> N
  N --> NF[2 model_state CIDENSE_FINAL]
  F --> V[Plans et routage; validation des 2048 points]
  NF --> V
  V --> R[2021 réussites et 27 échecs]
```

Les arêtes détaillées sont dans [PROVENANCE_MAP.tsv](../PROVENANCE_MAP.tsv); les dépendances syntaxiques et chemins littéraux sont dans [FILE_DEPENDENCIES.tsv](../audit/FILE_DEPENDENCIES.tsv). Un import détecté ne prouve pas son exécution; une bibliothèque externe non résolue n’est pas automatiquement un fichier historique perdu.

## 48 experts de la campagne conjointe

**CONFIRMÉ documentaire** : reprise du champ primaire, 48 seeds finales à 1234, préfit ci de 3000 pas puis optimisation conjointe avec field_lr=5e−5 et ci_lr=2e−4. Le code charge seulement field_state_dict et crée CiAtlasNet à neuf. Les trois familles de champ sont résolues par args; la branche ci reste différentiable dans les résidus/BC. Source : [These_PINN_KH_RT/scripts/dev/train_subsonic_joint_spectral_modal_chart.py](../source/trainers/These_PINN_KH_RT/scripts/dev/train_subsonic_joint_spectral_modal_chart.py), [These_PINN_KH_RT/slurm/train_joint_ci_mode_chart.slurm](../launchers/These_PINN_KH_RT/slurm/train_joint_ci_mode_chart.slurm), [KH_C50_N340_AUDIT_TOTAL_REPO_v1/CHECKPOINT_ARGS_50_COMPLETE.json](../evidence/prior_audits/KH_C50_N340_AUDIT_TOTAL_REPO_v1/CHECKPOINT_ARGS_50_COMPLETE.json). L’attribution du snapshot exact à chaque job reste INFÉRÉE : submitted_jobs conserve des job_ids et chemins, mais pas l’argv complet ni un hash du code exécuté.

Les 48 sources primaires sont nommées dans leurs metadata.json et des launchers concordant exactement avec leurs output_dir ont été retrouvés. Le code candidat construit un champ neuf, fixe ci par CiGridIDW, et entraîne la physique. Les 48 sorties primaires sources et leurs historiques ne sont pas présents localement : ce schéma est **INFÉRÉ comme généalogie effective**, non certifié. Les options explicitement déclarées sont dans [PRIMARY_STAGE_EXPLICIT_PARAMETERS.tsv](PRIMARY_STAGE_EXPLICIT_PARAMETERS.tsv). Ne pas recopier les paramètres de la phase conjointe sur la phase primaire.

## N3 : branche séparée

Deux checkpoints remplacent l’ancien NEUTRAL3_HIM : domaines LOW [0.35,0.55] et HIGH [0.50,0.70], eta [0.92,0.98]. La phase finale reprend champ ET ci, préfit=0, field_lr=0, ci_lr=5e−5, seed=21234, 1000 epochs. Elle ajoute la supervision Gamma et densifie ci. Le BASE LOW est partiellement documenté par un run réussi; BASE HIGH demeure indirect. Détail et contradictions : [N3_BASE_RECONSTRUCTION.md](N3_BASE_RECONSTRUCTION.md).

## Architectures et expressions exactes

Champ : MLP SiLU, profondeur = nombre de couches cachées, sortie de taille 4 formant deux complexes. pq_legacy : caractéristiques (y/ymax, alpha_norm, M_norm) + sin/cos de n_freq fréquences. pq_etaaware ajoute eta_norm, 2 sqrt(1−M²)−1, tanh(alpha y), tanh(sqrt(1−M²)y). pQscaled reprend les caractéristiques legacy, mais sa deuxième sortie est Q=q/alpha. Sources : [These_PINN_KH_RT/scripts/train_kh_subsonic_2d_pressure_pq_firstorder_mini.py](../source/trainers/These_PINN_KH_RT/scripts/train_kh_subsonic_2d_pressure_pq_firstorder_mini.py), ligne 55, [These_PINN_KH_RT/scripts/dev/train_subsonic_seedGEP_pq2d_continuous_M_alpha_etaaware.py](../source/trainers/These_PINN_KH_RT/scripts/dev/train_subsonic_seedGEP_pq2d_continuous_M_alpha_etaaware.py), ligne 50, [These_PINN_KH_RT/scripts/dev/train_subsonic_seedGEP_pQscaled2d_continuous_M_alpha.py](../source/trainers/These_PINN_KH_RT/scripts/dev/train_subsonic_seedGEP_pQscaled2d_continuous_M_alpha.py), ligne 121.

CiAtlasNet : cinq caractéristiques de (eta_norm,M_norm), termes quadratiques et croisé; depth=3, width=96 dans les 50 args, activation Tanh; softplus +1e−10; c=i ci et omega_i=alpha ci. La couche de sortie initiale est atténuée et son biais est l’inverse softplus du ci moyen des ancres. Cela décrit la construction du réseau; les N3 finaux chargent ensuite les poids existants. Source : classe CiAtlasNet dans les deux trainers.

En notant D=U−i ci et U=tanh(y), les résidus pq sont p_y−q et q_y−2 U_y q/D−alpha²(1−M²D²)p. Pour pQscaled : p_y/alpha−Q et Q_y−2 U_y Q/D−alpha(1−M²D²)p. Ces changements d’échelle modifient l’objectif numérique même à coefficients identiques. BC sortantes : q_L−lambda_L p_L et q_R+lambda_R p_R; version Q divisée par alpha; lambda=alpha sqrt(1−M²(±1−i ci)²), avec choix de racine selon la famille.

Chaque résidu est moyenné en module carré. Jauge : mean((Re p(0)−1)²+Im p(0)²). Centre : mean(Re second(0)²). Parité : quatre MSE imposant Re p paire, Im p impaire, Re second impaire, Im second paire. Spectral : L_ci=mean(((ci_pred−ci_ref)/max(|ci_ref|,0.05))²). Préfit : L_ci seul. Joint : somme pondérée des six termes physiques et w_ci L_ci; N3 ajoute w_gamma L_Gamma. Formule Gamma, masques et stabilisation détaillés dans les rapports individuels et N3. Aucun coefficient n’est déduit des défauts d’un autre trainer.

La perte complète a été recomposée depuis les historiques des **50 experts**, avec leurs propres coefficients : écart maximal **2.7756e-17**. Tous les nombres d’epochs et meilleurs epochs concordent avec les args extraits. Cette cohérence confirme les pondérations des logs; elle ne certifie pas les tenseurs ni la version intégrale exécutée. Calculs : [HISTORY_CHECKS.tsv](../audit/HISTORY_CHECKS.tsv).

## Optimisation et sélection

Snapshots des deux trainers finaux : AdamW, weight_decay=1e−10 pour préfit, 1e−8 pour joint, foreach=False; groupes champ/ci séparés; LambdaLR cosinus de 1 à 0.05; clipping global norme 10; float64/complex128. betas/eps ne sont pas explicités : non certifiés comme valeurs historiques. Les sources et la gestion des seeds sont décrites dans chaque rapport. N3 demande le déterminisme et la variable CuBLAS; le trainer 48 ne l’impose pas.

À chaque epoch : M et eta uniformes dans le domaine, y partagé moitié domaine complet/moitié domaine central, parité sur y positif. Ancres spectrales utilisées en lot complet. n_y concerne les diagnostics; n_train le batch PDE. Ces nombres varient selon les experts et ne doivent pas être confondus avec le budget d’ancres.

Le meilleur checkpoint minimise la loss d’entraînement sur le batch observé; ce n’est pas un minimum sur les 2048 points. Le score est calculé avant update, les poids sont sauvés après update. model_state reprend model_best avec informations de diagnostics ajoutées; model_terminal N3 représente la fin de boucle et ne remplace pas le meilleur. Les hashes de fichiers différents ne mesurent pas à eux seuls les différences de tenseurs.

## Ancres N340 et jeux réellement utilisés

**CONFIRMÉ par comparaison de coordonnées**, tolérance 1e−10 en M et eta :

- 340 lignes canoniques et 340 NPZ du manifeste global présents.
- 1008 occurrences spectrales finales, **718 coordonnées distinctes** à 10 décimales; 412 occurrences correspondent à 234 coordonnées N340.
- 106 coordonnées canoniques ne se retrouvent pas dans les ancres spectrales finales. Cela ne prouve pas leur absence dans des étapes antérieures non documentées.
- 20 occurrences Gamma N3, 16 IDs distincts; chaque expert N3 utilise 10 Gamma et 22 ci, dont 12 ci supplémentaires.

Ces nombres ne décrivent que les phases finales observables. Les launchers primaires déclarent parfois des grilles différentes (par exemple MID : 7×5 dans le launcher primaire, 7×4 dans son CSV conjoint). Une « ablation N » doit définir les étapes où N varie et tenir compte des données présentes dans les poids repris. Preuves : [SPECTRAL_TO_N340.tsv](../data/anchors/SPECTRAL_TO_N340.tsv), [GAMMA_TO_N340.tsv](../data/anchors/GAMMA_TO_N340.tsv), [These_PINN_KH_RT/experiments/article_redesign/P3_atlas_eigenpair/configs/anchors_N340_canonical.csv](../configs/global/These_PINN_KH_RT/experiments/article_redesign/P3_atlas_eigenpair/configs/anchors_N340_canonical.csv), rapports individuels.

L’origine complète de la sélection canonique (selector/global_anchors_N340.csv cité dans des inventaires) et sa commande initiale sont INTROUVABLES localement. Les scripts ultérieurs de partitions filtrent cette liste; ils ne démontrent pas comment elle a été choisie initialement.

## Solveurs et données classiques

Les ci des grilles legacy sont construits par RobustSubsonicShootingSolver dans les trainers des familles. La banque modale N340 est produite par build_modal_bank.py, qui appelle load_shooting_classic_full_mode et donc Mstab17SubsonicSolver; elle stocke y, p et gamma ainsi que des champs facultatifs. Le ci_anchor sauvegardé vient du CSV; la fonction modale résout de nouveau le problème et ne reçoit pas ce ci comme argument d’imposition : l’identité stricte de chaque valeur spectrale et du mode ne doit pas être postulée. Sources : [These_PINN_KH_RT/experiments/article_redesign/P3_atlas_eigenpair/scripts/build_modal_bank.py](../source/utilities/These_PINN_KH_RT/experiments/article_redesign/P3_atlas_eigenpair/scripts/build_modal_bank.py), [These_PINN_KH_RT/src/training/kh_subsonic_trainer.py](../source/trainers/These_PINN_KH_RT/src/training/kh_subsonic_trainer.py), ligne 467, [These_PINN_KH_RT/experiments/article_redesign/P3_atlas_eigenpair/modal_bank/N340_metadata.json](../data/modal/These_PINN_KH_RT/experiments/article_redesign/P3_atlas_eigenpair/modal_bank/N340_metadata.json).

Les en-têtes, dimensions, CRC ZIP et finitude des tableaux numériques NPZ ont été contrôlés sans chargement pickle : [MODAL_BANK_ARRAY_INVENTORY.tsv](../audit/MODAL_BANK_ARRAY_INVENTORY.tsv). Ce contrôle n’est pas une nouvelle validation physique. Les solveurs GEP et launchers associés sont conservés; le runner run_joint_chart_full_gep.py cité par Slurm est absent. Ne pas confondre le contrôle GEP avec les métriques de shooting utilisées pour le score 2021/2048.

## Assembly, évaluation et limites

L’atlas est un catalogue de charts et checkpoints, avec routage déterministe; aucun entraînement unique d’assemblage n’est prouvé. Plans, catalogue effectif, normalisation vers output_dir/model_state.pt et validation sont reliés dans [REFERENCE_IDENTITY_AND_VALIDATION.md](REFERENCE_IDENTITY_AND_VALIDATION.md). Les états antérieurs 49 charts et les plans comparatifs sont conservés, sans les substituer aux 50 checkpoints utilisés.

Les 50 rapports sont accessibles depuis [l’index](../experts/INDEX.md). La matrice [EXPERT_PROTOCOL_COMPARISON.tsv](EXPERT_PROTOCOL_COMPARISON.tsv) contient toutes les valeurs d’args disponibles et les différences de phase; [TRAINING_DIVERGENCES.md](TRAINING_DIVERGENCES.md) classe leurs conséquences.

## Contrôle complémentaire de la banque modale

**CONFIRMÉ** : les 360 entrées des trois manifestes (340 globales et 10 pour chaque sous-ensemble N3) concordent avec les coordonnées canoniques et les scalaires Mach/eta/alpha des NPZ à 1e−10. Les longueurs de y, p et gamma concordent avec n_y. Voir [MODAL_BANK_COORDINATE_CHECKS.tsv](../audit/MODAL_BANK_COORDINATE_CHECKS.tsv). Ce contrôle ne certifie pas à lui seul la justesse physique des solutions.

## Complément du master historique

Les 5 526 membres du master sont désormais vérifiés. Les preuves directement attribuées aux 50 experts concordent avec les copies du premier audit; aucun paramètre historique n’est corrigé. L’archive ne fournit aucun checkpoint ni les pièces amont manquantes. Voir le [bilan des apports](MASTER_SNAPSHOT_COMPLEMENT.md), la [classification des différences d’entraînement](METHOD_CLASSIFICATION_CONCLUSION.md) et les [limites de certification actualisées](MISSING_FILES_AND_UNCERTAINTIES.md).

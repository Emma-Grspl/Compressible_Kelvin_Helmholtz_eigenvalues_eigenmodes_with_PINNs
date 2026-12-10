# ETAEDGE_HM2B — protocole historique individuel

**Statut général : reconstruction documentaire, reproduction historique non certifiée.** Le mot CONFIRMÉ qualifie la preuve effectivement consultée, jamais des poids absents. Les valeurs par défaut d’un autre trainer ne sont pas utilisées comme valeurs historiques.

## A. Identification et preuve de sélection

- Nom exact : **ETAEDGE_HM2B** (numéro d’index 50, sans renommer l’expert historique).
- Domaine : M ∈ [0.92, 0.98], eta ∈ [0.02, 0.06]; alpha=eta sqrt(1−M²). Famille : **pQscaled**.
- Checkpoint final : `assets/pinn_subsonic/joint_ci_mode_atlas_v2/ETAEDGE_HM2B/model_state.pt`.
- SHA256 final **consigné, non recalculé sur poids** : `6a3caae506afa148e07a9abb1225ec0c6fe896aa30822557415db318167aaad9`.
- Checkpoint primaire : `pinn_subsonic/models/ETAEDGE_HM2B/model_state.pt`; SHA256 consigné : `9db38cc8ad09564ae0af8b75350ad70a121b5d5f6cccbe73841ff97bd794596d`.
- Même empreinte primaire/final : **False**. Cela ne prouve pas l’équivalence tensorielle de checkpoints ayant des empreintes différentes.
- Source antérieure du primaire : `/lustre/fswork/projects/rech/fdb/usv13rn/These_PINN_KH_RT/assets/pinn_subsonic/local_atlas_ext_fullrect_M002_098_eta002_098/seedGEP_pQscaled2d_FULLRECT_ETAEDGE_HM2B_ciIDW_EVALFIX/model_best.pt`.
- Initialisation finale déclarée : `pinn_subsonic/models/ETAEDGE_HM2B/model_state.pt`.
- **CONFIRMÉ** : les 3 lignes attribuées à cet expert dans [These_PINN_KH_RT/experiments/article_redesign/P3_atlas_eigenpair/validation/GLOBAL_CIDENSE_FINAL/holdout_2048/holdout_2048_results.csv](../../results/historical_validation/These_PINN_KH_RT/experiments/article_redesign/P3_atlas_eigenpair/validation/GLOBAL_CIDENSE_FINAL/holdout_2048/holdout_2048_results.csv) référencent le checkpoint final ci-dessus. Binaire : **INTROUVABLE localement**, situation sur Jean Zay non vérifiée.
- Preuve des paramètres et des empreintes : [KH_C50_N340_AUDIT_TOTAL_REPO_v1/CHECKPOINT_ARGS_50_COMPLETE.json](../../evidence/prior_audits/KH_C50_N340_AUDIT_TOTAL_REPO_v1/CHECKPOINT_ARGS_50_COMPLETE.json), entrée `ETAEDGE_HM2B`; [KH_C50_N340_AUDIT_TOTAL_REPO_v1/CHECKPOINT_PROVENANCE_50.tsv](../../evidence/prior_audits/KH_C50_N340_AUDIT_TOTAL_REPO_v1/CHECKPOINT_PROVENANCE_50.tsv). Métadonnées de sortie : [These_PINN_KH_RT/assets/pinn_subsonic/joint_ci_mode_atlas_v2/ETAEDGE_HM2B/joint_training_metadata.json](../../results/training_logs/These_PINN_KH_RT/assets/pinn_subsonic/joint_ci_mode_atlas_v2/ETAEDGE_HM2B/joint_training_metadata.json).
- Matérialisation du primaire : [These_PINN_KH_RT/pinn_subsonic/models/ETAEDGE_HM2B/metadata.json](../../configs/global/These_PINN_KH_RT/pinn_subsonic/models/ETAEDGE_HM2B/metadata.json)

## B. Initialisation et étapes successives

1. **INFÉRÉ** : entraînement primaire du champ à partir d’une initialisation aléatoire, c_i fourni par CiGridIDW fixe; source/launcher candidats ci-dessous. L’exécution historique exacte et les poids initiaux ne sont pas disponibles.
2. **CONFIRMÉ documentaire** : chargement du champ primaire. Le snapshot du trainer conjoint construit un nouveau CiAtlasNet; il ne charge pas la branche ci primaire.
3. Préfit de ci seul pendant 3000 pas; le champ n’est pas dans cet optimiseur.
4. Optimisation conjointe des deux branches, sans détachement de ci dans les résidus, pendant 45000 epochs configurées.
5. Sélection model_best puis ajout des diagnostics dans model_state. Le nombre total d’éventuelles étapes plus anciennes reste INTROUVABLE.

Seed de la phase finale : **1234**, issue des arguments archivés. Le seed_21234 du plan C50 comparatif ne remplace pas cette seed réelle de phase conjointe.

La reprise du champ dans la phase conjointe ne certifie pas, à elle seule, l’ensemble de la généalogie du champ primaire.

Producteur de phase finale : [These_PINN_KH_RT/scripts/dev/train_subsonic_joint_spectral_modal_chart.py](../../source/trainers/These_PINN_KH_RT/scripts/dev/train_subsonic_joint_spectral_modal_chart.py). Révision exacte exécutée : **INTROUVABLE** (pas de lien commit/hash exécuté dans les métadonnées consultées).
Launcher final : [These_PINN_KH_RT/slurm/train_joint_ci_mode_chart.slurm](../../launchers/These_PINN_KH_RT/slurm/train_joint_ci_mode_chart.slurm).
Job : **96424** (table submitted_jobs; stdout correspondant absent localement).
Table jobs : [These_PINN_KH_RT/assets/pinn_subsonic/joint_ci_mode_atlas_v2/submitted_jobs.tsv](../../results/training_logs/These_PINN_KH_RT/assets/pinn_subsonic/joint_ci_mode_atlas_v2/submitted_jobs.tsv)

### Phase primaire : commandes retrouvées et limites

[These_PINN_KH_RT/slurm/atlas_fullrect/12_ETAEDGE_HM2B.slurm](../../launchers/These_PINN_KH_RT/slurm/atlas_fullrect/12_ETAEDGE_HM2B.slurm)

Le rapprochement repose sur le chemin de sortie exact. **INFÉRÉ** : attribution au checkpoint source; les commandes sont **CONFIRMÉES comme texte**. Un launcher peut avoir été modifié après exécution. Les paramètres non explicités ci-dessous sont **INTROUVABLES comme valeurs historiques effectives**; les défauts du snapshot ne sont pas promus en preuves d’exécution.

| Paramètre | Valeur explicite | Launcher |
| --- | --- | --- |
| output_dir | assets/pinn_subsonic/local_atlas_ext_fullrect_M002_098_eta002_098/seedGEP_pQscaled2d_FULLRECT_ETAEDGE_HM2B_ciIDW_EVALFIX | slurm/atlas_fullrect/12_ETAEDGE_HM2B.slurm |
| mach_min | 0.92 | slurm/atlas_fullrect/12_ETAEDGE_HM2B.slurm |
| mach_max | 0.98 | slurm/atlas_fullrect/12_ETAEDGE_HM2B.slurm |
| eta_min | 0.02 | slurm/atlas_fullrect/12_ETAEDGE_HM2B.slurm |
| eta_max | 0.06 | slurm/atlas_fullrect/12_ETAEDGE_HM2B.slurm |
| anchor_mach_values | 0.92,0.935,0.95,0.965,0.98 | slurm/atlas_fullrect/12_ETAEDGE_HM2B.slurm |
| anchor_eta_values | 0.02,0.03,0.04,0.05,0.06 | slurm/atlas_fullrect/12_ETAEDGE_HM2B.slurm |
| eval_mach_values | 0.9275,0.9425,0.9575,0.9725 | slurm/atlas_fullrect/12_ETAEDGE_HM2B.slurm |
| eval_eta_values | 0.025,0.035,0.045,0.055 | slurm/atlas_fullrect/12_ETAEDGE_HM2B.slurm |
| ymax | 1600 | slurm/atlas_fullrect/12_ETAEDGE_HM2B.slurm |
| central_ymax | 400 | slurm/atlas_fullrect/12_ETAEDGE_HM2B.slurm |
| epochs | 45000 | slurm/atlas_fullrect/12_ETAEDGE_HM2B.slurm |
| device | cuda | slurm/atlas_fullrect/12_ETAEDGE_HM2B.slurm |


## C. Architecture et couplage

**CONFIRMÉ documentaire (args)** : champ width=256, depth=7, n_freq=12; branche ci width=96, depth=3. **CONFIRMÉ dans le snapshot de code** : depth désigne le nombre de couches cachées, auxquelles s’ajoute la couche de sortie; activation champ SiLU, ci Tanh.

Entrées physiques (y, alpha, M); caractéristiques z=y/ymax, alpha et M normalisés, sin(pi j z), cos(pi j z), j=1..n_freq. Sorties réelles Re p, Im p, Re Q, Im Q; q=alpha Q. Dimension d’entrée du MLP champ : 27; sortie de taille 4. Aucun décompte de tenseurs n’est possible sans checkpoint.

CiAtlasNet : entrées externes (alpha,M), conversion en eta; cinq caractéristiques (eta_norm,M_norm,eta_norm²,eta_norm M_norm,M_norm²); sortie softplus + 1e−10, c=i ci. Le ci prédit entre dans les résidus et les conditions aux limites sans détachement; omega_i=alpha ci. Paramètres de transformation : ymax=1600.0, domaine de normalisation donné en A.

Preuves d’implémentation : [These_PINN_KH_RT/scripts/dev/train_subsonic_seedGEP_pQscaled2d_continuous_M_alpha.py](../../source/trainers/These_PINN_KH_RT/scripts/dev/train_subsonic_seedGEP_pQscaled2d_continuous_M_alpha.py); [These_PINN_KH_RT/scripts/train_kh_subsonic_2d_pressure_pq_firstorder_mini.py](../../source/trainers/These_PINN_KH_RT/scripts/train_kh_subsonic_2d_pressure_pq_firstorder_mini.py), ligne 55; [These_PINN_KH_RT/scripts/dev/train_subsonic_joint_spectral_modal_chart.py](../../source/trainers/These_PINN_KH_RT/scripts/dev/train_subsonic_joint_spectral_modal_chart.py), ligne 107. Les valeurs d’architecture proviennent des args, pas des défauts de ces classes.

## D. Fonction de coût

**CONFIRMÉ dans le snapshot** : L = w_compat L_compat + w_ode L_ode + w_bc L_bc + w_gauge L_gauge + w_q_center L_q_center + w_parity L_parity + w_ci L_ci.

| Terme | Coefficient final | Origine |
| --- | --- | --- |
| compat | 20.0 | args.w_compat |
| ode | 1.0 | args.w_ode |
| bc | 30.0 | args.w_bc |
| gauge | 100.0 | args.w_gauge |
| q_center | 2.0 | args.w_q_center |
| parity | 0.2 | args.w_parity |
| ci | 1000.0 | args.w_ci |


Origine de chaque coefficient : [KH_C50_N340_AUDIT_TOTAL_REPO_v1/CHECKPOINT_ARGS_50_COMPLETE.json](../../evidence/prior_audits/KH_C50_N340_AUDIT_TOTAL_REPO_v1/CHECKPOINT_ARGS_50_COMPLETE.json), entrée `ETAEDGE_HM2B`; tous concernent la phase finale décrite en B. Les pondérations de la phase primaire figurent séparément dans la table des commandes lorsqu’elles sont explicites.

U=tanh(y), lambda_L/R=alpha sqrt(1−M²(∓1−i ci)²), branches de racine suivant le code de la famille. r_compat=p_y/alpha-Q; r_ode=Q_y−2 U_y Q/(U−i ci)−alpha[1−M²(U−i ci)²]p; BC=Q_L−lambda_L p_L/alpha et Q_R+lambda_R p_R/alpha; q_center=mean(Re Q(0)²).
L_compat et L_ode sont les moyennes des modules carrés; L_bc est la somme des moyennes aux deux bords. L_gauge=mean((Re p(0)−1)²+Im p(0)²). L_parity somme les carrés de Re p(−y)−Re p(y), Im p(−y)+Im p(y), Re second(−y)+Re second(y), Im second(−y)−Im second(y), second=q ou Q selon la famille.

L_ci=mean(((ci_pred−ci_ref)/max(|ci_ref|,0.05))²). Le préfit, s’il existe, optimise L_ci sans le multiplicateur w_ci. Pas de supervision distincte de Re c dans ces snapshots.

La métadonnée classical_modal_supervision_in_training=False confirme l’absence de supervision modale classique à cette phase. Aucun terme Gamma n’est présent dans ce trainer conjoint. Cette absence ne prouve pas l’absence de données classiques dans la généalogie antérieure.

Régularisation : weight_decay AdamW=1e−10 au préfit et 1e−8 en phase conjointe dans le code; c’est une régularisation découplée, non un terme ajouté à la loss rapportée. Autres termes de coût : non observés dans ce snapshot; version historique exacte non certifiée.
Preuves : [These_PINN_KH_RT/scripts/dev/train_subsonic_joint_spectral_modal_chart.py](../../source/trainers/These_PINN_KH_RT/scripts/dev/train_subsonic_joint_spectral_modal_chart.py); fonctions physics_losses / physics_losses_scaledQ / parity_loss_eta dans [These_PINN_KH_RT/scripts/dev/train_subsonic_seedGEP_pQscaled2d_continuous_M_alpha.py](../../source/trainers/These_PINN_KH_RT/scripts/dev/train_subsonic_seedGEP_pQscaled2d_continuous_M_alpha.py) et [These_PINN_KH_RT/scripts/train_kh_subsonic_2d_pressure_pq_firstorder_mini.py](../../source/trainers/These_PINN_KH_RT/scripts/train_kh_subsonic_2d_pressure_pq_firstorder_mini.py), ligne 210. Écart maximal entre loss enregistrée et somme recomposée avec ces coefficients : **6.93889e-18** sur 45000 lignes (calcul d’audit, pas entraînement).

## E. Optimisation, sauvegarde et déterminisme

| Paramètre | Valeur |
| --- | --- |
| seed | 1234 |
| deterministic | INTROUVABLE |
| epochs | 45000 |
| field_lr | 5e-05 |
| ci_lr | 0.0002 |
| ci_prefit_steps | 3000 |
| n_train | 4096 |
| n_sym | 768 |
| n_y | 5001 |
| ymax | 1600.0 |
| central_ymax | 400.0 |
| sym_ymax | 25.0 |
| print_every | 100 |


**CONFIRMÉ dans le code, cohérent avec les LR du log** : AdamW, foreach=False; groupes champ et ci séparés. betas/eps/amsgrad ne sont pas explicités dans l’appel et aucun état optimiseur n’est disponible : **INTROUVABLES comme paramètres historiques certifiés**, ne pas les substituer silencieusement par les défauts d’une installation actuelle. Scheduler LambdaLR : 0.05+0.95(1+cos(pi min(e/E,1)))/2. Clipping global norme 10 après backward, avant optimizer.step; scheduler.step après mise à jour. Aucun arrêt anticipé implémenté dans les snapshots inspectés.

À chaque epoch : nouvel échantillonnage uniforme indépendant de M et eta; moitié des n_train points en y sur [−ymax,ymax], moitié sur [−central_ymax,central_ymax]; n_sym points pour la parité sur [0,sym_ymax]. Les ancres spectrales sont utilisées en lot complet. n_y est la résolution des diagnostics, pas le batch PDE. 

Dtype source : float64, champs complexes complex128. Seeds random/NumPy/Torch et CUDA fixées dans le trainer final. Pas de torch.use_deterministic_algorithms imposé dans le snapshot conjoint; déterminisme bit à bit non démontré. Module logiciel déclaré par Slurm : pytorch-gpu/py3/2.1.1; versions exhaustives et GPU effectif **INTROUVABLES**.

Historique : 45000 epochs enregistrées; préfit : 3000 lignes. Meilleur epoch enregistré **44207**, loss **4.035787367515342e-05**. Le minimum du log est à l’epoch 44207. Critère : minimum de loss d’entraînement, pas optimum holdout. Le code évalue la loss avant update et sauvegarde les poids après update : distinguer score enregistré et score recalculé des poids sauvegardés.

Preuves : [These_PINN_KH_RT/assets/pinn_subsonic/joint_ci_mode_atlas_v2/ETAEDGE_HM2B/history.csv](../../results/training_logs/These_PINN_KH_RT/assets/pinn_subsonic/joint_ci_mode_atlas_v2/ETAEDGE_HM2B/history.csv), [These_PINN_KH_RT/assets/pinn_subsonic/joint_ci_mode_atlas_v2/ETAEDGE_HM2B/ci_prefit_history.csv](../../results/training_logs/These_PINN_KH_RT/assets/pinn_subsonic/joint_ci_mode_atlas_v2/ETAEDGE_HM2B/ci_prefit_history.csv), [audit de l’historique](HISTORY_AUDIT.json). Sauvegardes binaires absentes localement; ni état optimiseur ni RNG historique restaurable.

## F. Ancres et références

**CONFIRMÉ par lecture des CSV** : 20 ancres spectrales finales, dont 0 coordonnées retrouvent N340 avec tolérance absolue 1e−10 en M et eta; 20 ne le retrouvent pas. Nombre d’ancres canoniques à l’intérieur du domaine : 4 (ne signifie pas qu’elles ont toutes été entraînées).

Coordonnées exactes et ci conservés sans modification dans [These_PINN_KH_RT/assets/pinn_subsonic/joint_ci_mode_atlas_v2/ETAEDGE_HM2B/ci_anchor_points.csv](../../results/training_logs/These_PINN_KH_RT/assets/pinn_subsonic/joint_ci_mode_atlas_v2/ETAEDGE_HM2B/ci_anchor_points.csv); correspondance calculée ligne à ligne dans [SPECTRAL_ANCHORS.tsv](SPECTRAL_ANCHORS.tsv). Source globale : [These_PINN_KH_RT/experiments/article_redesign/P3_atlas_eigenpair/configs/anchors_N340_canonical.csv](../../configs/global/These_PINN_KH_RT/experiments/article_redesign/P3_atlas_eigenpair/configs/anchors_N340_canonical.csv). La comparaison porte sur les coordonnées; les écarts de ci sont fournis séparément, sans les assimiler à une identité de données.

Le CSV final témoigne d’une grille locale historique; son égalité avec un sous-ensemble N340 n’est pas supposée. Le snapshot construit les ci par RobustSubsonicShootingSolver à ces coordonnées. Les grilles de la phase primaire, lorsqu’explicites dans Slurm, peuvent avoir un nombre différent; ce sont des commandes, pas des CSV d’entraînement primaire retrouvés.

Références : solveur spectral RobustSubsonicShootingSolver ([These_PINN_KH_RT/classical_solver/subsonic/robust_subsonic_shooting.py](../../source/classical_solvers/These_PINN_KH_RT/classical_solver/subsonic/robust_subsonic_shooting.py)); banque Gamma construite via Mstab17SubsonicSolver par [These_PINN_KH_RT/experiments/article_redesign/P3_atlas_eigenpair/scripts/build_modal_bank.py](../../source/utilities/These_PINN_KH_RT/experiments/article_redesign/P3_atlas_eigenpair/scripts/build_modal_bank.py) et [These_PINN_KH_RT/src/training/kh_subsonic_trainer.py](../../source/trainers/These_PINN_KH_RT/src/training/kh_subsonic_trainer.py), ligne 467. L’exécution exacte de génération et ses révisions ne sont pas entièrement prouvées.

Entraînement : ancres ci et éventuellement Gamma, plus collocation PDE renouvelée. Diagnostics post-entraînement : 9 points dans [These_PINN_KH_RT/assets/pinn_subsonic/joint_ci_mode_atlas_v2/ETAEDGE_HM2B/diagnostics_summary.csv](../../results/training_logs/These_PINN_KH_RT/assets/pinn_subsonic/joint_ci_mode_atlas_v2/ETAEDGE_HM2B/diagnostics_summary.csv); ils ne sont pas automatiquement un test indépendant. Validation globale : 3 points hors grille attribués ici. Contrôle de coïncidence et distances aux ancres : voir rapport global; un jeu nommé holdout n’est pas une preuve d’absence de réutilisation après réglages.

## G. Résultats et limites

Validation 2048 : **0/3 réussites**, 3 échecs, 0 spectraux et 3 modaux. Identifiants en échec : HOLDOUT2048_0223;HOLDOUT2048_1120;HOLDOUT2048_1574. Attribution confirmée par le chemin checkpoint dans chaque ligne; elle ne constitue pas un nouvel essai d’inférence.

| Métrique holdout | Moyenne | Minimum | Maximum |
| --- | --- | --- | --- |
| ci_abs_err | 0.00016794401570265012 | 2.0552765510772897e-05 | 0.0003963598106914 |
| ci_rel_err_reg | 0.00032392076873915784 | 4.231043415317357e-05 | 0.0007573314342741 |
| omega_abs_err | 1.4895099941560537e-06 | 1.7717184146778114e-07 | 3.554350462744125e-06 |
| p_rel | 0.0361670075103896 | 0.0353082689484886 | 0.0366175433352223 |
| p_overlap | 0.9993455749016402 | 0.9993293528762645 | 0.9993764686762746 |
| q_rel | 0.9664147042643625 | 0.965241635116091 | 0.9680652296547162 |
| q_overlap | 0.7465598358784671 | 0.7327449417908388 | 0.7602689400384344 |
| gamma_rel | 0.9669085386339833 | 0.9656719067513096 | 0.9686244448706466 |


Aux ancres (CSV historique) :

| ci_anchor_mae_abs | ci_anchor_linf_abs | ci_anchor_rel_rmse_scaled |
| --- | --- | --- |
| 7.249581047585885e-07 | 1.335314643025054e-06 | 1.7011394278561924e-06 |


Résidus physiques et BC : valeurs d’entraînement dans [HISTORY_AUDIT.json](HISTORY_AUDIT.json), lignes meilleure et terminale. Le CSV holdout n’en contient pas : **INTROUVABLES hors ancres pour ce test**. Les erreurs u/v/rho, profils et diagnostics disponibles sont préservés dans les résultats de cet expert; métriques agrégées [VALIDATION_METRICS.json](VALIDATION_METRICS.json).

**Limites individuelles** : checkpoint binaire absent; révision du producteur exécuté inconnue; logs/CSV des sorties primaires source absents, commande de lancement conjointe complète non conservée dans submitted_jobs. Toute reproduction depuis zéro exige de lever ces lacunes. Aucune lacune n’est une preuve de disparition sur Jean Zay.

## Conséquences pour les futures ablations

Conserver comme référence documentaire les particularités ci-dessus. Pour A, décider explicitement comment faire varier les ancres de phase primaire, de préfit/joint et les ancres Gamma lorsqu’elles diffèrent. Pour B, décider comment attribuer famille, taille, pondérations, domaine y et stratégie d’initialisation aux nouvelles régions. Ne pas remplacer la reprise historique par un entraînement joint depuis zéro sans traiter ce changement comme facteur supplémentaire. Aucune de ces décisions n’est prise ici.

Les diagnostics post-entraînement sont également agrégés dans [DIAGNOSTICS_SUMMARY.tsv](DIAGNOSTICS_SUMMARY.tsv). Cette table ne remplace pas la validation globale.

## H. Complément du master historique — 20 octobre 2026

**CONFIRMÉ** : l’archive récupérée correspond à l’empreinte antérieure; 6 preuves directement référencées ici ont été comparées membre par membre. Aucun paramètre d’entraînement de ce rapport n’est remplacé. Le supplément renforce la provenance documentaire, sans transformer l’identité du snapshot en preuve du code exécuté.

- [assets/pinn_subsonic/joint_ci_mode_atlas_v2/ETAEDGE_HM2B/ci_anchor_points.csv](../../evidence/master_snapshot/repo/assets/pinn_subsonic/joint_ci_mode_atlas_v2/ETAEDGE_HM2B/ci_anchor_points.csv) — SHA256 `3b9001415e5355d2abcde80092035f695c7a6a906ddf51ac7612382bfbefc33e`.
- [assets/pinn_subsonic/joint_ci_mode_atlas_v2/ETAEDGE_HM2B/joint_training_metadata.json](../../evidence/master_snapshot/repo/assets/pinn_subsonic/joint_ci_mode_atlas_v2/ETAEDGE_HM2B/joint_training_metadata.json) — SHA256 `9868bd64a6f0f71d2d0954e413ce10a35fa16daa57d0b06fc5176a3487e2ace7`.
- [experiments/article_redesign/P3_atlas_eigenpair/validation/GLOBAL_CIDENSE_FINAL/holdout_2048/holdout_2048_results.csv](../../evidence/master_snapshot/repo/experiments/article_redesign/P3_atlas_eigenpair/validation/GLOBAL_CIDENSE_FINAL/holdout_2048/holdout_2048_results.csv) — SHA256 `c6fd1eea6c189115541ff527af3441614c8ceb34283f9b3ec91b0c0abd60ec76`.
- [scripts/dev/train_subsonic_joint_spectral_modal_chart.py](../../evidence/master_snapshot/repo/scripts/dev/train_subsonic_joint_spectral_modal_chart.py) — SHA256 `7d40cfbaa25f77f022f665fa31cbc708bafc132bb7858d307defc3d90e2cc278`.
- [scripts/dev/train_subsonic_seedGEP_pQscaled2d_continuous_M_alpha.py](../../evidence/master_snapshot/repo/scripts/dev/train_subsonic_seedGEP_pQscaled2d_continuous_M_alpha.py) — SHA256 `acf43d466b6d23addd0fa8eac1010b2b507d44084348701297aeb13cbfb19936`.
- [slurm/atlas_fullrect/12_ETAEDGE_HM2B.slurm](../../evidence/master_snapshot/repo/slurm/atlas_fullrect/12_ETAEDGE_HM2B.slurm) — SHA256 `189842b21cef2c3099eb85efb53dd5ecf76869d439d8989e0f11ab8151e49094`.

**Classification** : domaines et grilles sont des adaptations locales explicites; capacité, collocation, durée et pondérations sont des réglages locaux substantiels, avec justification historique incomplète. La représentation `pQscaled` est une variante méthodologique du champ. Cet expert relève des 48 phases finales reprenant le champ, créant un réseau ci neuf puis appliquant un préfit et une optimisation conjointe.

**INFÉRÉ** : les réglages répondent aux difficultés locales; leur prescription a priori exhaustive n’est pas démontrée. **INTROUVABLE** : les poids et preuves amont déjà signalés restent absents de cette archive. Voir [conclusion méthodologique](../../reports/METHOD_CLASSIFICATION_CONCLUSION.md) et [bilan de l’archive](../../reports/MASTER_SNAPSHOT_COMPLEMENT.md).


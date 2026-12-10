# N3_LOW — protocole historique individuel

**Statut général : reconstruction documentaire, reproduction historique non certifiée.** Le mot CONFIRMÉ qualifie la preuve effectivement consultée, jamais des poids absents. Les valeurs par défaut d’un autre trainer ne sont pas utilisées comme valeurs historiques.

## A. Identification et preuve de sélection

- Nom exact : **N3_LOW** (numéro d’index 30, sans renommer l’expert historique).
- Domaine : M ∈ [0.35, 0.55], eta ∈ [0.92, 0.98]; alpha=eta sqrt(1−M²). Famille : **pQscaled**.
- Checkpoint final : `experiments/article_redesign/P3_atlas_eigenpair/runs/neutral3_LOW_pQscaled_CIDENSE_FINAL/seed_21234/model_state.pt`.
- SHA256 final **consigné, non recalculé sur poids** : `d022cecb05ebc99115c225efd12ceafc02c5fa5092422ab8816171e08d73f59b`.
- Checkpoint primaire : `experiments/article_redesign/P3_atlas_eigenpair/runs/neutral3_LOW_pQscaled_CIDENSE_FINAL/seed_21234/model_state.pt`; SHA256 consigné : `d022cecb05ebc99115c225efd12ceafc02c5fa5092422ab8816171e08d73f59b`.
- Même empreinte primaire/final : **True**. Cela ne prouve pas l’équivalence tensorielle de checkpoints ayant des empreintes différentes.
- Source antérieure du primaire : `INTROUVABLE : le tableau primaire désigne déjà le final N3`.
- Initialisation finale déclarée : `experiments/article_redesign/P3_atlas_eigenpair/runs/neutral3_LOW_pQscaled_BASE/seed_21234/model_state.pt`.
- **CONFIRMÉ** : les 17 lignes attribuées à cet expert dans [These_PINN_KH_RT/experiments/article_redesign/P3_atlas_eigenpair/validation/GLOBAL_CIDENSE_FINAL/holdout_2048/holdout_2048_results.csv](../../results/historical_validation/These_PINN_KH_RT/experiments/article_redesign/P3_atlas_eigenpair/validation/GLOBAL_CIDENSE_FINAL/holdout_2048/holdout_2048_results.csv) référencent le checkpoint final ci-dessus. Binaire : **INTROUVABLE localement**, situation sur Jean Zay non vérifiée.
- Preuve des paramètres et des empreintes : [KH_C50_N340_AUDIT_TOTAL_REPO_v1/CHECKPOINT_ARGS_50_COMPLETE.json](../../evidence/prior_audits/KH_C50_N340_AUDIT_TOTAL_REPO_v1/CHECKPOINT_ARGS_50_COMPLETE.json), entrée `N3_LOW`; [KH_C50_N340_AUDIT_TOTAL_REPO_v1/CHECKPOINT_PROVENANCE_50.tsv](../../evidence/prior_audits/KH_C50_N340_AUDIT_TOTAL_REPO_v1/CHECKPOINT_PROVENANCE_50.tsv). Métadonnées de sortie : [These_PINN_KH_RT/experiments/article_redesign/P3_atlas_eigenpair/runs/neutral3_LOW_pQscaled_CIDENSE_FINAL/seed_21234/joint_training_metadata.json](../../results/training_logs/These_PINN_KH_RT/experiments/article_redesign/P3_atlas_eigenpair/runs/neutral3_LOW_pQscaled_CIDENSE_FINAL/seed_21234/joint_training_metadata.json).


## B. Initialisation et étapes successives

1. **CONFIRMÉ documentaire** : le log N3LQ_616584_0.out annonce une production réussie du chemin BASE/seed_21234 : famille pQscaled, 10 ancres ci et 10 ancres Gamma, 1000 epochs, meilleur epoch 985, loss 0.07847424045647375, code retour 0. Il déclare une initialisation random_seeded_p3 et le template NEUTRAL3_HIM. **INFÉRÉ** : ce run a produit le BASE repris au job 680387; le hash du BASE, ses arguments complets et le lien tensoriel sont INTROUVABLES. Le libellé random, à lui seul, ne certifie pas l’absence de reprise dans une version historique inconnue.
2. **CONFIRMÉ documentaire** : reprise stricte field_state_dict ET ci_state_dict, seed 21234; aucune étape de préfit (0).
3. **CONFIRMÉ documentaire** : raffinement 1000 epochs; champ figé par field_lr=0, requires_grad=True; branche ci entraînable. La supervision Gamma reste calculée.
4. Sélection model_best puis ajout des diagnostics dans model_state; model_terminal est distinct.

Seed de la phase finale : **21234**, issue des arguments archivés. Le libellé de dossier seed_21234 correspond ici à cette phase.

**CONFLIT CONSERVÉ** : field_initialization=random_seeded_p3 et la ligne load result=P3_RANDOM_INITIALIZATION_FROM_SEED décrivent une construction temporaire du réseau dans le snapshot. Les options resume_weights=True et les messages Resume field/Resume c_i attestent ensuite le chargement des poids. La source écrit le libellé random_seeded_p3 sans tenir compte de cette reprise. Ne pas conclure à un entraînement final depuis zéro.

Producteur de phase finale : [These_PINN_KH_RT/experiments/article_redesign/P3_atlas_eigenpair/scripts/train_p3_atlas_chart_joint_eigenpair.py](../../source/trainers/These_PINN_KH_RT/experiments/article_redesign/P3_atlas_eigenpair/scripts/train_p3_atlas_chart_joint_eigenpair.py). Révision exacte exécutée : **INTROUVABLE** (pas de lien commit/hash exécuté dans les métadonnées consultées).
Launcher final : [These_PINN_KH_RT/experiments/article_redesign/P3_atlas_eigenpair/slurm/p3_N3_CIDENSE_FINAL.slurm](../../launchers/These_PINN_KH_RT/experiments/article_redesign/P3_atlas_eigenpair/slurm/p3_N3_CIDENSE_FINAL.slurm).
Job : **680387, tâche 0** (log présent et code retour 0).
Log : [These_PINN_KH_RT/experiments/article_redesign/P3_atlas_eigenpair/logs/N3CIDENSE_680387_0.out](../../results/training_logs/These_PINN_KH_RT/experiments/article_redesign/P3_atlas_eigenpair/logs/N3CIDENSE_680387_0.out)

### Phase primaire : commandes retrouvées et limites

INTROUVABLE : aucun launcher ne démontre la production du BASE N3.

Le rapprochement repose sur le chemin de sortie exact. **INFÉRÉ** : attribution au checkpoint source; les commandes sont **CONFIRMÉES comme texte**. Un launcher peut avoir été modifié après exécution. Les paramètres non explicités ci-dessous sont **INTROUVABLES comme valeurs historiques effectives**; les défauts du snapshot ne sont pas promus en preuves d’exécution.

Aucun argv complet du BASE retrouvé. Les paramètres partiels attestés par le log sont ceux détaillés en B et dans la preuve supplémentaire du BASE LOW.

## C. Architecture et couplage

**CONFIRMÉ documentaire (args)** : champ width=384, depth=8, n_freq=16; branche ci width=96, depth=3. **CONFIRMÉ dans le snapshot de code** : depth désigne le nombre de couches cachées, auxquelles s’ajoute la couche de sortie; activation champ SiLU, ci Tanh.

Entrées physiques (y, alpha, M); caractéristiques z=y/ymax, alpha et M normalisés, sin(pi j z), cos(pi j z), j=1..n_freq. Sorties réelles Re p, Im p, Re Q, Im Q; q=alpha Q. Dimension d’entrée du MLP champ : 35; sortie de taille 4. Aucun décompte de tenseurs n’est possible sans checkpoint.

CiAtlasNet : entrées externes (alpha,M), conversion en eta; cinq caractéristiques (eta_norm,M_norm,eta_norm²,eta_norm M_norm,M_norm²); sortie softplus + 1e−10, c=i ci. Le ci prédit entre dans les résidus et les conditions aux limites sans détachement; omega_i=alpha ci. Paramètres de transformation : ymax=28.0, domaine de normalisation donné en A.

Preuves d’implémentation : [These_PINN_KH_RT/scripts/dev/train_subsonic_seedGEP_pQscaled2d_continuous_M_alpha.py](../../source/trainers/These_PINN_KH_RT/scripts/dev/train_subsonic_seedGEP_pQscaled2d_continuous_M_alpha.py); [These_PINN_KH_RT/scripts/train_kh_subsonic_2d_pressure_pq_firstorder_mini.py](../../source/trainers/These_PINN_KH_RT/scripts/train_kh_subsonic_2d_pressure_pq_firstorder_mini.py), ligne 55; [These_PINN_KH_RT/experiments/article_redesign/P3_atlas_eigenpair/scripts/train_p3_atlas_chart_joint_eigenpair.py](../../source/trainers/These_PINN_KH_RT/experiments/article_redesign/P3_atlas_eigenpair/scripts/train_p3_atlas_chart_joint_eigenpair.py), ligne 107. Les valeurs d’architecture proviennent des args, pas des défauts de ces classes.

## D. Fonction de coût

**CONFIRMÉ dans le snapshot** : L = w_compat L_compat + w_ode L_ode + w_bc L_bc + w_gauge L_gauge + w_q_center L_q_center + w_parity L_parity + w_ci L_ci+ w_gamma L_Gamma.

| Terme | Coefficient final | Origine |
| --- | --- | --- |
| compat | 60.0 | args.w_compat |
| ode | 1.0 | args.w_ode |
| bc | 80.0 | args.w_bc |
| gauge | 150.0 | args.w_gauge |
| q_center | 2.0 | args.w_q_center |
| parity | 0.6 | args.w_parity |
| ci | 5.0 | args.w_ci |
| gamma | 999.648886885917 | args.w_gamma |


Origine de chaque coefficient : [KH_C50_N340_AUDIT_TOTAL_REPO_v1/CHECKPOINT_ARGS_50_COMPLETE.json](../../evidence/prior_audits/KH_C50_N340_AUDIT_TOTAL_REPO_v1/CHECKPOINT_ARGS_50_COMPLETE.json), entrée `N3_LOW`; tous concernent la phase finale décrite en B. Les pondérations de la phase primaire figurent séparément dans la table des commandes lorsqu’elles sont explicites.

U=tanh(y), lambda_L/R=alpha sqrt(1−M²(∓1−i ci)²), branches de racine suivant le code de la famille. r_compat=p_y/alpha-Q; r_ode=Q_y−2 U_y Q/(U−i ci)−alpha[1−M²(U−i ci)²]p; BC=Q_L−lambda_L p_L/alpha et Q_R+lambda_R p_R/alpha; q_center=mean(Re Q(0)²).
L_compat et L_ode sont les moyennes des modules carrés; L_bc est la somme des moyennes aux deux bords. L_gauge=mean((Re p(0)−1)²+Im p(0)²). L_parity somme les carrés de Re p(−y)−Re p(y), Im p(−y)+Im p(y), Re second(−y)+Re second(y), Im second(−y)−Im second(y), second=q ou Q selon la famille.

L_ci=mean(((ci_pred−ci_ref)/max(|ci_ref|,0.05))²). Le préfit, s’il existe, optimise L_ci sans le multiplicateur w_ci. Pas de supervision distincte de Re c dans ces snapshots.

L_Gamma = 0.5 mean((Re Gamma_pred−Re Gamma_ref)²) + 0.5 mean((Im Gamma_pred−Im Gamma_ref)²). Gamma_pred=Q conjugate(p)/(|p|²+1e−8), Gamma_ref=gamma_ref/max(|alpha|,1e−8). Banque modale : [These_PINN_KH_RT/experiments/article_redesign/P3_atlas_eigenpair/modal_bank/N340_manifest.csv](../../data/modal/These_PINN_KH_RT/experiments/article_redesign/P3_atlas_eigenpair/modal_bank/N340_manifest.csv). Le maillage de 97 points uniformes est interpolé entre les extrémités du support où |p_ref| ≥ 0.15 max|p_ref|. Dix ancres contribuent à poids égal. Le champ figé rend cette loss constante dans le log; cependant ses gradients du champ participent au clipping global dans le snapshot. Conséquence algorithmique **INFÉRÉE** : elle peut modifier le facteur de clipping de la branche ci, même sans mise à jour du champ; effet numérique non mesuré.

Régularisation : weight_decay AdamW=1e−10 au préfit et 1e−8 en phase conjointe dans le code; c’est une régularisation découplée, non un terme ajouté à la loss rapportée. Autres termes de coût : non observés dans ce snapshot; version historique exacte non certifiée.
Preuves : [These_PINN_KH_RT/experiments/article_redesign/P3_atlas_eigenpair/scripts/train_p3_atlas_chart_joint_eigenpair.py](../../source/trainers/These_PINN_KH_RT/experiments/article_redesign/P3_atlas_eigenpair/scripts/train_p3_atlas_chart_joint_eigenpair.py); fonctions physics_losses / physics_losses_scaledQ / parity_loss_eta dans [These_PINN_KH_RT/scripts/dev/train_subsonic_seedGEP_pQscaled2d_continuous_M_alpha.py](../../source/trainers/These_PINN_KH_RT/scripts/dev/train_subsonic_seedGEP_pQscaled2d_continuous_M_alpha.py) et [These_PINN_KH_RT/scripts/train_kh_subsonic_2d_pressure_pq_firstorder_mini.py](../../source/trainers/These_PINN_KH_RT/scripts/train_kh_subsonic_2d_pressure_pq_firstorder_mini.py), ligne 210. Écart maximal entre loss enregistrée et somme recomposée avec ces coefficients : **2.77556e-17** sur 1000 lignes (calcul d’audit, pas entraînement).

## E. Optimisation, sauvegarde et déterminisme

| Paramètre | Valeur |
| --- | --- |
| seed | 21234 |
| deterministic | True |
| epochs | 1000 |
| field_lr | 0.0 |
| ci_lr | 5e-05 |
| ci_prefit_steps | 0 |
| n_train | 8192 |
| n_sym | 1024 |
| n_y | 7001 |
| ymax | 28.0 |
| central_ymax | 8.0 |
| sym_ymax | 8.0 |
| print_every | 25 |


**CONFIRMÉ dans le code, cohérent avec les LR du log** : AdamW, foreach=False; groupes champ et ci séparés. betas/eps/amsgrad ne sont pas explicités dans l’appel et aucun état optimiseur n’est disponible : **INTROUVABLES comme paramètres historiques certifiés**, ne pas les substituer silencieusement par les défauts d’une installation actuelle. Scheduler LambdaLR : 0.05+0.95(1+cos(pi min(e/E,1)))/2. Clipping global norme 10 après backward, avant optimizer.step; scheduler.step après mise à jour. Aucun arrêt anticipé implémenté dans les snapshots inspectés.

À chaque epoch : nouvel échantillonnage uniforme indépendant de M et eta; moitié des n_train points en y sur [−ymax,ymax], moitié sur [−central_ymax,central_ymax]; n_sym points pour la parité sur [0,sym_ymax]. Les ancres spectrales sont utilisées en lot complet. n_y est la résolution des diagnostics, pas le batch PDE. Supervision Gamma : 10×97 points.

Dtype source : float64, champs complexes complex128. Seeds random/NumPy/Torch et CUDA fixées dans le trainer final. Déterminisme demandé et CUBLAS_WORKSPACE_CONFIG=:4096:8 dans le launcher; cela ne certifie pas la reproductibilité bit à bit intermatériels. Module logiciel déclaré par Slurm : pytorch-gpu/py3/2.1.1; versions exhaustives et GPU effectif **INTROUVABLES**.

Historique : 1000 epochs enregistrées; préfit : 0 lignes. Meilleur epoch enregistré **985**, loss **0.07974612052183125**. Le minimum du log est à l’epoch 985. Critère : minimum de loss d’entraînement, pas optimum holdout. Le code évalue la loss avant update et sauvegarde les poids après update : distinguer score enregistré et score recalculé des poids sauvegardés.

Preuves : [These_PINN_KH_RT/experiments/article_redesign/P3_atlas_eigenpair/runs/neutral3_LOW_pQscaled_CIDENSE_FINAL/seed_21234/history.csv](../../results/training_logs/These_PINN_KH_RT/experiments/article_redesign/P3_atlas_eigenpair/runs/neutral3_LOW_pQscaled_CIDENSE_FINAL/seed_21234/history.csv), [These_PINN_KH_RT/experiments/article_redesign/P3_atlas_eigenpair/runs/neutral3_LOW_pQscaled_CIDENSE_FINAL/seed_21234/ci_prefit_history.csv](../../results/training_logs/These_PINN_KH_RT/experiments/article_redesign/P3_atlas_eigenpair/runs/neutral3_LOW_pQscaled_CIDENSE_FINAL/seed_21234/ci_prefit_history.csv), [audit de l’historique](HISTORY_AUDIT.json). Sauvegardes binaires absentes localement; ni état optimiseur ni RNG historique restaurable.

## F. Ancres et références

**CONFIRMÉ par lecture des CSV** : 22 ancres spectrales finales, dont 10 coordonnées retrouvent N340 avec tolérance absolue 1e−10 en M et eta; 12 ne le retrouvent pas. Nombre d’ancres canoniques à l’intérieur du domaine : 10 (ne signifie pas qu’elles ont toutes été entraînées).

Coordonnées exactes et ci conservés sans modification dans [These_PINN_KH_RT/experiments/article_redesign/P3_atlas_eigenpair/runs/neutral3_LOW_pQscaled_CIDENSE_FINAL/seed_21234/ci_anchor_points.csv](../../results/training_logs/These_PINN_KH_RT/experiments/article_redesign/P3_atlas_eigenpair/runs/neutral3_LOW_pQscaled_CIDENSE_FINAL/seed_21234/ci_anchor_points.csv); correspondance calculée ligne à ligne dans [SPECTRAL_ANCHORS.tsv](SPECTRAL_ANCHORS.tsv). Source globale : [These_PINN_KH_RT/experiments/article_redesign/P3_atlas_eigenpair/configs/anchors_N340_canonical.csv](../../configs/global/These_PINN_KH_RT/experiments/article_redesign/P3_atlas_eigenpair/configs/anchors_N340_canonical.csv). La comparaison porte sur les coordonnées; les écarts de ci sont fournis séparément, sans les assimiler à une identité de données.

Ancres Gamma distinctes : 10; preuve [These_PINN_KH_RT/experiments/article_redesign/P3_atlas_eigenpair/runs/neutral3_LOW_pQscaled_CIDENSE_FINAL/seed_21234/gamma_anchor_points.csv](../../results/training_logs/These_PINN_KH_RT/experiments/article_redesign/P3_atlas_eigenpair/runs/neutral3_LOW_pQscaled_CIDENSE_FINAL/seed_21234/gamma_anchor_points.csv); détails [GAMMA_ANCHORS.tsv](GAMMA_ANCHORS.tsv). Les 22 ancres ci comprennent 10 points canoniques et 12 points CI_DENSE; les 10 ancres Gamma ne doivent pas être remplacées par les 22 ancres spectrales. Le CSV gamma_anchor_csv du BASE est absent, mais le CSV d’audit final en conserve les coordonnées utilisées.

Références : solveur spectral RobustSubsonicShootingSolver ([These_PINN_KH_RT/classical_solver/subsonic/robust_subsonic_shooting.py](../../source/classical_solvers/These_PINN_KH_RT/classical_solver/subsonic/robust_subsonic_shooting.py)); banque Gamma construite via Mstab17SubsonicSolver par [These_PINN_KH_RT/experiments/article_redesign/P3_atlas_eigenpair/scripts/build_modal_bank.py](../../source/utilities/These_PINN_KH_RT/experiments/article_redesign/P3_atlas_eigenpair/scripts/build_modal_bank.py) et [These_PINN_KH_RT/src/training/kh_subsonic_trainer.py](../../source/trainers/These_PINN_KH_RT/src/training/kh_subsonic_trainer.py), ligne 467. L’exécution exacte de génération et ses révisions ne sont pas entièrement prouvées.

Entraînement : ancres ci et éventuellement Gamma, plus collocation PDE renouvelée. Diagnostics post-entraînement : 9 points dans [These_PINN_KH_RT/experiments/article_redesign/P3_atlas_eigenpair/runs/neutral3_LOW_pQscaled_CIDENSE_FINAL/seed_21234/diagnostics_summary.csv](../../results/training_logs/These_PINN_KH_RT/experiments/article_redesign/P3_atlas_eigenpair/runs/neutral3_LOW_pQscaled_CIDENSE_FINAL/seed_21234/diagnostics_summary.csv); ils ne sont pas automatiquement un test indépendant. Validation globale : 17 points hors grille attribués ici. Contrôle de coïncidence et distances aux ancres : voir rapport global; un jeu nommé holdout n’est pas une preuve d’absence de réutilisation après réglages.

## G. Résultats et limites

Validation 2048 : **17/17 réussites**, 0 échecs, 0 spectraux et 0 modaux. Identifiants en échec : aucun. Attribution confirmée par le chemin checkpoint dans chaque ligne; elle ne constitue pas un nouvel essai d’inférence.

| Métrique holdout | Moyenne | Minimum | Maximum |
| --- | --- | --- | --- |
| ci_abs_err | 0.0006666445793232355 | 4.362620876860457e-05 | 0.0012083414805204 |
| ci_rel_err_reg | 0.013332891586465823 | 0.000872524175372 | 0.0241668296104081 |
| omega_abs_err | 0.0005720947252826374 | 3.603851262863611e-05 | 0.0010522999194804 |
| p_rel | 0.06369029422755122 | 0.047644139768322 | 0.0841586854982491 |
| p_overlap | 0.9979033441668574 | 0.996452364970452 | 0.9988643731486954 |
| q_rel | 0.15726508145787668 | 0.1200771961290624 | 0.1983405450120869 |
| q_overlap | 0.9873243602085343 | 0.98013438148932 | 0.9930231911317672 |
| gamma_rel | 0.845168543653981 | 0.7354179818456963 | 0.9255770192472464 |


Aux ancres (CSV historique) :

| ci_anchor_mae_abs | ci_anchor_linf_abs | ci_anchor_rel_rmse_scaled |
| --- | --- | --- |
| 0.0007288442149242157 | 0.001370767020203091 | 0.016370409225354054 |


Résidus physiques et BC : valeurs d’entraînement dans [HISTORY_AUDIT.json](HISTORY_AUDIT.json), lignes meilleure et terminale. Le CSV holdout n’en contient pas : **INTROUVABLES hors ancres pour ce test**. Les erreurs u/v/rho, profils et diagnostics disponibles sont préservés dans les résultats de cet expert; métriques agrégées [VALIDATION_METRICS.json](VALIDATION_METRICS.json).

**Limites individuelles** : checkpoint binaire absent; révision du producteur exécuté inconnue; producteur BASE documenté par log, mais identité binaire et paramètres complets non certifiés; métadonnée initialisation finale contradictoire. Toute reproduction depuis zéro exige de lever ces lacunes. Aucune lacune n’est une preuve de disparition sur Jean Zay.

## Conséquences pour les futures ablations

Conserver comme référence documentaire les particularités ci-dessus. Pour A, décider explicitement comment faire varier les ancres de phase primaire, de préfit/joint et les ancres Gamma lorsqu’elles diffèrent. Pour B, décider comment attribuer famille, taille, pondérations, domaine y et stratégie d’initialisation aux nouvelles régions. La conservation ou l’adaptation du raffinement CI dense avec champ figé, de la banque Gamma et de son effet sur le clipping demande une décision explicite. Aucune de ces décisions n’est prise ici.

### Preuve supplémentaire du BASE LOW

[These_PINN_KH_RT/experiments/article_redesign/P3_atlas_eigenpair/logs/N3LQ_616584_0.out](../../results/training_logs/These_PINN_KH_RT/experiments/article_redesign/P3_atlas_eigenpair/logs/N3LQ_616584_0.out); ancres déclarées : [These_PINN_KH_RT/experiments/article_redesign/P3_atlas_eigenpair/configs/anchors_N340_N3_FINAL_LOW.csv](../../configs/global/These_PINN_KH_RT/experiments/article_redesign/P3_atlas_eigenpair/configs/anchors_N340_N3_FINAL_LOW.csv); banque : [These_PINN_KH_RT/experiments/article_redesign/P3_atlas_eigenpair/modal_bank/N340_manifest_N3_FINAL_LOW.csv](../../data/modal/These_PINN_KH_RT/experiments/article_redesign/P3_atlas_eigenpair/modal_bank/N340_manifest_N3_FINAL_LOW.csv). Le meilleur epoch 985 du BASE et celui du final ont des losses différentes; ne pas les confondre. Voir [reconstruction N3](../../reports/N3_BASE_RECONSTRUCTION.md).

### Environnement documenté et essais échoués

Le stderr du run réussi précise CUDA 11.8.0, cuDNN 8.7.0.84, NCCL 2.18.5-1, GCC 8.5.0, OpenMPI 4.1.5, MKL 2020.4 et MAGMA 2.7.1 : [These_PINN_KH_RT/experiments/article_redesign/P3_atlas_eigenpair/logs/N3CIDENSE_680387_0.err](../../results/training_logs/These_PINN_KH_RT/experiments/article_redesign/P3_atlas_eigenpair/logs/N3CIDENSE_680387_0.err). Les runs 624726 (CuBLAS déterministe), 625067 (autograd sur tenseurs gelés) et 679992 (import scripts) échouent; leurs sorties ne sont pas les producteurs finaux. Voir [reconstruction N3](../../reports/N3_BASE_RECONSTRUCTION.md).

Les diagnostics post-entraînement sont également agrégés dans [DIAGNOSTICS_SUMMARY.tsv](DIAGNOSTICS_SUMMARY.tsv). Cette table ne remplace pas la validation globale.

## H. Complément du master historique — 20 octobre 2026

**CONFIRMÉ** : l’archive récupérée correspond à l’empreinte antérieure; 5 preuves directement référencées ici ont été comparées membre par membre. Aucun paramètre d’entraînement de ce rapport n’est remplacé. Le supplément renforce la provenance documentaire, sans transformer l’identité du snapshot en preuve du code exécuté.

- [experiments/article_redesign/P3_atlas_eigenpair/runs/neutral3_LOW_pQscaled_CIDENSE_FINAL/seed_21234/ci_anchor_points.csv](../../evidence/master_snapshot/repo/experiments/article_redesign/P3_atlas_eigenpair/runs/neutral3_LOW_pQscaled_CIDENSE_FINAL/seed_21234/ci_anchor_points.csv) — SHA256 `449efad40416e0c16f6fca96cd058fd86d3ce0620f8da75a11f3479a5befd167`.
- [experiments/article_redesign/P3_atlas_eigenpair/runs/neutral3_LOW_pQscaled_CIDENSE_FINAL/seed_21234/gamma_anchor_points.csv](../../evidence/master_snapshot/repo/experiments/article_redesign/P3_atlas_eigenpair/runs/neutral3_LOW_pQscaled_CIDENSE_FINAL/seed_21234/gamma_anchor_points.csv) — SHA256 `3a2b99b7c05c5616d9987087511be08d0f8d562172f9c50c1c6e075f044dda58`.
- [experiments/article_redesign/P3_atlas_eigenpair/runs/neutral3_LOW_pQscaled_CIDENSE_FINAL/seed_21234/joint_training_metadata.json](../../evidence/master_snapshot/repo/experiments/article_redesign/P3_atlas_eigenpair/runs/neutral3_LOW_pQscaled_CIDENSE_FINAL/seed_21234/joint_training_metadata.json) — SHA256 `2ad478dd6e6840636a5c7175eb8df5847a5d37b343dfef6ab3d602ffc324bfb9`.
- [experiments/article_redesign/P3_atlas_eigenpair/scripts/train_p3_atlas_chart_joint_eigenpair.py](../../evidence/master_snapshot/repo/experiments/article_redesign/P3_atlas_eigenpair/scripts/train_p3_atlas_chart_joint_eigenpair.py) — SHA256 `29bc71cc9c4183e22189510cbbbbb7b2b294b06786c806ee4ee34c4f475a14d1`.
- [experiments/article_redesign/P3_atlas_eigenpair/validation/GLOBAL_CIDENSE_FINAL/holdout_2048/holdout_2048_results.csv](../../evidence/master_snapshot/repo/experiments/article_redesign/P3_atlas_eigenpair/validation/GLOBAL_CIDENSE_FINAL/holdout_2048/holdout_2048_results.csv) — SHA256 `c6fd1eea6c189115541ff527af3441614c8ceb34283f9b3ec91b0c0abd60ec76`.

**Classification** : domaines et grilles sont des adaptations locales explicites; capacité, collocation, durée et pondérations sont des réglages locaux substantiels, avec justification historique incomplète. La représentation `pQscaled` est une variante méthodologique du champ. La reprise des deux branches, le champ figé, le préfit nul et Gamma placent cet expert dans le protocole N3 distinct des 48 autres.

**INFÉRÉ** : les réglages répondent aux difficultés locales; leur prescription a priori exhaustive n’est pas démontrée. **INTROUVABLE** : les poids et preuves amont déjà signalés restent absents de cette archive. Voir [conclusion méthodologique](../../reports/METHOD_CLASSIFICATION_CONCLUSION.md) et [bilan de l’archive](../../reports/MASTER_SNAPSHOT_COMPLEMENT.md).


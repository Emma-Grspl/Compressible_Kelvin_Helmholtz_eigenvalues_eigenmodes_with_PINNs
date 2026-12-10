# Procédure de validation dynamique P1/P2 — HPC V1

Cette procédure ne relance aucun entraînement. Elle travaille dans
`/lustre/fswork/projects/rech/fdb/usv13rn/KH_SUBSONIC_P12_VALIDATION/V1`,
copie au plus les trois checkpoints canaris vers un staging WORK en lecture
seule et ne modifie jamais leurs sources historiques.

## 1. Contenu du paquet léger

Depuis le Mac, exécuter exactement :

```bash
cd /path/to/parent/of/KH_ARTICLE_SUBSONIC

ssh usv13rn@jean-zay.idris.fr \
  'mkdir -p /lustre/fswork/projects/rech/fdb/usv13rn/KH_SUBSONIC_P12_VALIDATION/V1/package /lustre/fswork/projects/rech/fdb/usv13rn/KH_SUBSONIC_P12_VALIDATION/V1/logs /lustre/fswork/projects/rech/fdb/usv13rn/KH_SUBSONIC_P12_VALIDATION/V1/runs'

rsync -av --relative \
  KH_ARTICLE_SUBSONIC/src/pinn/reconstruction/P12_PINN_TRAINER_V1 \
  KH_ARTICLE_SUBSONIC/src/pinn/p1_p2_partial_snapshot/src/physics/kh_subsonic_residual.py \
  KH_ARTICLE_SUBSONIC/results/p1/fixed_M_alpha_snapshot/frozen_campaign/run_p1_single_point_physics_only_20k.py \
  KH_ARTICLE_SUBSONIC/results/p1/fixed_M_alpha_snapshot/frozen_campaign/analysis/P1_FREEZE_SHA256.txt \
  KH_ARTICLE_SUBSONIC/results/p1/fixed_M_alpha_snapshot/frozen_campaign/runs_20k/seed_*/config.csv \
  KH_ARTICLE_SUBSONIC/results/p1/fixed_M_alpha_snapshot/frozen_campaign/runs_20k/seed_1234/history.csv \
  KH_ARTICLE_SUBSONIC/results/p2/fixed_M_alpha_sweep_snapshot/frozen_campaign/run_p2_fixed_mach_alpha_sweep.py \
  KH_ARTICLE_SUBSONIC/results/p2/fixed_M_alpha_sweep_snapshot/frozen_campaign/analysis/P2_FREEZE_SHA256.txt \
  KH_ARTICLE_SUBSONIC/results/p2/fixed_M_alpha_sweep_snapshot/frozen_campaign/analysis/P2_CODE_PROVENANCE_SHA256.txt \
  KH_ARTICLE_SUBSONIC/results/p2/fixed_M_alpha_sweep_snapshot/frozen_campaign/analysis/P2_FINAL_AUDIT_METADATA.json \
  KH_ARTICLE_SUBSONIC/results/p2/fixed_M_alpha_sweep_snapshot/frozen_campaign/analysis/P2_FINAL_spectral_points.csv \
  KH_ARTICLE_SUBSONIC/results/p2/fixed_M_alpha_sweep_snapshot/frozen_campaign/analysis/P2_FINAL_anchor_points.csv \
  KH_ARTICLE_SUBSONIC/results/p2/fixed_M_alpha_sweep_snapshot/frozen_campaign/analysis/P2_FINAL_gamma_points.csv \
  KH_ARTICLE_SUBSONIC/results/p2/fixed_M_alpha_sweep_snapshot/frozen_campaign/analysis/P2_FINAL_modal_points.csv \
  KH_ARTICLE_SUBSONIC/results/p2/fixed_M_alpha_sweep_snapshot/frozen_campaign/analysis/P2_FINAL_physics_audit.csv \
  KH_ARTICLE_SUBSONIC/results/p2/fixed_M_alpha_sweep_snapshot/frozen_campaign/analysis/P2_FINAL_run_summary.csv \
  KH_ARTICLE_SUBSONIC/results/p2/fixed_M_alpha_sweep_snapshot/frozen_campaign/runs/physics_only/seed_1234/config.csv \
  KH_ARTICLE_SUBSONIC/results/p2/fixed_M_alpha_sweep_snapshot/frozen_campaign/runs/hybrid/seed_1234/config.csv \
  KH_ARTICLE_SUBSONIC/validation/provenance/publication_v1_manifests/REMOTE_HPC_ASSETS.csv \
  KH_ARTICLE_SUBSONIC/validation/provenance/publication_v1_manifests/SHA256_VERIFICATION.csv \
  usv13rn@jean-zay.idris.fr:/lustre/fswork/projects/rech/fdb/usv13rn/KH_SUBSONIC_P12_VALIDATION/V1/package/
```

Cette liste n'inclut ni checkpoint, ni dataset, ni ancien résultat N340. Le
plus gros élément est l'historique P1 seed 1234, nécessaire à la comparaison
terminale `ci_mid`.

## 2. Préflight de l'environnement

Se connecter puis activer uniquement dans le shell courant le module déjà
utilisé par les campagnes figées :

```bash
ssh usv13rn@jean-zay.idris.fr
module purge
module load pytorch-gpu/py3/2.1.1
export PYTHON_BIN="$(command -v python3 || command -v python)"
/lustre/fswork/projects/rech/fdb/usv13rn/KH_SUBSONIC_P12_VALIDATION/V1/package/KH_ARTICLE_SUBSONIC/src/pinn/reconstruction/P12_PINN_TRAINER_V1/HPC_VALIDATION_V1/ENVIRONMENT_PREFLIGHT.sh --environment-only
```

Le script consigne Python, PyTorch, CUDA, NumPy, pandas, SciPy et les chemins
réels des deux modules importés. Il échoue si un module provient de
`KH_SUBSONIC_ARTICLE_WORKING` ou `These_PINN_KH_RT`. Le chargement d'un module
est local au shell/job et ne modifie pas l'environnement global.

Si `pytorch-gpu/py3/2.1.1` n'est plus publié, arrêter la procédure et conserver
la sortie de `module spider pytorch-gpu`. Ne pas installer dans l'environnement
global. Une éventuelle reconstruction isolée devra être créée dans un nouveau
dossier WORK et documenter son lock avant de reprendre les tests.

## 3. Localisation stricte des trois checkpoints

STORE doit être consulté depuis `prepost`, jamais depuis `cpu_p1` :

```bash
srun --partition=prepost --account=fdb@cpu --ntasks=1 --time=00:15:00 --pty bash
module purge
module load pytorch-gpu/py3/2.1.1
export PYTHON_BIN="$(command -v python3 || command -v python)"
/lustre/fswork/projects/rech/fdb/usv13rn/KH_SUBSONIC_P12_VALIDATION/V1/package/KH_ARTICLE_SUBSONIC/src/pinn/reconstruction/P12_PINN_TRAINER_V1/HPC_VALIDATION_V1/ENVIRONMENT_PREFLIGHT.sh --locate-checkpoints
```

Inspecter ensuite :

```bash
column -s, -t < /lustre/fswork/projects/rech/fdb/usv13rn/KH_SUBSONIC_P12_VALIDATION/V1/preflight_v1/CHECKPOINT_RESOLUTION.csv
```

La recherche teste seulement le chemin WORK exact et le même chemin sous les
deux racines STORE subsoniques autorisées. Elle ne lance aucun `find`.

Après trois statuts `EXACT_SOURCE`, créer explicitement le staging WORK :

```bash
/lustre/fswork/projects/rech/fdb/usv13rn/KH_SUBSONIC_P12_VALIDATION/V1/package/KH_ARTICLE_SUBSONIC/src/pinn/reconstruction/P12_PINN_TRAINER_V1/HPC_VALIDATION_V1/ENVIRONMENT_PREFLIGHT.sh --stage-checkpoints
exit
```

Le staging refuse une collision divergente, recalcule chaque SHA256 après
copie et place les fichiers en mode lecture seule. Les originaux restent
inchangés.

## 4. Validation CPU — autorité principale

```bash
mkdir -p /lustre/fswork/projects/rech/fdb/usv13rn/KH_SUBSONIC_P12_VALIDATION/V1/logs
sbatch /lustre/fswork/projects/rech/fdb/usv13rn/KH_SUBSONIC_P12_VALIDATION/V1/package/KH_ARTICLE_SUBSONIC/src/pinn/reconstruction/P12_PINN_TRAINER_V1/HPC_VALIDATION_V1/HPC_VALIDATE_CPU.slurm
```

Le job exécute les tests unitaires, compare les schémas, appelle directement
`model.load_state_dict(state, strict=True)` sans remapping, puis compare :

- le `ci_mid` P1 terminal à l'historique epoch 20 000 ;
- les 121 valeurs `ci_pred`, erreurs absolues et relatives de chaque variante P2 ;
- les conventions `c = i c_i`, Riccati et normalisation d'alpha.

Toute incompatibilité stricte arrête le pipeline avant la comparaison
scientifique. Les JSON de schéma et l'exception doivent être conservés avant
toute correction de la reconstruction.

## 5. Validation GPU — parité facultative

Le calcul ne nécessite pas scientifiquement un GPU. Ce second job vérifie
uniquement la parité CUDA et ne doit être soumis qu'après réussite CPU :

```bash
sbatch /lustre/fswork/projects/rech/fdb/usv13rn/KH_SUBSONIC_P12_VALIDATION/V1/package/KH_ARTICLE_SUBSONIC/src/pinn/reconstruction/P12_PINN_TRAINER_V1/HPC_VALIDATION_V1/HPC_VALIDATE_GPU.slurm
```

Les scripts n'utilisent pas `#SBATCH --mem`, n'accèdent pas à STORE et écrivent
dans un nouveau dossier portant le job ID.

## 6. Interprétation et récupération des résultats

Un succès spectral exige simultanément les trois chargements stricts et zéro
échec numérique avec `atol=rtol=1e-6`. Les tolérances sont enregistrées dans
`inference_summary.json` et chaque différence dans
`frozen_inference_comparison.csv`.

Les tables figées ne contiennent pas les profils bruts `kappa/q` des trois
checkpoints 20k. Elles conservent uniquement des métriques modales dérivées.
Le script déclare donc `BLOCKED_RAW_REFERENCE_ABSENT` et ne substitue pas un
solveur classique divergent. Cela interdit de déclarer l'inférence modale
entièrement validée tant que ces profils certifiés ne sont pas fournis.

Depuis le Mac :

```bash
mkdir -p /path/to/P12_HPC_RESULTS_V1
rsync -av usv13rn@jean-zay.idris.fr:/lustre/fswork/projects/rech/fdb/usv13rn/KH_SUBSONIC_P12_VALIDATION/V1/runs/ /path/to/P12_HPC_RESULTS_V1/
```

Reporter enfin les statuts dans `RESULTS_TEMPLATE.md` sans modifier les tables
historiques.

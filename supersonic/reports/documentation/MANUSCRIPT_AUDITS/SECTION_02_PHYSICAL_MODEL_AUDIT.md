# Audit scientifique ciblé — Section 2 « Compressible shear-layer spectral problem »

**Date de l'audit :** 2026-12-09  
**Périmètre :** implémentations, données figées et documents des repositories `KH_ARTICLE_SUPERSONIC` et, pour la vérification d'équivalence uniquement, `KH_ARTICLE_SUBSONIC`.  
**Opérations exclues :** aucun entraînement, shooting, calcul classique, benchmark ou reconstruction modale n'a été lancé. L'audit repose sur l'inspection statique des sources et sur l'agrégation en lecture seule de métadonnées/CSV/JSON déjà présents. Aucun fichier du repository subsonique n'a été modifié.

## Légende des statuts

- **VÉRIFIÉE** : l'affirmation est explicitement implémentée ou enregistrée dans un produit figé, avec des sources concordantes.
- **PARTIELLEMENT VÉRIFIÉE** : une partie est explicitement implémentée, mais l'interprétation physique, la portée globale ou une convention primitive n'est pas documentée/certifiée.
- **NON ÉTABLIE** : les sources inspectées ne permettent pas de soutenir l'affirmation.

## Résumé exécutif

1. Les deux projets utilisent la même équation modale de pression autour de la couche de cisaillement normalisée (U(y)=\tanh y), la même variable de Riccati (\gamma=p_y/p=\kappa+iq), les mêmes exposants asymptotiques et la même convention de taux de croissance (\omega_i=\alpha c_i).
2. La convention temporelle explicite du projet supersonique est
   \[
   \exp\!\left[i\alpha(x-ct)\right],\qquad c=c_r+i c_i,
   \]
   d'où une amplification temporelle (\exp(\alpha c_i t)). Le projet subsonique impose en plus la branche (c_r=0), donc (c=i c_i).
3. Le repository ne documente pas suffisamment les échelles dimensionnelles primitives pour définir sans ambiguïté le Mach utilisé (Mach d'un courant, demi-saut de vitesse sur célérité du son, Mach convectif, etc.). Il ne faut pas inventer cette définition dans le manuscrit. La seule définition auditée est le paramètre sans dimension (M) tel qu'il apparaît dans (1-M^2(U-c)^2) et dans (\rho'=M^2p').
4. Les reconstructions théoriques (p_y,\rho',u',v') sont présentes dans les sources, mais la banque FIX1 supersonique et son évaluation finale stockent/évaluent principalement (p), (p_y) ou (\kappa,q,\log|p|). Les champs primitifs (u',v',\rho') ne sont pas des sorties finales persistées de l'évaluation directe supersonique.
5. La condition (c_r\ge0) du solveur supersonique est un choix numérique/de représentation de demi-branche, pas une condition d'admissibilité physique démontrée. Un audit du même repository utilise la symétrie spectrale (c\mapsto-\overline c).
6. FIX1 contient 2 000 eigenpaires instables échantillonnées sur (1\le M\le2), (0.05\le\alpha\le0.359653866), toutes avec (c_i>0). Ce support ne contient ni points stables ni frontière neutre certifiée.
7. L'identité globale de la famille FIX1 avec une branche de Blumen n'est pas démontrée. Une continuation locale ancrée sur des contours digitalisés de Blumen favorise, à ((M,\alpha)=(1.1,0.09)), une racine basse distincte de la racine haute de la provenance REF2000. Le rapport final déclare explicitement `global_blumen_branch_certification_newly_proven: false`.

## Index des chemins cités sous forme courte

Les noms courts employés dans les réponses ci-dessous renvoient exactement aux fichiers suivants :

| Nom court | Chemin exact depuis la racine du repository concerné |
|---|---|
| `test_kappa_q_modulus_reconstruction.py` | `KH_ARTICLE_SUPERSONIC/07_SHOOTING_BENCHMARK/PIPELINE/test_kappa_q_modulus_reconstruction.py` |
| `p1_riccati_physical_v1.py` | `KH_ARTICLE_SUPERSONIC/07_SHOOTING_BENCHMARK/PIPELINE/p1_riccati_physical_v1.py` |
| `solve_reconstruct_dense_supersonic_modes.py` | `KH_ARTICLE_SUPERSONIC/08_RUNTIME/WORK/KH_SUP_REF2000_V1/p1_calibration_v1/code/scripts/shooting/solve_reconstruct_dense_supersonic_modes.py` |
| `export_fixed_mach_s4m4_assets.py` | `KH_ARTICLE_SUPERSONIC/02_PIPELINES/SHARED_DEPENDENCIES/objects/2b6d25c05fde8c83695aeafefa1b6c6fd2c86ab201dc90d2b858164707f6a88a/export_fixed_mach_s4m4_assets.py` |
| `blumen_continuation_v1.py` | `KH_ARTICLE_SUPERSONIC/08_RUNTIME/WORK/KH_SUP_REF2000_V1/experiments/stage4_expert_tuning/tools/blumen_continuation_v1.py` |
| `blumen_reverse_sym_v2.py` | `KH_ARTICLE_SUPERSONIC/08_RUNTIME/WORK/KH_SUP_REF2000_V1/experiments/stage4_expert_tuning/tools/blumen_reverse_sym_v2.py` |
| `blumen_modal_continuity_v3.py` | `KH_ARTICLE_SUPERSONIC/08_RUNTIME/WORK/KH_SUP_REF2000_V1/experiments/stage4_expert_tuning/tools/blumen_modal_continuity_v3.py` |
| `01_MODAL_CONTINUITY.json` | `KH_ARTICLE_SUPERSONIC/08_RUNTIME/WORK/KH_SUP_REF2000_V1/experiments/stage4_expert_tuning/classical_A2_Blumen_modal_continuity_v3/01_MODAL_CONTINUITY.json` |
| `02_VERDICT.json` | `KH_ARTICLE_SUPERSONIC/08_RUNTIME/WORK/KH_SUP_REF2000_V1/experiments/stage4_expert_tuning/classical_A2_Blumen_reverse_sym_v2/02_VERDICT.json` |
| `p3_two_branch_diag_v3/README.md` | `KH_ARTICLE_SUPERSONIC/08_RUNTIME/WORK/KH_SUP_REF2000_V1/p3_two_branch_diag_v3/README.md` |
| `p3_two_branch_diag_v3/results/task_001/RESULT.json` | `KH_ARTICLE_SUPERSONIC/08_RUNTIME/WORK/KH_SUP_REF2000_V1/p3_two_branch_diag_v3/results/task_001/RESULT.json` |
| `CLASSICAL_FINAL_REPORT.json` | `KH_ARTICLE_SUPERSONIC/03_REFERENCES/CLASSICAL_FINAL_REPORT.json` |
| `REF2000_CLASSICAL_2000.csv` | `KH_ARTICLE_SUPERSONIC/03_REFERENCES/REF2000_CLASSICAL_2000.csv` |
| `shooting_subsonic.py` | `KH_ARTICLE_SUBSONIC/src/classical/subsonic/shooting_subsonic.py` |
| `kh_subsonic_residual.py` | `KH_ARTICLE_SUBSONIC/src/pinn/p1_p2_partial_snapshot/src/physics/kh_subsonic_residual.py` |
| runtime subsonique `metrics.py` | `KH_ARTICLE_SUBSONIC/results/p3/c50_all17_campaigns/C50_N680_N720_N800_SEED_REPRO_V1_20261107/N720/seed_3456/source/runtime/metrics.py` |
| runtime subsonique `joint.py` | `KH_ARTICLE_SUBSONIC/results/p3/c50_all17_campaigns/C50_N680_N720_N800_SEED_REPRO_V1_20261107/N720/seed_3456/source/runtime/joint.py` |

---

# 2.1. Physical configuration and normal-mode formulation

## 2.1.1. Profil de vitesse de base

**1. Réponse exacte.** Le profil effectivement utilisé est
\[
U(y)=\tanh y,\qquad U'(y)=1-U(y)^2=\operatorname{sech}^2y,
\]
avec (U(-\infty)=-1) et (U(+\infty)=+1).

**2. Sources et fonctions.**

- Supersonique : `07_SHOOTING_BENCHMARK/PIPELINE/test_kappa_q_modulus_reconstruction.py`, `base_flow` et `base_flow_prime`, lignes 61–67 ; `p1_riccati_physical_v1.py`, `flow`, lignes 166–168.
- Subsonique : `KH_ARTICLE_SUBSONIC/src/classical/subsonic/shooting_subsonic.py`, `base_velocity` et `base_velocity_derivative`, lignes 85–95.

**3. Implémentation pertinente.** `return np.tanh(y)` et `return 1.0 - u * u` dans le solveur supersonique ; forme exponentiellement stable mais algébriquement identique dans le solveur subsonique.

**4. Statut.** **VÉRIFIÉE.**

**5. Contradictions.** Aucune contradiction scientifique trouvée. La documentation supersonique `DOCUMENTATION/PHYSICAL_MODEL.md:3–11` concorde avec le code.

## 2.1.2. Hypothèses sur la densité et la pression de base

**1. Réponse exacte.** Le problème réduit codé est compatible avec une densité de base et une pression thermodynamique de base uniformes : aucune dérivée de densité ou de pression de base n'apparaît dans l'ODE, et la reconstruction utilise (\rho'=M^2p'). En revanche, les sources transférées n'énoncent ni les valeurs normalisées de (\bar\rho) et (\bar p), ni l'équation d'état, ni un rapport de chaleurs spécifiques. On ne peut donc pas présenter ces détails comme vérifiés par le repository.

**2. Sources et fonctions.**

- Supersonique : `02_PIPELINES/SHARED_DEPENDENCIES/objects/2b6d25c05fde8c83695aeafefa1b6c6fd2c86ab201dc90d2b858164707f6a88a/export_fixed_mach_s4m4_assets.py`, `reconstruct_primitive_fields`, lignes 245–315, spécialement 305–308.
- Subsonique : `KH_ARTICLE_SUBSONIC/results/p3/c50_all17_campaigns/C50_N680_N720_N800_SEED_REPRO_V1_20261107/N720/seed_3456/source/runtime/metrics.py`, `fields_from_pq`, lignes 81–114, spécialement 97–101.
- Documentation : `DOCUMENTATION/PHYSICAL_MODEL.md:11` précise que les unités dimensionnelles ne sont pas affirmées.

**3. Relations pertinentes.**
\[
\rho'=M^2p',
\]
et l'ODE ne contient que (U,U',M,\alpha,c,p).

**4. Statut.** **PARTIELLEMENT VÉRIFIÉE.** Uniformité compatible avec l'implémentation ; normalisation primitive et thermodynamique **NON ÉTABLIE**.

**5. Contradictions.** Aucun code ne contredit l'hypothèse uniforme, mais aucun document racine ne la formule avec les échelles primitives nécessaires. Le manuscrit devra soit rester au niveau du modèle réduit, soit fournir une source théorique externe explicite.

## 2.1.3. Conventions de normalisation

**1. Réponse exacte.** Les normalisations effectivement observables sont : (U_\infty=\pm1), une coordonnée (y) telle que (U=\tanh y), et des paramètres (M,\alpha,c,p) sans dimension. L'amplitude et la phase globales de l'eigenmode sont arbitraires. La reconstruction classique supersonique fixe numériquement (\max_y|p|=1) et (\phi(y_m)=0) au point de raccord ; PINN_02 utilise une jauge centrale (p(0)=1+0i). Ces choix de jauge ne sont pas une normalisation physique de pression.

**2. Sources et fonctions.**

- `test_kappa_q_modulus_reconstruction.py`, `reconstruct_mode`, lignes 231–299 : raccord, (\phi(y_m)=0), normalisation par le maximum.
- `solve_reconstruct_dense_supersonic_modes.py`, `reconstruct_mode`, lignes 183–213 : décalage de (\log|p|), phase nulle au raccord.
- `09_ARTICLE_ASSETS/PINN02_ACTIVE_CONFIGURATION_AUDIT.md:27` : jauge centrale de PINN_02.
- `DOCUMENTATION/PHYSICAL_MODEL.md:11` : absence d'affirmation dimensionnelle.

**3. Extraits pertinents.**
\[
p=|p|e^{i\phi},\quad \phi(y_m)=0,\quad |p|\leftarrow |p|/\max|p|.
\]

**4. Statut.** **PARTIELLEMENT VÉRIFIÉE.** Les jauges numériques sont vérifiées ; les échelles dimensionnelles ayant mené aux variables sans dimension ne sont pas établies.

**5. Contradictions.** Plusieurs jauges coexistent sans contradiction : maximum modal, phase au point de raccord, ou jauge centrale. Il serait incorrect de les présenter comme une unique normalisation physique commune.

## 2.1.4. Définition du nombre de Mach

**1. Réponse exacte.** Le repository définit opérationnellement (M) par son apparition dans
\[
R(y)=1-M^2[U(y)-c]^2
\]
et dans (\rho'=M^2p'). Il ne documente pas l'échelle de vitesse et la célérité acoustique utilisées pour construire (M). Il n'est donc pas possible de décider à partir des sources inspectées s'il faut l'appeler Mach d'un courant, Mach basé sur le demi-saut, ou Mach convectif.

**2. Sources et fonctions.** `test_kappa_q_modulus_reconstruction.py`, `coefficients`, lignes 70–80 ; `export_fixed_mach_s4m4_assets.py`, lignes 305–308.

**3. Implémentation pertinente.** `R = 1.0 - Mach**2 * (u - c) ** 2`.

**4. Statut.** **NON ÉTABLIE** pour la définition primitive ; **VÉRIFIÉE** pour le rôle algébrique du paramètre (M).

**5. Contradictions.** Les figures et documents l'appellent simplement « Mach number ». Ce libellé est plus général que la définition effectivement récupérable ; aucune contradiction numérique, mais une lacune de définition à combler avant rédaction.

## 2.1.5. Convention des modes normaux

**1. Réponse exacte.** La convention supersonique explicite est
\[
f'(x,y,t)=\hat f(y)\exp[i\alpha(x-ct)],
\qquad c=c_r+i c_i.
\]

**2. Sources et fonctions.** `export_fixed_mach_s4m4_assets.py`, docstring de `reconstruct_primitive_fields`, lignes 245–255, notamment ligne 252.

**3. Extrait pertinent.** `with normal-mode convention exp(i alpha (x-c t))`.

**4. Statut.** **VÉRIFIÉE** pour le supersonique. Pour le subsonique, la même convention est **PARTIELLEMENT VÉRIFIÉE** par les signes des relations de reconstruction et par (\omega_i=\alpha c_i), mais aucune phrase aussi explicite n'a été trouvée dans la source canonique inspectée.

**5. Contradictions.** Aucune convention opposée n'a été trouvée.

## 2.1.6. Vitesse de phase complexe et taux de croissance

**1. Réponse exacte.** (c=c_r+i c_i), (\omega=\alpha c), donc
\[
\omega_r=\alpha c_r,\qquad \omega_i=\alpha c_i.
\]
Avec la convention précédente, (c_i>0) donne une croissance temporelle (e^{\alpha c_i t}), (c_i=0) un mode neutre, et (c_i<0) un mode amorti.

**2. Sources et fonctions.**

- Supersonique : `p1_riccati_physical_v1.py`, `solve_once`, lignes 386–415 (`omega_i: alpha * ci`).
- Subsonique : `shooting_subsonic.py`, lignes 3–17 et 292–299.

**3. Équation pertinente.**
\[
e^{i\alpha(x-ct)}=e^{i\alpha(x-c_rt)}e^{\alpha c_it}.
\]

**4. Statut.** **VÉRIFIÉE.**

**5. Contradictions.** Aucune.

## 2.1.7. Équivalence avec le projet subsonique

**1. Réponse exacte.** Le profil, l'ODE de pression, la variable de Riccati, les conditions asymptotiques, les relations primitives et (\omega_i=\alpha c_i) sont algébriquement identiques. La différence spectrale imposée par le projet subsonique est (c_r=0), alors que le projet supersonique résout (c_r) et (c_i).

**2. Sources et fonctions.** Supersonique : sources précédentes. Subsonique : `shooting_subsonic.py:53–61, 96–126, 141–153` ; `kh_subsonic_residual.py:61–95, 216–332`.

**3. Relation pertinente.** Subsonique : `c = 1j * ci`; supersonique : `c = complex(cr, ci)`.

**4. Statut.** **VÉRIFIÉE** au niveau du problème réduit ; **PARTIELLEMENT VÉRIFIÉE** au niveau des échelles physiques primitives non documentées.

**5. Contradictions.** Il serait contradictoire avec le code de décrire le régime supersonique comme une autre équation gouvernante. La différence implémentée porte sur le régime spectral et la sélection de branche, pas sur la forme de l'ODE.

---

# 2.2. Governing pressure equation and variable reconstruction

## 2.2.1. Équation différentielle exacte des solveurs classiques supersoniques

**1. Réponse exacte.** L'équation intégrée est
\[
p_{yy}-\frac{2U'}{U-c}p_y-\alpha^2\left[1-M^2(U-c)^2\right]p=0,
\qquad U=\tanh y.
\]
La forme sans division équivalente, lorsque (U-c\ne0), est
\[
(U-c)p_{yy}-2U'p_y+\alpha^2\left[M^2(U-c)^2-1\right]p=0.
\]

**2. Sources et fonctions.**

- `test_kappa_q_modulus_reconstruction.py`, `coefficients`, lignes 70–80 ; `numerical_residuals`, lignes 302–333.
- `p1_riccati_physical_v1.py`, `gamma_rhs`, lignes 171–184.
- `export_fixed_mach_s4m4_assets.py`, docstring lignes 245–252.

**3. Extraits/équations.** `P=-2U'/(U-c)`, `R=1-M^2(U-c)^2`, puis `residual=p_yy+P*p_y-alpha^2*R*p`.

En posant (\gamma=p_y/p),
\[
\gamma_y=-\gamma^2-P\gamma+\alpha^2R,
\quad P=-\frac{2U'}{U-c},\quad R=1-M^2(U-c)^2.
\]

**4. Statut.** **VÉRIFIÉE.**

**5. Contradictions.** Aucune entre solveur, test de reconstruction et documentation.

## 2.2.2. Équivalence avec l'équation de pression subsonique

**1. Réponse exacte.** L'équation est exactement la même. Dans le résidu cartésien subsonique, elle est codée sous la forme multipliée par (U-c), avec (c=i c_i). Dans le solveur de Riccati subsonique, elle est codée sous la même forme divisée que le supersonique.

**2. Sources et fonctions.** `KH_ARTICLE_SUBSONIC/src/pinn/p1_p2_partial_snapshot/src/physics/kh_subsonic_residual.py`, `pressure_ode_residual`, lignes 216–332 ; `shooting_subsonic.py`, `riccati_rhs`, lignes 141–153.

**3. Extrait pertinent.** Aux lignes 330–331 du résidu subsonique, les parties réelle et imaginaire assemblent
\[
(U-c)p_{yy}-2U'p_y+\alpha^2[M^2(U-c)^2-1]p.
\]

**4. Statut.** **VÉRIFIÉE.**

**5. Contradictions.** Aucune ; la différence d'écriture peut donner l'impression de deux équations, mais elles sont algébriquement équivalentes hors point critique.

## 2.2.3. Convention pour la pression et sa dérivée physique

**1. Réponse exacte.** (p(y)) est l'amplitude modale complexe de pression, définie à une constante complexe globale près. (p_y=dp/dy) est la dérivée par rapport à la coordonnée physique **nondimensionnelle** (y). Dans la représentation de Riccati,
\[
\gamma=\frac{p_y}{p}=\kappa+iq,qquad p_y=(\kappa+iq)p.
\]
Attention : dans le solveur de Riccati, `q` signifie (\operatorname{Im}\gamma=\phi_y), tandis que dans plusieurs banques et runtimes subsoniques, `q` signifie directement (p_y).

**2. Sources et fonctions.**

- Supersonique : `test_kappa_q_modulus_reconstruction.py`, lignes 240–286 ; `F04_INFERENCE_EXPORT_SPEC.md:24–35`.
- Subsonique : `KH_ARTICLE_SUBSONIC/results/p3/c50_all17_campaigns/C50_N680_N720_N800_SEED_REPRO_V1_20261107/N720/seed_3456/source/runtime/metrics.py`, `fields_from_pq`, lignes 81–114 ; `KH_ARTICLE_SUBSONIC/data/p3/sealed_test2000_v1/labels/T2000_0000.json:24`, convention `p_complex_q_equals_dpdy_same_eigenpair`.

**3. Relations pertinentes.**
\[
q_{\rm Riccati}=\phi_y=\operatorname{Im}(p_y/p),
\qquad q_{\rm dataset}=p_y.
\]

**4. Statut.** **VÉRIFIÉE.**

**5. Contradictions.** Pas de contradiction mathématique, mais une collision de notation réelle. Le manuscrit doit réserver des symboles distincts, par exemple (s=\operatorname{Im}\gamma) et (p_y), ou définir explicitement chaque usage de (q).

## 2.2.4. Relations de reconstruction de vitesse et de densité

**1. Réponse exacte.** Sous la convention (e^{i\alpha(x-ct)}), les sources supersoniques utilisent
\[
\rho'=M^2p',
\]
\[
v'=-\frac{p_y}{i\alpha(U-c)},
\]
\[
u'=-\frac{U'v'+i\alpha p'}{i\alpha(U-c)}.
\]

**2. Sources et fonctions.** Supersonique : `02_PIPELINES/SHARED_DEPENDENCIES/objects/2b6d25c05fde8c83695aeafefa1b6c6fd2c86ab201dc90d2b858164707f6a88a/export_fixed_mach_s4m4_assets.py`, `reconstruct_primitive_fields`, lignes 257–315. Subsonique : `KH_ARTICLE_SUBSONIC/results/p3/c50_all17_campaigns/C50_N680_N720_N800_SEED_REPRO_V1_20261107/N720/seed_3456/source/runtime/metrics.py`, `fields_from_pq`, lignes 89–113.

**3. Extraits pertinents.** `denominator = 1j * alpha * (U-c)`, `v_mode = -pressure_derivative / denominator`, `u_mode = -(U_prime*v_mode + 1j*alpha*pressure)/denominator`, `rho_mode = Mach**2 * pressure`.

**4. Statut.** **VÉRIFIÉE** comme relations implémentées dans les deux repositories.

**5. Contradictions.** Aucune différence de signe trouvée entre les deux implémentations. Ces formules deviennent singulières si (\alpha=0) ou (U=c), cas qui ne sont pas évalués par FIX1 ((\alpha\ge0.05), (c_i>0)).

## 2.2.5. Variables théoriquement reconstructibles versus effectivement évaluées

**1. Réponse exacte.**

| Niveau | Supersonique | Subsonique |
|---|---|---|
| Théoriquement/algébriquement reconstructible | (p,p_y,\gamma,\rho',u',v') | idem |
| Banque modale classique principale | (y,\kappa,q,\log|p|,|p|,\phi,\Re p,\Im p) ; (p_y) dérivable | les labels finaux peuvent contenir (p) et `q=p_y`, et des références historiques contiennent aussi (\rho,u,v) |
| Scoring/direct final | pression et dérivée, ou métriques scalaires dérivées ; champs directs non persistés | le runtime final reconstruit et évalue (\rho,u,v,\gamma) à partir de (p,p_y) |

**2. Sources et fonctions.**

- Supersonique : `solve_reconstruct_dense_supersonic_modes.py:282–327` liste les tableaux persistés ; `09_ARTICLE_ASSETS/F04_INFERENCE_EXPORT_SPEC.md:3–7` et `ASSET_DATA_DEPENDENCIES.md:17–21` disent que les champs directs ne sont pas stockés.
- Subsonique : `KH_ARTICLE_SUBSONIC/results/p3/c50_all17_campaigns/C50_N680_N720_N800_SEED_REPRO_V1_20261107/N720/seed_3456/source/runtime/metrics.py:81–114` reconstruit tous les champs.

**3. Extraits pertinents.** Le dictionnaire supersonique persistant contient `y,kappa,q,log_modulus,modulus,phase,p_real,p_imag,region`, pas `rho,u,v`.

**4. Statut.** **VÉRIFIÉE.**

**5. Contradictions.** La docstring historique `export_fixed_mach_s4m4_assets.py:254–255` indique que (\rho,u,v) sont validés contre une référence avant génération d'assets. Cela ne signifie pas qu'ils sont stockés par l'évaluateur final actuel ; la documentation F04 confirme leur absence. Il s'agit d'une différence de périmètre historique, pas d'une validation finale générale.

## 2.2.6. Différences de normalisation ou de signe

**1. Réponse exacte.** Aucune différence de signe physique n'a été trouvée entre les reconstructions subsonique et supersonique. Les différences sont des jauges modales et des représentations : maximum de (\lvert p\rvert), phase au raccord, alignement complexe au scoring, ou jauge centrale. La convention de `q` diffère selon les fichiers, comme indiqué ci-dessus.

**2. Sources et fonctions.** `test_kappa_q_modulus_reconstruction.py:240–299` ; `F04_INFERENCE_EXPORT_SPEC.md:37–41` ; `PINN02_ACTIVE_CONFIGURATION_AUDIT.md:27` ; runtime subsonique `metrics.py:81–114`.

**3. Relation pertinente.** L'alignement complexe final emploie un facteur unique (a) appliqué à (p) et (p_y), ce qui préserve les relations primitives.

**4. Statut.** **VÉRIFIÉE.**

**5. Contradictions.** Une comparaison brute de deux modes sans alignement complexe confondrait différence de jauge et différence physique.

---

# 2.3. Far-field admissibility and spectral branch selection

## 2.3.1. Exposants spatiaux asymptotiques

**1. Réponse exacte.** Lorsque (y\to\pm\infty), (U\to U_\pm=\pm1) et (U'\to0). L'ansatz (p\sim e^{\gamma_\pm y}) donne
\[
\gamma_\pm^2=\alpha^2\left[1-M^2(U_\pm-c)^2\right].
\]
Les valeurs codées sont
\[
\gamma_- = +\alpha\sqrt{1-M^2(-1-c)^2},
\qquad
\gamma_+ = -\alpha\sqrt{1-M^2(1-c)^2},
\]
après sélection de signe.

**2. Sources et fonctions.** `test_kappa_q_modulus_reconstruction.py`, `asymptotic_gamma`, lignes 83–109 ; subsonique `shooting_subsonic.py`, `asymptotic_decay_rates`, lignes 108–126.

**3. Extraits pertinents.** `u_inf=-1` à gauche, `+1` à droite ; `root=alpha*np.sqrt(R_inf)`.

**4. Statut.** **VÉRIFIÉE.**

**5. Contradictions.** Aucune.

## 2.3.2. Sélection de la branche de racine carrée complexe

**1. Réponse exacte.** À gauche, le code choisit (\Re\gamma_-\ge0) ; en cas d'égalité numérique, (\Im\gamma_-\ge0). À droite, il choisit (\Re\gamma_+\le0) ; en cas d'égalité, (\Im\gamma_+\le0). La tolérance de test sur la partie réelle est (10^{-14}) dans le solveur supersonique.

**2. Sources et fonctions.** `test_kappa_q_modulus_reconstruction.py:90–109`. Le subsonique choisit d'abord la racine principale à partie réelle positive puis ajoute explicitement le signe moins à droite : `shooting_subsonic.py:27–38, 121–126`.

**3. Implémentation pertinente.** Inversion du signe si la partie réelle ne satisfait pas le côté demandé, puis tie-break sur la partie imaginaire.

**4. Statut.** **VÉRIFIÉE.**

**5. Contradictions.** Aucune entre régimes.

## 2.3.3. Conditions imposées aux deux extrémités

**1. Réponse exacte.** Le tir gauche part de (-L) avec (\gamma(-L)=\gamma_-) et est intégré jusqu'au point de raccord ; le tir droit part de (+L) avec (\gamma(+L)=\gamma_+) et est intégré en sens décroissant jusqu'au même point. L'eigenvaleur satisfait simultanément
\[
\kappa_L(y_m)=\kappa_R(y_m),\qquad q_L(y_m)=q_R(y_m).
\]
La reconstruction dense exige en plus (\Re\gamma_->0) et (-\Re\gamma_+>0).

**2. Sources et fonctions.** `test_kappa_q_modulus_reconstruction.py`, `integrate_branch`, lignes 149–213 ; `p1_riccati_physical_v1.py`, `RootObjective.__call__`, lignes 250–279 ; `solve_reconstruct_dense_supersonic_modes.py:215–240`.

**3. Extraits pertinents.** Résidu spectral `[left["kappa"]-right["kappa"], left["q"]-right["q"]]` ; erreur `Non-decaying far field` si les taux de décroissance ne sont pas strictement positifs.

**4. Statut.** **VÉRIFIÉE.**

**5. Contradictions.** Aucune.

## 2.3.4. Comportement lorsque (c_i\to0)

**1. Réponse exacte.** Le solveur supersonique ne résout pas (c_i=0) : il impose (c_i>10^{-12}) et rejette (c_i\le0). Lorsque (c_i\to0^+), la partie réelle des exposants peut tendre vers zéro et la longueur de décroissance diverger ; si le radicand devient négatif réel, l'exposant devient purement imaginaire selon le tie-break du code. De plus, pour (c_r\in(-1,1)), la limite exacte (c_i=0) crée un niveau critique (U(y_c)=c_r), donc le coefficient (1/(U-c)) de la forme divisée devient singulier. Aucun passage à la limite neutre n'est certifié par FIX1.

**2. Sources et fonctions.** `p1_riccati_physical_v1.py:250–254, 300–316, 377–384` ; `solve_reconstruct_dense_supersonic_modes.py:227–240` ; ODE dans `test_kappa_q_modulus_reconstruction.py:70–80`.

**3. Équations pertinentes.**
\[
\ell_\mathrm{decay}\sim1/|\Re\gamma_\pm|,
\qquad U(y_c)-c_r=0\quad(c_i=0).
\]
La seconde observation est une conséquence mathématique directe de l'ODE codée, pas un résultat numériquement testé dans le repository.

**4. Statut.** **PARTIELLEMENT VÉRIFIÉE.** Le comportement du code et la singularité formelle sont vérifiés ; la physique du mode neutre n'est pas établie.

**5. Contradictions.** Les colonnes historiques `neutral_alpha_*` ne doivent pas être interprétées comme une résolution du problème neutre ; `ASSET_DATA_DEPENDENCIES.md:23–25` les décrit comme ajustements/brackets historiques.

## 2.3.5. Décroissance versus radiation

**1. Réponse exacte.** Pour les modes instables calculés ((c_i>0)), la condition effectivement imposée est une décroissance exponentielle aux deux infinis. Le repository ne formule aucune condition de radiation de Sommerfeld, aucun choix fondé sur un flux d'énergie et aucune continuation causale explicite pour les exposants purement imaginaires à neutralité. Les tie-breaks sur (\Im\gamma) ne suffisent pas, à eux seuls, à démontrer une condition de radiation physique.

**2. Sources et fonctions.** `asymptotic_gamma` et `reconstruct_mode` cités ci-dessus.

**3. Extrait pertinent.** Vérification `mu_left > 0`, `mu_right > 0`; prolongements analytiques jusqu'à une amplitude (10^{-6}).

**4. Statut.** Décroissance : **VÉRIFIÉE**. Radiation : **NON ÉTABLIE**.

**5. Contradictions.** Il faut éviter de remplacer le mot « decay » des sources par « outgoing radiation » dans le manuscrit.

## 2.3.6. Contraintes sur (c_r) et (c_i)

**1. Réponse exacte.** Pour le solveur de production supersonique : (c_i>10^{-12}), borne numérique supérieure historique (c_i\le0.20) dans la configuration finale de benchmark, et (0\le c_r\le1.2), resserré localement autour du seed. Les racines sur une borne active sont rejetées. Les campagnes diagnostiques peuvent élargir (c_i) à 0.5 sans modifier la règle de sélection locale. Le subsonique impose (c_r=0), (c_i\ge0) et remplace analytiquement les points stables par (c_i=0).

**2. Sources et fonctions.** `p1_riccati_physical_v1.py:300–384`; `CLASSICAL_METHODS.md:3`; subsonique `shooting_subsonic.py:53–61, 206–233`.

**3. Extraits pertinents.** `cr_lower=max(0,...)`, `cr_upper=min(1.2,...)`, `ci_upper=0.20`, acceptation `ci>ci_floor and cr>=0`.

**4. Statut.** **VÉRIFIÉE** comme contraintes numériques/de sélection.

**5. Contradictions.** Ces bornes ne constituent pas une démonstration du domaine physique complet des eigenvaleurs.

## 2.3.7. Justification de (c_r\ge0)

**1. Réponse exacte.** La seule justification codée est la restriction à la branche/demi-plan choisi pour REF2000. Le commentaire la nomme « physical branch restriction », mais aucune dérivation d'admissibilité n'est fournie. Comme le même repository compare les racines modulo (c\mapsto-\overline c), (c_r\ge0) doit être présenté comme un choix de représentant et un garde-fou numérique de suivi de branche, pas comme une loi physique interdisant (c_r<0).

**2. Sources et fonctions.** `p1_riccati_physical_v1.py:309–312`; `tools/blumen_reverse_sym_v2.py:1–37, 157–166`.

**3. Extrait pertinent.** `def mirror(z): return -z.conjugate()` et distance quotient minimisée entre (z), (w) et leur image miroir.

**4. Statut.** Contrainte de code : **VÉRIFIÉE**. Justification physique : **NON ÉTABLIE**.

**5. Contradictions.** Contradiction terminologique interne : le commentaire « physical » est plus fort que l'audit de symétrie, qui qualifie explicitement son résultat de numérique et non de certification physique globale.

## 2.3.8. Branche symétrique avec (c_r<0)

**1. Réponse exacte.** Le repository audite la symétrie spectrale
\[
c\mapsto-\overline c,
\]
qui transforme (c_r\mapsto-c_r) tout en conservant (c_i). Une continuation inverse de 35 points passe dans le quotient de symétrie avec une erreur maximale (2.25\times10^{-7}). Cependant, le fichier modal précise que la transformation complète de l'eigenfonction réfléchie/conjuguée n'a pas été certifiée.

**2. Sources et fonctions.** `tools/blumen_reverse_sym_v2.py:33–37, 157–166` ; `classical_A2_Blumen_reverse_sym_v2/02_VERDICT.json` ; `tools/blumen_modal_continuity_v3.py:119–121, 192`.

**3. Résultat pertinent.** `reverse_full_grid_pass: true`, `certification: NUMERIC_SYMMETRY_QUOTIENT_ONLY_NOT_GLOBAL_BLUMEN_BRANCH`.

**4. Statut.** Symétrie spectrale numérique : **VÉRIFIÉE**. Équivalence modale/physique complète : **PARTIELLEMENT VÉRIFIÉE**.

**5. Contradictions.** Il serait incorrect d'appeler les petites valeurs négatives de (c_r) de FIX1 une seconde branche : les 30 valeurs négatives sont toutes supérieures à (-10^{-7}) en valeur algébrique et sont documentées comme bruit numérique d'ordre (10^{-10}).

## 2.3.9. Procédure de sélection et d'identification de la branche étudiée

**1. Réponse exacte.** La production REF2000 sélectionne un root proche d'un prédicteur historique/P2 qualifié provisoirement de « Blumen branch », avec garde de distance complexe, et exclut une sélection automatique par (c_i) maximal. Les seeds historiques déterminent donc la famille suivie. Les contrôles spectraux et modaux valident l'existence/qualité numérique locale d'une eigenpaire ; ils ne prouvent pas son étiquette globale.

**2. Sources et fonctions.** `ref2000_production_v1/scripts/kh_sup_ref2000_production_v1.py:92–123, 168–172, 240–283`; spécialement `branch_policy` aux lignes 273–276 et limitations 192–202.

**3. Extrait pertinent.** `Accept only roots near historical/P2 Blumen-branch predictor; no automatic max-ci selection`.

**4. Statut.** Procédure numérique : **VÉRIFIÉE**. Identification globale à Blumen : **NON ÉTABLIE**.

**5. Contradictions.** `DOCUMENTATION/PROJECT_OVERVIEW.md:3` parle au singulier de « the unstable supersonic branch », alors que les rapports de certification et le diagnostic à deux racines interdisent d'interpréter cette phrase comme une unicité ou une identification globale démontrée.

## 2.3.10. Rôle de la continuation

**1. Réponse exacte.** La continuation fournit un prédicteur à partir des deux derniers roots acceptés, linéaire en (c_i) près de la neutralité et logarithmique en (c_i) ailleurs. Elle sert à rester près de la famille locale et à éviter les sauts de root. Une continuation indépendante à (M=1.1), ancrée uniquement sur des contours digitalisés de Blumen, suit 35 points de (\alpha=0.160064027807) à (0.09). C'est une preuve de suivi local, pas de complétude spectrale.

**2. Sources et fonctions.** `p1_riccati_physical_v1.py`, `predictor`, lignes 606–624 ; `tools/blumen_continuation_v1.py:1–6, 69–94, 205–270, 322–327`.

**3. Extraits pertinents.** Prédiction sécante ; limites explicites `Local root tracking, not proof of all modes`.

**4. Statut.** **VÉRIFIÉE** pour la continuité locale ; **NON ÉTABLIE** pour l'identité globale.

**5. Contradictions.** La continuation peut suivre continûment une mauvaise étiquette globale ; continuité numérique et identité physique ne sont pas synonymes.

## 2.3.11. Rôle des comparaisons modales

**1. Réponse exacte.** Les comparaisons modales alignent les modes à une phase/échelle complexe globale, puis mesurent des overlaps ou erreurs (L^2) sur des cœurs spatiaux. Sur la continuation Blumen locale de 35 modes, l'overlap direct minimal entre voisins sur (|y|\le20) est (0.9998299906), sans paire signalée. Cela soutient une continuité modale locale. Le rapport précise qu'un overlap local élevé ne prouve pas une branche globale unique en présence de coalescence.

**2. Sources et fonctions.** `classical_A2_Blumen_modal_continuity_v3/01_MODAL_CONTINUITY.json` ; `tools/blumen_modal_continuity_v3.py`.

**3. Résultats pertinents.** `n_modes=35`, `n_pairs=34`, `n_flagged_core20=0`, statut `NUMERIC_MODE_CONTINUITY_DIAGNOSTIC_ONLY`.

**4. Statut.** Continuité modale locale : **VÉRIFIÉE**. Identité/complétude globale : **NON ÉTABLIE**.

**5. Contradictions.** Aucune dans le rapport lui-même ; la contradiction naîtrait seulement si ce diagnostic était promu en certificat global.

---

# 2.4. Subsonic and supersonic instability regimes

## 2.4.1. Domaine paramétrique effectivement étudié

**1. Réponse exacte.** Il faut distinguer au moins trois domaines.

### Références classiques supersoniques FIX1

- 2 000 coordonnées uniques ;
- (1.0\le M\le2.0), 51 valeurs de Mach ;
- (0.05\le\alpha\le0.359653866) ;
- (0.0002529554\le c_i\le0.1463538663), toutes strictement positives ;
- (c_r\) de (-5.88\times10^{-10}) à (0.5303116312) ;
- support ponctuel irrégulier, pas le rectangle continu englobant.

### Domaines d'entraînement supersoniques

Les 17 experts REFERENCE ont des rectangles locaux dont l'enveloppe est (1\le M\le2), (0.04695\le\alpha\le0.36). Cette enveloppe n'est ni le support FIX1, ni une carte d'instabilité, ni même un unique rectangle d'entraînement partagé.

### Références scellées subsoniques TEST2000

Agrégation en lecture seule des 2 000 sidecars `data/p3/sealed_test2000_v1/labels/T2000_*.json` :

- (0.02007402584\le M\le0.979697559476) ;
- (0.020022374988\le\eta\le0.979359596949), avec (\eta=\alpha/\sqrt{1-M^2}) ;
- (0.005896883401\le\alpha\le0.977593421943) ;
- tous les (c_i) de ce support sont positifs.

**2. Sources et fonctions.** Supersonique : `03_REFERENCES/REF2000_CLASSICAL_2000.csv`, `09_ARTICLE_ASSETS/FIGURES/F01/data/F01_SCALE_STATISTICS.json`, `06_MANIFESTS/MODEL_REGISTRY.csv`. Subsonique : répertoire de sidecars précédent ; définition de (\eta) dans `KH_ARTICLE_SUBSONIC/results/p3/c50_all17_campaigns/C50_N680_N720_N800_SEED_REPRO_V1_20261107/N720/seed_3456/source/runtime/joint.py:16–23, 65–67`.

**3. Relation pertinente.** (\alpha=\eta\sqrt{1-M^2}) dans le domaine subsonique.

**4. Statut.** **VÉRIFIÉE.**

**5. Contradictions.** Le domaine d'entraînement, le support classique et le domaine physique ne sont pas interchangeables. `REFERENCE_DATASETS.md:3–5` rappelle aussi que références et ancres ont des rôles différents.

## 2.4.2. Traitement de la limite (M=1)

**1. Réponse exacte.** FIX1 inclut 46 points exactement à (M=1). Le solveur supersonique n'a aucun branchement spécial à (M=1) : il évalue la même ODE et les mêmes exposants. Le solveur subsonique déclare strictement (M<1) ; sa coordonnée (\eta=\alpha/\sqrt{1-M^2}) devient singulière à (M=1), et la formule (\alpha_c=\sqrt{1-M^2}) tend vers zéro. Aucun test du repository ne démontre que la branche subsonique étudiée se raccorde continûment à la famille FIX1 à (M=1).

**2. Sources et fonctions.** `03_REFERENCES/REF2000_CLASSICAL_2000.csv` ; `07_SHOOTING_BENCHMARK/PIPELINE/p1_riccati_physical_v1.py:166–184`; subsonique `KH_ARTICLE_SUBSONIC/src/classical/subsonic/shooting_subsonic.py:53–61, 100–106` et `KH_ARTICLE_SUBSONIC/results/p3/c50_all17_campaigns/C50_N680_N720_N800_SEED_REPRO_V1_20261107/N720/seed_3456/source/runtime/joint.py:65–67`.

**3. Équation pertinente.** (\eta=\alpha/\sqrt{1-M^2}), non définie à (M=1) pour (\alpha>0).

**4. Statut.** Traitement numérique supersonique : **VÉRIFIÉE**. Continuité inter-régimes : **NON ÉTABLIE**.

**5. Contradictions.** Appeler (M=1) « supersonique » est un choix de support incluant la frontière sonique, pas une propriété (M>1). Le manuscrit doit dire « sonic-to-supersonic support (1\le M\le2) » ou préciser l'inclusion de la limite.

## 2.4.3. Nombre de branches supersoniques effectivement étudiées

**1. Réponse exacte.** Le produit principal FIX1 contient une eigenpaire sélectionnée par coordonnée, donc un **atlas d'une famille sélectionnée**. Une campagne ciblée à ((1.1,0.09)) confirme deux eigenvaleurs numériques à croissance positive, (c_i\simeq0.1849919122) et (c_i\simeq0.1092069385), toutes deux avec (c_r\simeq0), sous trois réglages stricts et avec reconstruction modale. Cela ne constitue pas deux atlas globaux et ne fixe pas le nombre total de branches physiques.

**2. Sources et fonctions.** `p3_two_branch_diag_v3/README.md:3–17, 38`; `results/task_001/RESULT.json`, champ `roots.two_root_comparison`.

**3. Résultats pertinents.** `separate_eigenvalues: true`, (\Delta c_i=0.0757849738), overlap modal (0.9967388849).

**4. Statut.** Existence locale d'au moins deux roots numériques instables : **VÉRIFIÉE**. Nombre global de branches : **NON ÉTABLI**.

**5. Contradictions.** Le singulier « the unstable supersonic branch » de `PROJECT_OVERVIEW.md` ne doit pas être lu comme une preuve d'unicité.

## 2.4.4. Relation avec les branches décrites par Blumen

**1. Réponse exacte.** Le repository contient une continuation locale ancrée sur les isolignes digitalisées (c_i=0.1) et (c_r=0.10,0.15) de Blumen à (M=1.1). Elle suit une racine jusqu'à (\alpha=0.09) et favorise la racine basse (c_i\simeq0.1092068764), distincte de la racine haute REF2000 locale. Le repository ne fournit pas une nomenclature certifiée des branches de Blumen ni une preuve que toute la famille FIX1 correspond à une branche nommée/numérotée de Blumen.

**2. Sources et fonctions.** `tools/blumen_continuation_v1.py:1–6, 69–94, 205–220`; `classical_A2_Blumen_reverse_sym_v2/02_VERDICT.json`; `CLASSICAL_FINAL_REPORT.json`.

**3. Résultats pertinents.** Verdict : `favored_candidate_by_numeric_continuation: LOW_ROOT`; distance en (c_i) à REF2000 (0.0757850764) ; certification `NUMERIC_SYMMETRY_QUOTIENT_ONLY_NOT_GLOBAL_BLUMEN_BRANCH`.

**4. Statut.** Ancrage et continuation locale : **VÉRIFIÉE**. Identification globale/nomenclature de branche : **NON ÉTABLIE**.

**5. Contradictions.** La provenance de production parle de « selected Blumen branch (provisional) », tandis que le rapport final dit que la provenance de branche est héritée et non nouvellement prouvée. Le qualificatif **provisional** doit être conservé.

## 2.4.5. Propriétés vérifiées de la vitesse de phase complexe

**1. Réponse exacte.** Sur FIX1 : tous les (c_i>0), donc tous les points sont temporellement instables selon la convention auditée ; (c_r\) est essentiellement non négatif, avec 30 petites valeurs négatives de round-off et aucune inférieure à (-10^{-7}) ; (c_r\le0.5303116312). Les 2 000 eigenvaleurs et modes ont été recalculés et validés numériquement. Le repository ne prouve ni monotonie globale, ni analyticity en ((M,\alpha)), ni unicité.

**2. Sources et fonctions.** `REF2000_CLASSICAL_2000.csv`; `F01_SCALE_STATISTICS.json`; `CLASSICAL_FINAL_REPORT.json`.

**3. Résultat pertinent.** `status: RECOMPUTED_2000_CLASSICAL_EIGENVALUES_AND_MODES_NUMERICALLY_VALIDATED`.

**4. Statut.** Propriétés échantillonnées : **VÉRIFIÉE**. Propriétés globales : **NON ÉTABLIES**.

**5. Contradictions.** Aucune si les affirmations restent limitées au support échantillonné.

## 2.4.6. Différences physiques établies entre modes subsoniques et supersoniques

**1. Réponse exacte.** Les différences directement établies par les implémentations sont :

- même modèle de pression et même couche (\tanh y) ;
- branche subsonique imposée symétrique avec (c_r=0), donc absence de propagation de phase streamwise dans cette représentation ;
- famille supersonique sélectionnée avec (c_r) généralement non nul, donc propagation de phase ;
- subsonique paramétré sous la frontière analytique (\eta<1), avec frontière (\alpha^2+M^2=1) utilisée par le solveur ;
- supersonique : plusieurs roots locaux possibles, sélection de branche dépendante de la continuation/du seed, et pas de frontière neutre globale certifiée ;
- à l'approche de (c_i=0), les exposants supersoniques peuvent devenir faiblement décroissants ou purement imaginaires, ce qui rend le problème numérique plus délicat et soulève une question de radiation non résolue dans le code.

**2. Sources et fonctions.** Ensemble des solveurs et audits précédents.

**3. Équations pertinentes.** Même ODE ; subsonique (c=i c_i) ; supersonique (c=c_r+i c_i).

**4. Statut.** **PARTIELLEMENT VÉRIFIÉE.** Les différences spectrales et numériques sont vérifiées ; une interprétation thermodynamique plus riche n'est pas documentée.

**5. Contradictions.** Il ne faut pas attribuer la différence à une nouvelle équation ou à des profils de densité différents : rien de tel n'est implémenté.

## 2.4.7. Statut de la frontière de stabilité

**1. Réponse exacte.**

- **Subsonique :** le code utilise explicitement la frontière analytique
  \[
  \alpha_c(M)=\sqrt{1-M^2},\qquad \alpha^2+M^2=1,
  \]
  et retourne directement (c_i=0) au-dessus. Cette frontière est une hypothèse/structure du solveur canonique, pas une frontière retrouvée par le tir à (c_i=0).
- **Supersonique :** aucune frontière globale de stabilité n'est certifiée. Les ajustements `neutral_alpha_*` sont historiques et les intervalles en (\alpha) proviennent de la couverture explorée, pas de limites neutres certifiées.

**2. Sources et fonctions.** Subsonique `shooting_subsonic.py:100–106, 216–233, 303–327`; supersonique `ASSET_DATA_DEPENDENCIES.md:23–25` et `ref2000_production_v1.py:192–202`.

**3. Relation pertinente.** (\eta=\alpha/\alpha_c<1) dans le support subsonique instable.

**4. Statut.** Subsonique implémenté : **VÉRIFIÉE**. Frontière supersonique : **NON ÉTABLIE**.

**5. Contradictions.** Toute figure ou phrase présentant le bord du nuage FIX1 ou l'enveloppe des domaines PINN comme frontière physique serait contraire aux documents de provenance.

## 2.4.8. Ce que FIX1 permet réellement d'affirmer

**1. Réponse exacte.** FIX1 permet d'affirmer l'existence numérique et la validation modale de 2 000 eigenpaires instables aux coordonnées exactes stockées, avec les plages données plus haut. Il permet de décrire empiriquement (c_r,c_i,\alpha c_i) sur ces points. Il ne permet pas d'affirmer que les zones non échantillonnées sont stables, que l'interpolation entre points est physiquement valide, que la frontière neutre est connue, ni que la famille est complète ou globalement identifiée à Blumen.

**2. Sources et fonctions.** `CLASSICAL_FINAL_REPORT.json`; `F01_SCALE_STATISTICS.json`, champ `rendering`; `ASSET_DATA_DEPENDENCIES.md:23–25`.

**3. Extrait pertinent.** F01 : `no interpolation, triangulation, hull, neutral contour, or stability classification`.

**4. Statut.** **VÉRIFIÉE.**

**5. Contradictions.** Les termes « instability domain » ou « stability boundary » ne doivent pas être appliqués au support FIX1 sans qualification.

## 2.4.9. Continuité et identité de branche démontrées

**1. Réponse exacte.** Démontré : continuité numérique locale sur une trajectoire à (M=1.1), cohérence d'une continuation inverse modulo symétrie, et overlaps modaux voisins très élevés. Non démontré : identité globale de toute la banque FIX1, absence de permutation de branches, unicité à travers coalescences, ou raccordement à la branche subsonique à (M=1).

**2. Sources et fonctions.** `01_MODAL_CONTINUITY.json`; `02_VERDICT.json`; `CLASSICAL_FINAL_REPORT.json`; `p3_two_branch_diag_v3/README.md:38`.

**3. Résultats pertinents.** 35 points locaux, overlap minimal (0.9998299906), mais `global_blumen_branch_certification_newly_proven=false`.

**4. Statut.** Continuité locale : **VÉRIFIÉE**. Identité globale : **NON ÉTABLIE**.

**5. Contradictions.** La continuité locale ne résout pas le conflit local entre racine basse Blumen-ancrée et racine haute REF2000.

## 2.4.10. Limites de la certification classique disponible

**1. Réponse exacte.** La certification disponible couvre les contrôles numériques spectraux/modaux de FIX1 : 2 000 références recalculées, 2 000 tableaux modaux natifs, et validation nominale/stricte. Treize cas ont échoué un contrôle `gamma` grossier mais satisfont les contrôles nominal et strict conservés. La certification ne fournit pas une preuve mathématique d'exhaustivité, de stabilité globale, d'identité Blumen ou d'erreur discrétisation rigoureuse. Par ailleurs, la release finale signale que la certification de runtime classique autonome est fausse, et 38 reconstructions modales du benchmark de shooting restent non certifiées ; ces deux limites concernent la reproductibilité/benchmark, pas l'existence des 2 000 fichiers FIX1 validés.

**2. Sources et fonctions.** `03_REFERENCES/CLASSICAL_FINAL_REPORT.json`; `08_RUNTIME/WORK/KH_SUP_REF2000_V1/references/CLASSICAL_REF2000_REBUILD_FIX1_20261205/REF2000_CERTIFICATION_POLICY_REPORT.json`; `DOCUMENTATION/LIMITATIONS.md:3–9`.

**3. Résultats pertinents.** `n_refined_nominal_strict=13`, `n_fix1_three_modal_levels=1987`, `global_blumen_branch_certification_newly_proven=false`.

**4. Statut.** **VÉRIFIÉE.**

**5. Contradictions.** Il faut distinguer « eigenpaire FIX1 numériquement validée » de « branche physiquement/globalement certifiée » et de « solveur portable autonome certifié ».

---

# Synthèse pour la future rédaction

## Différences physiques réellement établies

1. **Même configuration réduite :** (U=\tanh y), même ODE de pression, mêmes reconstructions primitives et même convention temporelle.
2. **Branche subsonique étudiée :** (M<1), (c_r=0), (c_i>0) dans le support instable, paramétrage (\eta=\alpha/\sqrt{1-M^2}<1), frontière analytique (\alpha^2+M^2=1) utilisée explicitement.
3. **Famille supersonique sélectionnée :** support sonic-to-supersonic (1\le M\le2), (c_r) généralement positif/non nul, (c_i>0) sur FIX1, sélection locale dépendante de seeds/continuation, coexistence locale d'au moins deux roots instables possible.
4. **Far field :** décroissance exponentielle imposée pour les eigenmodes instables des deux régimes. Dans le supersonique près de la neutralité, la décroissance peut devenir très faible ou oscillatoire ; aucune condition de radiation neutre n'est certifiée.
5. **Certification :** le subsonique possède une frontière analytique codée ; le supersonique possède un support instable validé mais pas de frontière globale ni d'identité globale de branche certifiée.

## Affirmations à éviter dans le manuscrit

- Éviter de définir précisément (M) comme Mach convectif, Mach d'un courant ou demi-saut/célérité du son sans source supplémentaire : ce choix n'est pas documenté dans les implémentations auditées.
- Éviter d'assigner des valeurs normalisées précises à la densité et à la pression de base, ou un modèle thermodynamique complet, sans dérivation/source externe.
- Ne pas dire que l'équation supersonique diffère de l'équation subsonique ; c'est la même équation avec une autre classe d'eigenvaleurs/sélection.
- Ne pas présenter (c_r\ge0) comme une condition d'admissibilité physique ; c'est un choix de représentant/de suivi.
- Ne pas dire qu'il n'existe qu'une branche supersonique, ni que FIX1 recense toutes les branches.
- Ne pas nommer globalement FIX1 « la branche de Blumen » sans le qualificatif **provisoire/hérité** et sans exposer la limite de certification.
- Ne pas affirmer une continuité subsonique–supersonique à travers (M=1) : elle n'a pas été démontrée.
- Ne pas transformer le support FIX1, l'enveloppe des domaines PINN ou un ajustement `neutral_alpha` en frontière de stabilité.
- Ne pas classer les zones non échantillonnées comme stables.
- Ne pas parler de condition de radiation : seule la décroissance des modes instables est imposée et validée.
- Ne pas affirmer que (u',v',\rho') sont des champs directs persistés/évalués dans la release supersonique finale ; ils sont reconstructibles, mais le scoring final est centré sur (p,p_y) et des métriques scalaires.
- Ne pas utiliser `q` sans définition locale : il désigne soit (\operatorname{Im}(p_y/p)), soit (p_y), selon le produit.

## Formulation minimale sûre pour la section 2 future

La formulation la plus sûre devra rester au niveau suivant : couche normalisée (U=\tanh y), modes (e^{i\alpha(x-ct)}), équation de pression explicitée, (c=c_r+i c_i), (\omega_i=\alpha c_i), décroissance bilatérale pour (c_i>0), branche subsonique imposée (c_r=0), et famille supersonique **numériquement sélectionnée** sur FIX1. Toute définition primitive plus détaillée du Mach, toute affirmation de frontière neutre supersonique ou toute identification globale à Blumen nécessite une source/certification supplémentaire.

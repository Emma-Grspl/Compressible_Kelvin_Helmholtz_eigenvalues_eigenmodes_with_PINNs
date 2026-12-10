# Audit scientifique — Section 3 « Classical reference solutions »

**Date :** 2026-12-09  
**Périmètre :** sources, données et rapports figés de `KH_ARTICLE_SUPERSONIC`; comparaison ciblée en lecture seule avec `KH_ARTICLE_SUBSONIC`.  
**Opérations effectuées :** inspection statique et post-traitements descriptifs de CSV/JSON/NPZ existants.  
**Opérations non effectuées :** aucun entraînement, aucune inférence, aucune recherche de racine, aucun shooting, aucun calcul classique, aucune reconstruction modale et aucun benchmark.

## Légende

- **VÉRIFIÉE** : explicitement implémenté ou enregistré dans un produit figé concordant.
- **PARTIELLEMENT VÉRIFIÉE** : vérifié localement ou numériquement, mais portée physique/globale non certifiée.
- **NON ÉTABLIE** : les fichiers présents ne suffisent pas à soutenir l'affirmation.
- Les statistiques marquées **post-traitement** ont été recalculées à partir des 2 000 certificats existants, sans nouveau solveur.

## Résumé exécutif

1. Les quatre objets à distinguer sont : le catalogue historique, le rebuild final FIX1, les ancres d'entraînement et le benchmark de shooting. Ils partagent l'équation de Riccati mais pas nécessairement les mêmes domaines, tolérances, contraintes, seeds ni règles de sélection.
2. FIX1 contient 2 000 coordonnées figées, 51 niveaux de Mach entre 1 et 2, 1 897 valeurs distinctes de \(\alpha\), et uniquement des solutions stockées avec \(c_i>0\). Ce n'est ni le domaine complet d'instabilité, ni une frontière neutre, ni un test aveugle jamais consulté pendant le développement.
3. Les 2 000 eigenpaires et modes ont été recalculés et numériquement validés. Cela ne signifie pas que 2 000 racines historiques ont changé : par rapport au fichier corrigé utilisé comme seed, aucun changement de coordonnées n'existe, les différences de racine restent inférieures à \(4.89\times10^{-9}\), et les corrections de branche historiques documentées concernent exactement les IDs 195–198.
4. À \((M,\alpha)=(1.1,0.09)\), deux racines instables sont strictement confirmées : racine haute \(c=(1.8129931865\times10^{-9})+0.184991912221i\), racine basse \(c=(-5.1827729552\times10^{-12})+0.109206938465i\). Les deux ont un mode certifié; leur coexistence réfute l'unicité locale.
5. Une continuation Blumen locale de 35 modes, sa continuation inverse de 35 points et 34 comparaisons modales soutiennent la continuité locale de la racine basse. Le recouvrement direct minimal sur \(|y|\le20\) vaut 0.999829990647. Cela ne démontre ni l'identité globale de FIX1, ni l'unicité, ni une correspondance globale à une branche de Blumen.
6. La certification finale compte 1 987 points validés aux trois niveaux modaux et 13 points validés par convergence nominale/stricte, le niveau grossier restant un diagnostic échoué. Les écarts de raffinement sont des diagnostics empiriques, jamais des bornes d'erreur exactes.
7. Les 358 allocations d'ancres correspondent à 246 coordonnées classiques uniques, toutes hors des 2 000 coordonnées FIX1 à la précision des coordonnées stockées. Les mêmes 358 allocations sont réutilisées dans trois atlas, soit 1 074 allocations cumulées mais toujours 246 coordonnées uniques.

## Sources canoniques

| Objet | Source exacte | Fonctions/champs essentiels |
|---|---|---|
| Riccati et shooting supersonique | `07_SHOOTING_BENCHMARK/PIPELINE/p1_riccati_physical_v1.py` | `flow`, `gamma_rhs`, `endpoint_gamma`, `RootObjective`, `solve_once`, `fallback_settings`, `solve_with_fallbacks` |
| Reconstruction modale | `07_SHOOTING_BENCHMARK/PIPELINE/test_kappa_q_modulus_reconstruction.py` | `asymptotic_gamma`, `rhs_kappa_q_modulus`, `integrate_branch`, `reconstruct_mode` |
| Configuration classique | `08_RUNTIME/WORK/KH_SUP_REF2000_V1/p1_calibration_v1/code/configs/production/classical/dense_supersonic_campaign_config.json` | `fallbacks`, paramètres spectraux et modaux |
| Niveaux d'audit | `08_RUNTIME/WORK/KH_SUP_REF2000_V1/p1_calibration_v1/audit/audit_config.json` | `spectral_settings`, `modal_settings`, `comparison` |
| Construction historique | `08_RUNTIME/WORK/KH_SUP_REF2000_V1/ref2000_production_v1/scripts/kh_sup_ref2000_production_v1.py` | sélection des coordonnées, seeds, règle de branche et comparaison Blumen |
| Plan final FIX1 | `08_RUNTIME/WORK/KH_SUP_REF2000_V1/references/CLASSICAL_REF2000_REBUILD_FIX1_20261205/PLAN.json` | seuils et provenance du rebuild |
| Catalogue final | `03_REFERENCES/REF2000_CLASSICAL_2000.csv` | 2 000 lignes, `mode_file`, `certificate_file`, résidus |
| Rapport final | `03_REFERENCES/CLASSICAL_FINAL_REPORT.json` | statut, effectifs, absence de preuve globale Blumen |
| Politiques de certification | `08_RUNTIME/WORK/KH_SUP_REF2000_V1/references/CLASSICAL_REF2000_REBUILD_FIX1_20261205/REF2000_CERTIFICATION_POLICIES_2000.csv` | 1 987 + 13 politiques |
| Multiplicité locale | `08_RUNTIME/WORK/KH_SUP_REF2000_V1/p3_two_branch_diag_v3/results/task_001/RESULT.json` | deux racines, trois boîtes, certificats modaux |
| Continuation Blumen | `.../classical_A2_Blumen_continuation_v1/01_CONTINUATION.json` | `forward`, 35 points |
| Retour inverse | `.../classical_A2_Blumen_reverse_sym_v2/01_REVERSE_CHECK.json` | 35 points, distances modulo symétrie |
| Continuité modale | `.../classical_A2_Blumen_modal_continuity_v3/01_MODAL_CONTINUITY.json` | 35 modes, 34 paires |
| Solveur subsonique | `KH_ARTICLE_SUBSONIC/src/classical/subsonic/shooting_subsonic.py` | `phase_speed`, `integrate_gamma`, `mismatch`, `solve_ci` |

---

# 3.1. Solveurs classiques et provenance

## 3.1.1. Équation commune

**Résultat exact.** Les solveurs supersoniques utilisent
\[
\gamma=\frac{p_y}{p}=\kappa+iq,\qquad
\gamma_y=-\gamma^2-P\gamma+\alpha^2R,
\]
\[
P=-\frac{2U_y}{U-c},\qquad R=1-M^2(U-c)^2,\qquad U=\tanh y.
\]
Elle est équivalente à
\[
p_{yy}-\frac{2U_y}{U-c}p_y-\alpha^2\left[1-M^2(U-c)^2\right]p=0.
\]

**Source/fonction.** `p1_riccati_physical_v1.py::gamma_rhs` et `test_kappa_q_modulus_reconstruction.py::coefficients`.  
**Statut.** **VÉRIFIÉE.**  
**Contradiction/limite.** Aucune contradiction algébrique. Les quatre protocoles ne doivent toutefois pas être décrits comme numériquement identiques.

## 3.1.2. Conditions asymptotiques et branche de racine carrée

**Résultat exact.** Aux deux extrémités, avec \(U_\infty=-1\) à gauche et \(+1\) à droite,
\[
R_\infty=1-M^2(U_\infty-c)^2,\qquad z=\alpha\sqrt{R_\infty}.
\]
La branche est choisie avec \(\Re\gamma>0\) à gauche et \(\Re\gamma<0\) à droite. En cas de partie réelle quasi nulle, le tie break impose \(\Im\gamma>0\) à gauche et \(\Im\gamma<0\) à droite.

**Source/fonction.** `test_kappa_q_modulus_reconstruction.py::asymptotic_gamma`; même logique dans `p1_riccati_physical_v1.py::endpoint_gamma`.  
**Statut.** **VÉRIFIÉE.**  
**Limite.** Ce sont des conditions de décroissance spatiale. Le repository ne met pas en œuvre une condition de radiation distincte.

## 3.1.3. Catalogue historique supersonique

**Résultat exact.** La production historique combine 895 points historiques finis et 40 témoins P2, construit des coordonnées supplémentaires dans le support exploré, utilise les valeurs historiques/P2 comme seeds, puis conserve parmi les racines acceptées celle à distance complexe minimale du seed, sous une garde \(|\Delta c|\le0.025\). Elle ne choisit pas la racine au \(c_i\) maximal. Le script de production v1 décrit 41 niveaux de Mach de 1 à 2 par pas de 0.025 et des quotas de 48 ou 49 points par niveau.

**Source/fonction/champs.** `kh_sup_ref2000_production_v1.py`: constantes `MAX_RESIDUAL`, `MAX_BRANCH_DISTANCE`; génération de grille cosine crowded; `variants`; sélection par distance; comparaison Blumen.  
**Statut.** **VÉRIFIÉE** pour cette production v1; **PARTIELLEMENT VÉRIFIÉE** comme description de la géométrie finale.  
**Contradiction.** Le catalogue FIX1 final contient 51 niveaux de Mach, pas 41. Le script v1 est donc une étape historique de construction, pas une spécification exhaustive des coordonnées finales après récupération/corrections ultérieures.

## 3.1.4. Rebuild final REF2000 FIX1

**Résultat exact.** FIX1 fige les 2 000 coordonnées du fichier corrigé, utilise l'ancienne racine corrigée uniquement comme seed, et recalcule chaque eigenpaire et chaque mode. Les contrôles spectraux sont `box_L50`, `box_L60` et `strict_L50_refined`. Les contrôles modaux sont grossier, nominal et strict. Seuils : résidu \(10^{-8}\), désaccord maximal de composante \(10^{-7}\), raccord modal \(10^{-6}\), L2 nominal/strict \(10^{-3}\), amplitude lointaine \(10^{-5}\).

**Source/champs.** `PLAN.json`: `root_source`, `root_residual_max`, `spectral_max_abs_component_disagreement`, `modal_*`; certificats individuels sous `03_REFERENCES/REF2000_FIX1/points/IDxxxx/CERTIFICATE.json`.  
**Statut.** **VÉRIFIÉE.**  
**Limite.** Le driver exact du rebuild n'est pas présent sous son chemin HPC originel; son SHA-256 est conservé dans `PLAN.json`. Les certificats et logs reproduisent toutefois les sorties et seuils.

## 3.1.5. Ancres classiques d'entraînement

**Résultat exact.** Les ancres sont des produits classiques préexistants complets à la même coordonnée : \(c_r,c_i\) et mode complexe. Le chargement de chaque `resolved_config.json`, puis du `dataset_file` résolu par `PORTABLE_PATH_MAP.json`, donne 358 allocations locales, 246 coordonnées uniques et zéro coordonnée commune avec FIX1. Les collocations physiques ne sont pas comptées comme références.

**Source/champs.** `02_PIPELINES/REFERENCE/PINN_*/resolved_config.json`; `06_MANIFESTS/PORTABLE_PATH_MAP.json`; colonnes `Mach`, `alpha`, `cr`, `ci`, indicateurs d'anchor.  
**Répartition.** P01–P17 : 23, 12, 24, 16, 19, 35, 40, 25, 22, 24, 20, 17, 21, 20, 15, 13, 12 allocations.  
**Statut.** **VÉRIFIÉE** par post-traitement.  
**Limite.** Les trois atlas réutilisent ces coordonnées; 1 074 allocations cumulées ne signifient ni 1 074 solutions uniques ni 738 solutions additionnelles.

## 3.1.6. Benchmark de shooting

**Résultat exact.** Chaque tentative intègre `gamma` avec `solve_ivp`, méthode DOP853. La racine complexe \((c_r,c_i)\) est raffinée par `least_squares(method="trf", jac="3-point")`; tolérances d'optimiseur \(10^{-11}\); résidu accepté \(\le10^{-8}\); \(c_i>10^{-12}\); \(c_r\ge0\); bornes actives rejetées. Deux paramétrisations de \(c_i\) existent : logarithmique et linéaire mise à l'échelle près de zéro.

Les cinq fallbacks sont :

| Nom | L | raccord | pas max | rtol | atol |
|---|---:|---:|---:|---:|---:|
| nominal | 20 | 1.0 | 0.50 | 1e-9 | 1e-11 |
| strict_L30 | 30 | 1.0 | 0.25 | 1e-10 | 1e-12 |
| strict_L40 | 40 | 1.0 | 0.20 | 1e-11 | 1e-13 |
| strict_L30_y0p5 | 30 | 0.5 | 0.20 | 1e-11 | 1e-13 |
| strict_L30_y1p5 | 30 | 1.5 | 0.20 | 1e-11 | 1e-13 |

**Source/fonctions.** `p1_riccati_physical_v1.py::solve_once`, `DEFAULT_FALLBACKS`, `solve_with_fallbacks`.  
**Statut.** **VÉRIFIÉE.**  
**Limite.** \(c_r\ge0\) est une convention numérique de demi-branche, pas une condition d'admissibilité physique démontrée.

## 3.1.7. Différence avec la recherche scalaire subsonique

**Résultat exact.** Le solveur subsonique impose \(c=i c_i\), scanne un scalaire \(c_i\), puis minimise \(|\gamma_L-\gamma_R|\) par `minimize_scalar`. Sa version principale utilise RK45, raccord \(y=0\), `rtol=1e-8`, `atol=1e-10`, domaine adaptatif borné entre 8 et 80, et un plancher \(c_i=10^{-5}\). Le supersonique résout simultanément \((c_r,c_i)\) avec un résidu complexe à deux composantes et DOP853.

**Source/fonctions.** `KH_ARTICLE_SUBSONIC/src/classical/subsonic/shooting_subsonic.py::phase_speed`, `integrate_gamma`, `mismatch`, `solve_ci`.  
**Statut.** **VÉRIFIÉE.**  
**Contradiction à éviter.** L'identité de l'ODE ne signifie pas identité du protocole spectral ou du solveur.

---

# 3.2. Construction de REF2000

## 3.2.1. Géométrie et intervalles finaux

**Résultat exact, post-traitement.** 2 000 IDs et coordonnées uniques; \(M\in[1,2]\), 51 valeurs distinctes; \(\alpha\in[0.05,0.359653866]\), 1 897 valeurs distinctes; 46 points à \(M=1\). Le support est irrégulier et en forme de wedge. Ce n'est pas un produit cartésien régulier.

**Source/colonnes.** `03_REFERENCES/REF2000_CLASSICAL_2000.csv`: `target_id`, `Mach`, `alpha`.  
**Statut.** **VÉRIFIÉE.**  
**Limite.** Les zones blanches ne sont ni stables ni neutres : elles ne sont pas échantillonnées.

## 3.2.2. Génération et filtrage

**Résultat exact.** La production v1 interpole le support en \(\alpha\) exploré par les témoins, utilise une grille en cosinus plus dense aux extrémités, protège les témoins P2 et impose des quotas. Les candidats doivent fournir une racine numériquement acceptée, rester dans les bornes \(c_i\) et satisfaire la garde de proximité de branche. La sélection finale ne constitue pas un échantillonnage uniforme du domaine physique.

**Source/fonctions.** `kh_sup_ref2000_production_v1.py`, construction des coordonnées, `variants`, contrôles de validité et branche.  
**Statut.** **PARTIELLEMENT VÉRIFIÉE** pour le catalogue final, car les 51 niveaux finaux reflètent aussi les étapes v2/récupération non résumées par v1.  
**Contradiction.** Présenter FIX1 comme un maillage régulier serait faux.

## 3.2.3. Rôle du prédicteur historique et de Blumen

**Résultat exact.** Les valeurs historiques et les témoins P2 servent de seeds/prédicteurs. Les données Blumen digitalisées servent à des diagnostics géométriques et à une continuation locale dédiée; elles ne certifient pas globalement les 2 000 racines. FIX1 utilise le fichier historique déjà corrigé comme seed, pas comme vérité imposée.

**Sources.** `kh_sup_ref2000_production_v1.py`; `PLAN.json::root_source`; `01_CONTINUATION.json::blumen_anchor`; `CLASSICAL_FINAL_REPORT.json::global_blumen_branch_certification_newly_proven=false`.  
**Statut.** **VÉRIFIÉE.**  
**Limite.** La provenance de la digitisation est conservée par hashes dans les rapports locaux, mais les CSV bruts `ci_datasets.csv` et `cr_datasets.csv` ne sont pas présents dans le repository transféré.

## 3.2.4. Nature du jeu d'évaluation

**Résultat exact.** Les 2 000 coordonnées FIX1 ne chevauchent pas les 246 ancres exactes, mais le jeu a été utilisé dans les audits, choix de modèles et diagnostics historiques. Il n'est donc pas défendable de l'appeler « sealed independent holdout never consulted during development ».

**Sources.** `08_METRICS_BEFORE_AFTER.json::note`; résultats de robustesse et audits REF2000; comparaison de coordonnées avec les datasets d'ancres.  
**Statut.** **VÉRIFIÉE.**  
**Formulation recommandée.** « fixed nonanchor evaluation grid used during development and reevaluated against the final FIX1 classical references ».

---

# 3.3. Multiplicité et identification des branches

## 3.3.1. Deux racines à (1.1, 0.09)

| Racine | \(c_r\) | \(c_i\) | résidu L50 | résidu strict L50 | raccord modal strict |
|---|---:|---:|---:|---:|---:|
| haute P2/historique | 1.812993186489701e-9 | 0.1849919122211095 | 1.521768042751582e-9 | 1.521739972275321e-9 | 1.521721319608010e-9 |
| basse Blumen locale | -5.182772955176265e-12 | 0.10920693846474797 | 2.403184702548195e-12 | 2.312464462955896e-12 | 2.468346986350761e-12 |

**Identification et certificats.** Les deux roots sont retrouvées par essais multiseeds, confirmées sans dérive dans L50, L60 et L50 strict raffiné (`strict_three_confirmed=true`), puis reconstruites aux niveaux nominal et strict. Les fichiers `P2_high_ci_modal_strict.npz` et `V2_backward_low_ci_modal_strict.npz` contiennent les modes associés.  
**Source.** `p3_two_branch_diag_v3/results/task_001/RESULT.json`.  
**Statut.** **VÉRIFIÉE** pour la coexistence et la convergence numérique.  
**Limite.** Le champ `certificate:false` au niveau supérieur qualifie le diagnostic comme non-certificate global; il ne nie pas les confirmations numériques internes.

## 3.3.2. Comparaison modale des deux racines

**Résultat exact.** Après alignement de phase, les deux modes ont un overlap d'environ 0.9967389 et une distance L2 d'environ 0.0807603 sur le cœur. Ils sont proches mais distincts. Chaque racine est par ailleurs stable entre reconstruction nominale et stricte à environ \(10^{-6}\) ou mieux.

**Sources/champs.** `RESULT.json::roots.*.modal.comparisons`; comparaison croisée enregistrée dans le diagnostic de task_001.  
**Statut.** **VÉRIFIÉE.**  
**Limite.** Un overlap élevé n'établit pas l'identité d'une branche.

## 3.3.3. Racine historique et racine FIX1

**Résultat exact.** L'ancienne entrée ID195 retenait la racine haute \((c_i=0.184991952810)\). La correction Blumen locale remplace cette entrée par la racine basse \((c_i=0.109206876431)\). Le fichier source corrigé de FIX1 puis le rebuild final conservent la branche basse, avec une différence finale de quelques \(10^{-9}\) liée au recalcul.

**Sources.** `ref2000_blumen_patch_ID195_*/CORRECTION_ID195.json`, `SUMMARY.json`, fichier corrigé 196–198, catalogue final.  
**Statut.** **VÉRIFIÉE.**  
**Contradiction.** Il serait faux d'affirmer que la racine haute n'est pas une solution : elle est strictement confirmée. La correction est un choix de branche fondé sur la provenance Blumen locale.

## 3.3.4. Continuation locale et retour inverse

**Résultat exact.** La continuation Blumen contient 35 solutions de \(\alpha=0.160064027807\) à 0.09. La continuation inverse contient 35 solutions et aucune failure. La distance maximale littérale vaut 0.283871676886, mais cette distance est dominée par le représentant symétrique; la distance maximale modulo \(c\mapsto-\overline c\) vaut \(2.25466541355\times10^{-7}\).

**Sources/champs.** `01_CONTINUATION.json::forward,n_accepted`; `01_REVERSE_CHECK.json::n_forward,n_reverse,failures,max_literal_distance,max_quotient_distance`.  
**Statut.** **VÉRIFIÉE** pour la continuité numérique locale modulo symétrie.  
**Limite.** Le retour inverse n'est ni une preuve globale ni un certificat d'unicité.

## 3.3.5. Recouvrements modaux voisins

**Résultat exact, post-traitement.** 35 modes, 34 paires adjacentes; overlap direct cœur minimum 0.999829990647, moyenne 0.999897645355, médiane 0.999891994631, maximum 0.999994815583; zéro paire signalée.

**Source/champs.** `01_MODAL_CONTINUITY.json::n_modes,n_pairs,pairs[*].core20_direct_overlap,n_flagged_core20`.  
**Statut.** **VÉRIFIÉE.**  
**Limite.** Cela démontre une continuité locale discrète du chemin étudié, pas l'identité globale de toutes les références FIX1.

## 3.3.6. Les cinq niveaux d'affirmation

| Niveau | Conclusion défendable |
|---|---|
| Convergence numérique | Les deux racines locales et les 2 000 FIX1 satisfont les contrôles enregistrés. |
| Continuité locale | Soutenue pour le chemin Blumen de 35 points et 34 overlaps voisins. |
| Identification physique | La provenance locale favorise la racine basse au point étudié. Portée locale seulement. |
| Unicité | Réfutée localement au point (1.1,0.09); non établie globalement. |
| Correspondance Blumen | Locale et diagnostique; identité globale FIX1–Blumen non démontrée. |

---

# 3.4. Reconstruction et certification des modes

## 3.4.1. Variables et intégration

**Résultat exact.** Le système réel intégré est
\[
\kappa_y=\Re f(\gamma),\quad q_y=\Im f(\gamma),\quad
(\log|p|)_y=\kappa,\quad \phi_y=q,
\]
avec \(\gamma=\kappa+iq\). Les branches gauche et droite partent des exposants asymptotiques, sont raccordées au même \(y_m\), puis la branche droite reçoit un décalage d'amplitude et de phase. La pression est
\[
p=\exp(\log|p|+i\phi),\qquad p_y=\gamma p.
\]

**Source/fonctions.** `test_kappa_q_modulus_reconstruction.py::rhs_kappa_q_modulus,integrate_branch,reconstruct_mode`.  
**Statut.** **VÉRIFIÉE.**

## 3.4.2. Niveaux spatiaux

| Niveau | étendue numérique | \(\Delta y\) | pas max | rtol | atol |
|---|---:|---:|---:|---:|---:|
| grossier | 40 | 0.05 | 0.5 | 1e-9 | 1e-11 |
| nominal | 40 | 0.025 | 0.25 | 1e-10 | 1e-12 |
| strict | 50 | 0.0125 | 0.125 | 1e-11 | 1e-13 |

Les modes stricts finaux ont 8 601 coordonnées, ajoutent 300 points analytiques par queue et imposent une amplitude lointaine cible de \(10^{-6}\).

**Sources.** `p1_calibration_v1/audit/audit_config.json::modal_settings`; métadonnées des NPZ/certificats.  
**Statut.** **VÉRIFIÉE.**

## 3.4.3. Normalisation et champs sauvegardés

**Résultat exact.** La phase est mise en jauge au raccord, les deux amplitudes sont raccordées, puis la pression complexe est normalisée globalement. Les NPZ finaux stockent `y`, `p_real`, `p_imag`, `kappa`, `q`, `pprime_real`, `pprime_imag`. `log_amp` et `phi` sont des variables théoriques/intégrées, mais ne figurent pas dans le NPZ canonique strict final.

**Notations à préserver.** \(q\) dans ces fichiers est \(\Im\gamma\), pas \(p_y\). Employer \(q_p=p_y\) si un symbole séparé est nécessaire.  
**Source.** NPZ sous `03_REFERENCES/REF2000_FIX1/points/ID*/mode_strict.npz`; reconstruction source.  
**Statut.** **VÉRIFIÉE.**  
**Contradiction à éviter.** Ne pas appeler `q` « pressure derivative » dans le contexte Riccati.

## 3.4.4. Certification modale

**Résultat exact.** Les contrôles sont : raccord complexe de \(\gamma\), décroissance asymptotique positive, amplitude lointaine, accord nominal/strict du mode normalisé sur le cœur. Les 13 échecs grossiers ne sont pas masqués : le niveau grossier est marqué diagnostic uniquement, et nominal/strict restent exigés.

**Source/champs.** certificats individuels `modal_checks`, `certification_policy`; rapport des politiques.  
**Statut.** **VÉRIFIÉE.**  
**Limite.** Ces tests attestent la cohérence numérique des champs aux eigenvaleurs retenues, pas leur identité physique globale.

---

# 3.5. Chronologie et correction FIX1

1. **Catalogue historique.** Production à partir des points historiques, témoins P2 et continuation/seeds.
2. **ID195.** À \((1.1,0.09)\), remplacement de la racine haute par l'extrémité basse issue de la continuation Blumen; 1 999 lignes préservées.
3. **IDs196–198.** Corrections de \(c_i\) : 0.183501071286→0.110355521283; 0.178725938711→0.114105805186; 0.169197863688→0.121932303742. Prédictions et grille nonanchor inchangées; zéro overlap avec les ancres.
4. **Source corrigée.** Ce CSV de 2 000 lignes devient la source de seeds du rebuild.
5. **Rebuild FIX1.** Recalcul des 2 000 eigenpaires et modes, puis certification; 13 modes nécessitent la politique raffinée nominale/stricte.
6. **Freeze.** Publication de `REF2000_CLASSICAL_2000.csv`, des 2 000 NPZ, des certificats et du long CSV modal de 17 202 000 lignes.

**Différences source corrigée → FIX1, post-traitement.** Coordonnées modifiées : 0. \(c_r\) diffère bit à bit pour 4 lignes, maximum \(3.7833\times10^{-10}\). \(c_i\) diffère bit à bit pour 1 327 lignes, mais seulement 4 dépassent \(10^{-12}\), maximum \(4.8885\times10^{-9}\). Aucune différence de composante ne dépasse \(10^{-8}\).

**Statut.** **VÉRIFIÉE.**  
**Affirmation interdite.** « 2 000 valeurs propres historiques ont été corrigées » : 2 000 ont été recalculées, mais quatre corrections de branche historiques sont documentées avant le rebuild.

---

# 3.6. Statistiques exactes de certification finale

Les statistiques suivantes sont des **post-traitements** des 2 000 certificats existants.

| Métrique | N | min | moyenne | médiane | P95 | max | seuil |
|---|---:|---:|---:|---:|---:|---:|---:|
| résidu spectral L50 | 2000 | 4.033e-15 | 1.673e-10 | 1.847e-11 | 7.991e-10 | 8.598e-9 | 1e-8 |
| résidu strict L50 | 2000 | 2.394e-14 | 1.675e-10 | 2.169e-11 | 7.981e-10 | 8.507e-9 | 1e-8 |
| résidu L60 | 2000 | 4.033e-15 | 1.673e-10 | 1.828e-11 | 7.991e-10 | 8.608e-9 | 1e-8 |
| max composante strict−L50 | 2000 | 0 | 6.331e-12 | 0 | 0 | 3.224e-9 | 1e-7 |
| max composante L60−L50 | 2000 | 0 | 0 | 0 | 0 | 0 | 1e-7 |
| \(\alpha|\Delta c_i|\), strict−L50 | 2000 | 0 | 1.693e-12 | 0 | 0 | 1.016e-9 | pas de gate séparé |
| différence complexe au seed corrigé | 2000 | 0 | 4.683e-12 | 1.735e-18 | 1.388e-17 | 4.889e-9 | revue à 1e-4 |
| L2 mode nominal/strict | 2000 | 4.007e-8 | 3.932e-6 | 3.276e-6 | 9.170e-6 | 1.046e-5 | 1e-3 |
| raccord \(\gamma\) grossier | 2000 | 1.002e-12 | 2.278e-8 | 1.102e-10 | 4.524e-8 | 3.594e-6 | 1e-6 si requis |
| raccord \(\gamma\) nominal | 2000 | 1.383e-13 | 6.448e-10 | 2.995e-11 | 1.280e-9 | 1.242e-7 | 1e-6 |
| raccord \(\gamma\) strict | 2000 | 1.857e-14 | 1.734e-10 | 2.146e-11 | 8.107e-10 | 8.109e-9 | 1e-6 |
| \(\mu_L\) | 2000 | 1.151e-4 | 8.489e-3 | 5.673e-3 | 2.525e-2 | 5.769e-2 | >0 |
| \(\mu_R\) | 2000 | 2.576e-3 | 6.452e-2 | 5.452e-2 | 1.626e-1 | 2.019e-1 | >0 |
| amplitude lointaine gauche | 2000 | 1.000e-6 | 1.000e-6 | 1.000e-6 | 1.000e-6 | 1.000e-6 | ≤1e-5 |
| amplitude lointaine droite | 2000 | 1.000e-6 | 1.000e-6 | 1.000e-6 | 1.000e-6 | 1.000e-6 | ≤1e-5 |

**Effectifs certifiés.** 2 000/2 000 spectraux; 2 000/2 000 modaux finaux; 1 987 par les trois niveaux, 13 par nominal+strict avec coarse diagnostic.  
**Statut.** **VÉRIFIÉE** pour les valeurs; **PARTIELLEMENT VÉRIFIÉE** comme estimation d'erreur.  
**Limite obligatoire.** Les écarts entre raffinements ne sont pas des bornes rigoureuses de l'erreur par rapport à une solution exacte.

---

# 3.7. Comparaison avec Blumen

**Données disponibles.** Les rapports conservent les hashes des CSV digitalisés et les résultats comparés, mais pas les deux CSV bruts dans le transfert actuel. Le diagnostic P2 comprend 40 points scouts. Pour \(c_i\) : 9 interpolations géométriques, 15 absences d'intersection Mach, 14 points hors niveaux positifs, 2 ambiguïtés multi-intersections. Pour \(c_r\) : 11, 15, 12 et 2 respectivement. Aucune extrapolation n'est autorisée.

**Métriques.** Les comparaisons utilisent l'interpolation géométrique entre contours de niveau et mesurent des écarts en \(\alpha\) ou en niveau. La revue physique enregistrée contient une divergence explicite à \(M=1.025,\alpha=0.173754863\) : \(c_i=0.1097859333\) contre estimation Blumen 0.0983103243, erreur absolue 0.0114756091; \(c_r\) non évaluable.

**Sources.** `p2_blumen_validation_v1/results/02_P2_VS_BLUMEN.csv`; `ref2000_branch_audit_v1/results/04_BLUMEN_PHYSICAL_REVIEW.json`; continuations locales.  
**Statut.** **PARTIELLEMENT VÉRIFIÉE.** Une figure globale ne possède pas une provenance autonome suffisante dans le transfert. S01B présente donc uniquement la comparaison locale qualifiée.  
**À éviter.** « REF2000 reproduces the Blumen branch globally » ou toute frontière redessinée/extrapolée.

---

# 3.8. F01 : statistiques et caption exactes

**Source.** `09_ARTICLE_ASSETS/FIGURES/F01/data/F01_SCALE_STATISTICS.json` et `F01_CAPTION.md`.

| variable | min | moyenne | médiane | P95 | max | échelle |
|---|---:|---:|---:|---:|---:|---|
| \(M\) | 1 | 1.500010395 | 1.5 | 1.95 | 2 | linéaire |
| \(\alpha\) | 0.05 | 0.163229938 | 0.157532877 | 0.313853550 | 0.359653866 | linéaire |
| \(c_r\) | -5.882537e-10 | 0.335093924 | 0.361035901 | 0.506353528 | 0.530311631 | linéaire |
| \(c_i\) | 2.529554e-4 | 0.037226434 | 0.025091304 | 0.116508343 | 0.146353866 | logarithmique |
| \(\alpha c_i\) | 6.545222e-5 | 0.004628983 | 0.003064647 | 0.014027520 | 0.019204856 | logarithmique |

**Caption exacte.**

> Classical supersonic Kelvin–Helmholtz instability over the 2,000 FIX1 reference coordinates: (a) real phase speed, \(c_r\); (b) imaginary phase speed, \(c_i\); and (c) temporal growth rate, \(\alpha c_i\). Markers are shown only at the coordinates actually sampled. The \(c_r\) color scale is linear; the strictly positive \(c_i\) and \(\alpha c_i\) scales are logarithmic. White regions are unsampled and must not be interpreted as stable. No interpolation, extrapolation, or neutral-stability boundary is shown.

**Statut.** **VÉRIFIÉE.** F01 n'a pas été régénérée ni modifiée pendant cette mission.

---

# 3.9. Répartition corps principal / Supplementary Material

## Corps principal

- Équation de Riccati et conditions asymptotiques, sans répéter tous les fallbacks.
- Nature irrégulière et non globale du support FIX1.
- 2 000 références recalculées et certifiées, avec la distinction 1 987/13.
- Rôle de seeds des références historiques et absence de preuve globale Blumen.
- 246 ancres uniques, 358 allocations, aucun overlap exact avec FIX1.
- Une phrase sur la multiplicité locale et sur la non-unicité à \((1.1,0.09)\).

## Supplementary Material

- Paramètres numériques détaillés, fallbacks et trois niveaux modaux.
- Tables complètes de seuils et statistiques.
- Chronologie IDs195–198 et différences source corrigée→FIX1.
- Deux modes coexistants, continuation Blumen, retour inverse, overlaps.
- Diagnostics des 13 coarse failures et des exposants de décroissance.
- Limites détaillées de la comparaison Blumen.

---

# 3.10. Synthèse des affirmations

## Affirmations défendables

1. FIX1 fournit 2 000 eigenpaires et modes classiques recalculés et numériquement cohérents sur un support échantillonné irrégulier.
2. Tous les résidus spectraux finaux respectent \(10^{-8}\); tous les modes finaux respectent les gates nominales/strictes.
3. Les ancres classiques sont distinctes des 2 000 cibles FIX1 et fournissent une supervision spectrale et modale complète.
4. La multiplicité locale est établie numériquement à \((1.1,0.09)\).
5. La continuation locale, le retour inverse modulo symétrie et les overlaps soutiennent la continuité de la racine basse issue de la provenance Blumen locale.
6. Les méthodes directes et de shooting sont comparées sur les mêmes cibles FIX1, mais avec des protocoles temporels différents explicitement documentés.

## Affirmations à éviter

- FIX1 couvre tout le domaine d'instabilité ou définit la frontière neutre.
- Les zones non échantillonnées sont stables.
- Les 2 000 cibles constituent un holdout externe jamais consulté pendant le développement.
- Les 2 000 valeurs historiques ont été corrigées; seules quatre corrections de branche historiques sont documentées avant le rebuild.
- La contrainte \(c_r\ge0\) est une loi physique.
- Une racine numériquement convergée est automatiquement la branche physique recherchée.
- La branche FIX1 est globalement unique.
- Toute la famille FIX1 est globalement identique à une branche de Blumen.
- Les différences entre raffinements sont des bornes exactes de l'erreur.
- Les 1 074 allocations cumulées des trois atlas sont 1 074 références classiques uniques.
- `q` désigne partout \(p_y\); dans les modes Riccati FIX1, `q=\Im(p_y/p)`.


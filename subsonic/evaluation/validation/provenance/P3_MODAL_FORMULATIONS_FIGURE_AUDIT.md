# Audit de la figure des formulations modales P3 — atlas canonique C50/N720

Date : 2026-11-25  
Source canonique : `results/p3/atlas_campaign_snapshots/releases/C50_N720_BASELINE_FULL_MODAL_RELEASE_v1/`  
Campagne : `C50_N720_SPECTRAL_MODAL_FULL_01`  
SHA256 de `ATLAS.json` : `a9482f5be19a74237b310721515dd0087a81dfaad06e77f25cea8ebbdb58b325`

## 1. Conclusion de l'audit

La release contient exactement 50 charts, chacun associé à une et une seule famille dans `ATLAS.json` :

| Famille interne | Appellation scientifique retenue pour la publication | Nombre |
|---|---|---:|
| `pq_etaaware` | **Subsonic-coordinate-enriched pressure–gradient representation** | 24 |
| `pQscaled` | **Wavenumber-scaled pressure–gradient representation** | 17 |
| `pq_legacy` | **Standard pressure–gradient representation** | 9 |

Les 24 modèles `pq_etaaware` et les 9 modèles `pq_legacy` prédisent bien les mêmes champs physiques complexes `(p,q)` et utilisent les mêmes équations physiques du premier ordre. Leur différence est l'encodage des entrées du réseau modal, pas une équation propre différente. La famille `pQscaled` prédit `(p,Q)` avec `Q=q/alpha`; elle emploie une forme algébriquement mise à l'échelle des résidus et des conditions aux limites.

## 2. Définitions vérifiées dans le code

### 2.1 Standard pressure–gradient representation

- Appel externe du réseau modal : `(y, alpha, M)`.
- Caractéristiques internes : `y/ymax`, `alpha` normalisé, `M` normalisé et paires de Fourier `sin(k pi y/ymax)`, `cos(k pi y/ymax)`.
- Quatre sorties réelles assemblées en deux champs complexes `(p,q)`.
- Résidus, avec `D=U-i c_i`, `U=tanh(y)` :

  `r_compat = p_y - q`

  `r_ode = q_y - 2 U_y q/D - alpha^2 (1-M^2 D^2) p`.

- Conditions sortantes : `q_L-lambda_L p_L=0`, `q_R+lambda_R p_R=0`.

Preuves : `source/originals/train_kh_subsonic_2d_pressure_pq_firstorder_mini.py`, lignes 55–113 et 210–263; synthèse dans `provenance/GLOBAL_TRAINING_PROTOCOL.md`, lignes 46–50.

### 2.2 Subsonic-coordinate-enriched pressure–gradient representation

- Même appel externe et mêmes sorties physiques complexes `(p,q)`.
- Même système de résidus physiques que la représentation standard.
- L'encodage ajoute quatre caractéristiques adaptées au domaine subsonique :
  - `eta = alpha/sqrt(1-M^2)` normalisé ;
  - `2 sqrt(1-M^2)-1` ;
  - `tanh(alpha y)` ;
  - `tanh(sqrt(1-M^2) y)`.
- Les deux dernières coordonnées donnent au réseau une information explicite sur l'échelle spatiale des modes larges ou compacts.

Preuves : `source/originals/train_subsonic_seedGEP_pq2d_continuous_M_alpha_etaaware.py`, lignes 50–143; `provenance/GLOBAL_TRAINING_PROTOCOL.md`, ligne 46.

Le nom « subsonic-coordinate-enriched » est préféré à « parameter-adapted » car il décrit précisément ce qui est ajouté sans suggérer qu'un autre système d'équations est résolu.

### 2.3 Wavenumber-scaled pressure–gradient representation

- Le réseau modal reprend l'encodage standard mais interprète ses deux champs complexes comme `(p,Q)` avec `Q=q/alpha`.
- Le champ physique utilisé pour les diagnostics est reconstruit par `q=alpha Q`.
- Résidus mis à l'échelle :

  `r_compat = p_y/alpha - Q`

  `r_ode = Q_y - 2 U_y Q/D - alpha (1-M^2 D^2) p`.

- Conditions sortantes mises à l'échelle : `Q_L-(lambda_L/alpha)p_L=0`, `Q_R+(lambda_R/alpha)p_R=0`.

Preuves : `source/originals/train_subsonic_seedGEP_pQscaled2d_continuous_M_alpha.py`, lignes 23–34, 121–202 et 205–223; `configs/global/modal_supervision.json`; `provenance/GLOBAL_TRAINING_PROTOCOL.md`, lignes 46–50.

Cette transformation représente les mêmes champs physiques après reconstruction, mais elle change l'échelle numérique de l'objectif. Elle constitue donc une véritable variante de formulation, et non un simple renommage de sortie.

## 3. Géométrie représentée

Chaque entrée de `ATLAS.json` définit un rectangle fermé dans `(M,eta)`. La figure transforme exactement ses deux bords horizontaux par

`alpha(M) = eta sqrt(1-M^2)`

et conserve les côtés verticaux aux bornes de Mach. Les bords deviennent donc courbes dans le plan physique `(M,alpha)`. La courbe noire discontinue est la frontière neutre analytique `alpha=sqrt(1-M^2)`, c'est-à-dire `eta=1`.

Le grand panneau superpose uniquement des **contours non remplis**. Les trois petits panneaux utilisent chacun une seule couleur et montrent séparément les domaines d'une famille. Cette composition évite que les recouvrements transparents produisent une quatrième couleur. Elle représente les domaines d'entraînement des charts, pas des cellules de routage exclusives. La règle de routage de la release — aire minimale, distance centrale quadratique normalisée puis identifiant du chart — n'est pas utilisée pour changer ou découper la géométrie affichée.

Source géométrique et catégorielle unique : `runs/C50_N720_SPECTRAL_MODAL_FULL_01/atlas/ATLAS.json`, tableau `models[]`. La cohérence des 50 domaines et familles a été contrôlée contre les 50 fichiers `configs/experts/<chart>.json`, y compris leur `config_sha256` consigné dans l'atlas.

## 4. Correspondance exacte des 50 charts

| # | Chart | Représentation scientifique | Domaine M | Domaine eta |
|---:|---|---|---:|---:|
| 1 | `ULTRALOW_M002_006_eta002_006` | Wavenumber-scaled pressure–gradient | [0.02, 0.06] | [0.02, 0.06] |
| 2 | `LMEDGE_VLOW` | Wavenumber-scaled pressure–gradient | [0.02, 0.06] | [0.05, 0.13] |
| 3 | `LMEDGE_LOW` | Subsonic-coordinate-enriched pressure–gradient | [0.02, 0.06] | [0.12, 0.40] |
| 4 | `LMEDGE_MID` | Subsonic-coordinate-enriched pressure–gradient | [0.02, 0.06] | [0.35, 0.55] |
| 5 | `LMEDGE_HIGH` | Subsonic-coordinate-enriched pressure–gradient | [0.02, 0.06] | [0.55, 0.65] |
| 6 | `LMEDGE_NEUTRAL1` | Subsonic-coordinate-enriched pressure–gradient | [0.02, 0.06] | [0.65, 0.80] |
| 7 | `LMEDGE_NEUTRAL2` | Subsonic-coordinate-enriched pressure–gradient | [0.02, 0.06] | [0.80, 0.92] |
| 8 | `LMEDGE_NEUTRAL3` | Subsonic-coordinate-enriched pressure–gradient | [0.02, 0.06] | [0.92, 0.98] |
| 9 | `ETAEDGE_LM` | Wavenumber-scaled pressure–gradient | [0.05, 0.35] | [0.02, 0.06] |
| 10 | `LOWM_EXT_VLOW_EXTREME` | Wavenumber-scaled pressure–gradient | [0.05, 0.10] | [0.05, 0.12] |
| 11 | `LOWM_EXT_VLOW_MOD` | Wavenumber-scaled pressure–gradient | [0.05, 0.10] | [0.12, 0.25] |
| 12 | `LOWM_EXT_LOW` | Subsonic-coordinate-enriched pressure–gradient | [0.05, 0.10] | [0.25, 0.40] |
| 13 | `LOWM_EXT_MID` | Subsonic-coordinate-enriched pressure–gradient | [0.05, 0.10] | [0.35, 0.55] |
| 14 | `LOWM_EXT_HIGH` | Subsonic-coordinate-enriched pressure–gradient | [0.05, 0.10] | [0.55, 0.65] |
| 15 | `LOWM_EXT_NEUTRAL1` | Subsonic-coordinate-enriched pressure–gradient | [0.05, 0.10] | [0.65, 0.80] |
| 16 | `LOWM_EXT_NEUTRAL2` | Subsonic-coordinate-enriched pressure–gradient | [0.05, 0.10] | [0.80, 0.92] |
| 17 | `LOWM_EXT_NEUTRAL3` | Subsonic-coordinate-enriched pressure–gradient | [0.05, 0.10] | [0.92, 0.98] |
| 18 | `VLOW_EXTREME_CI_ONLY` | Wavenumber-scaled pressure–gradient | [0.10, 0.70] | [0.05, 0.12] |
| 19 | `VLOW_MOD_QSCALED` | Wavenumber-scaled pressure–gradient | [0.10, 0.70] | [0.12, 0.25] |
| 20 | `LOW` | Standard pressure–gradient | [0.10, 0.70] | [0.25, 0.40] |
| 21 | `MID` | Standard pressure–gradient | [0.10, 0.70] | [0.35, 0.55] |
| 22 | `HIGH_LOWM_COMPACTY` | Standard pressure–gradient | [0.10, 0.40] | [0.55, 0.65] |
| 23 | `NEUTRAL1_LOWM` | Standard pressure–gradient | [0.10, 0.40] | [0.65, 0.80] |
| 24 | `NEUTRAL2_LOWM` | Standard pressure–gradient | [0.10, 0.40] | [0.80, 0.92] |
| 25 | `NEUTRAL3_LOWM` | Standard pressure–gradient | [0.10, 0.40] | [0.92, 0.98] |
| 26 | `ETAEDGE_MM` | Wavenumber-scaled pressure–gradient | [0.30, 0.70] | [0.02, 0.06] |
| 27 | `HIGH_HIM` | Standard pressure–gradient | [0.35, 0.70] | [0.50, 0.65] |
| 28 | `NEUTRAL1_HIM` | Standard pressure–gradient | [0.35, 0.70] | [0.65, 0.80] |
| 29 | `NEUTRAL2_HIM` | Standard pressure–gradient | [0.35, 0.70] | [0.80, 0.92] |
| 30 | `N3_LOW` | Wavenumber-scaled pressure–gradient | [0.35, 0.55] | [0.92, 0.98] |
| 31 | `N3_HIGH` | Wavenumber-scaled pressure–gradient | [0.50, 0.70] | [0.92, 0.98] |
| 32 | `ETAEDGE_HM1` | Wavenumber-scaled pressure–gradient | [0.68, 0.86] | [0.02, 0.06] |
| 33 | `HM1_VLOW_EXTREME` | Wavenumber-scaled pressure–gradient | [0.70, 0.85] | [0.05, 0.12] |
| 34 | `HM1_VLOW_MOD` | Wavenumber-scaled pressure–gradient | [0.70, 0.85] | [0.12, 0.25] |
| 35 | `HM1_LOW` | Subsonic-coordinate-enriched pressure–gradient | [0.70, 0.85] | [0.25, 0.40] |
| 36 | `HM1_MID` | Subsonic-coordinate-enriched pressure–gradient | [0.70, 0.85] | [0.35, 0.55] |
| 37 | `HM1_HIGH` | Subsonic-coordinate-enriched pressure–gradient | [0.70, 0.85] | [0.55, 0.65] |
| 38 | `HM1_NEUTRAL1` | Subsonic-coordinate-enriched pressure–gradient | [0.70, 0.85] | [0.65, 0.80] |
| 39 | `HM1_NEUTRAL2` | Subsonic-coordinate-enriched pressure–gradient | [0.70, 0.85] | [0.80, 0.92] |
| 40 | `HM1_NEUTRAL3` | Subsonic-coordinate-enriched pressure–gradient | [0.70, 0.85] | [0.92, 0.98] |
| 41 | `ETAEDGE_HM2A` | Wavenumber-scaled pressure–gradient | [0.84, 0.93] | [0.02, 0.06] |
| 42 | `HM2_VLOW_EXTREME` | Wavenumber-scaled pressure–gradient | [0.85, 0.98] | [0.05, 0.12] |
| 43 | `HM2_VLOW_MOD` | Wavenumber-scaled pressure–gradient | [0.85, 0.98] | [0.12, 0.25] |
| 44 | `HM2_LOW` | Subsonic-coordinate-enriched pressure–gradient | [0.85, 0.98] | [0.25, 0.40] |
| 45 | `HM2_MID` | Subsonic-coordinate-enriched pressure–gradient | [0.85, 0.98] | [0.35, 0.55] |
| 46 | `HM2_HIGH` | Subsonic-coordinate-enriched pressure–gradient | [0.85, 0.98] | [0.55, 0.65] |
| 47 | `HM2_NEUTRAL1` | Subsonic-coordinate-enriched pressure–gradient | [0.85, 0.98] | [0.65, 0.80] |
| 48 | `HM2_NEUTRAL2` | Subsonic-coordinate-enriched pressure–gradient | [0.85, 0.98] | [0.80, 0.92] |
| 49 | `HM2_NEUTRAL3` | Subsonic-coordinate-enriched pressure–gradient | [0.85, 0.98] | [0.92, 0.98] |
| 50 | `ETAEDGE_HM2B` | Wavenumber-scaled pressure–gradient | [0.92, 0.98] | [0.02, 0.06] |

## 5. Motivation théorique et niveau de preuve

### Représentation standard

**Motivation théorique.** C'est la transcription directe du système pression–gradient du premier ordre. Elle fournit la représentation de référence la plus simple dans les régions centrales de l'atlas.

**Observation dans la release.** Les neuf charts couvrent principalement les Mach intermédiaires `0.10–0.70` et `eta=0.25–0.98`, avec recouvrements. Cette implantation est un fait de configuration, pas une preuve qu'elle est optimale dans cette région.

### Représentation enrichie en coordonnées subsoniques

**Motivation théorique.** L'ajout explicite de `eta`, de la coupure `sqrt(1-M^2)` et de coordonnées de forme dépendant de `alpha y` et de la coupure fournit au MLP les échelles qui contrôlent la géométrie subsonique et la compacité spatiale des modes, tout en conservant exactement les champs physiques `(p,q)`.

**Observation dans la release.** Les 24 charts sont situés aux deux bords de Mach (`M<=0.10` et `M>=0.70`) pour `eta>=0.12` ou `0.25` selon le sous-domaine. Cette sélection régionale est confirmée par les configurations finales. Aucune ablation contrôlée stockée ne compare cette représentation à la représentation standard sur les mêmes domaines avec des budgets identiques.

### Représentation mise à l'échelle par le nombre d'onde

**Motivation théorique.** Pour faible `alpha`, `q=alpha Q` peut être petit devant `p`; apprendre `Q=q/alpha` rééquilibre les amplitudes et retire un facteur `alpha` des résidus et conditions aux limites. Il s'agit d'une motivation de conditionnement numérique.

**Observation dans la release.** Quinze des dix-sept charts occupent `eta<=0.25` ou les bandes de très faible `eta`; les deux exceptions `N3_LOW` et `N3_HIGH` sont proches de la neutralité (`eta=0.92–0.98`) et appartiennent à une branche historique distincte avec reprise de poids et supervision Gamma. La motivation « faible alpha » ne doit donc pas être extrapolée à ces deux N3.

### Preuve expérimentale disponible

La release finale prouve que les trois formulations ont été utilisées dans l'atlas de production et que leurs checkpoints ont été assemblés. Elle ne contient pas d'ablation contrôlée isolant la formulation sur les mêmes charts, ancres, architectures, budgets et initialisations. `reports/HISTORICAL_DIFFERENCES.md` indique explicitement qu'aucun code d'ablation de formulation n'est implémenté dans le paquet. Les scores TEST finaux par famille seraient en outre confondus avec la région physique et les autres hyperparamètres.

Conclusion admissible pour l'article : les représentations locales ont été retenues comme adaptations de représentation et de conditionnement au sein de l'atlas hétérogène. Conclusion non admissible : chacune serait quantitativement supérieure aux deux autres dans sa région sur la base d'une comparaison contrôlée.

## 6. Génération et contrôles

Script reproductible : `scripts/generate_figures/generate_p3_modal_formulations.py`.

Le script :

1. lit exclusivement la release canonique ;
2. exige 50 identifiants uniques ;
3. exige le comptage exact 24/17/9 ;
4. vérifie chaque SHA256 de configuration contre `ATLAS.json` ;
5. vérifie l'identité, la famille et les quatre bornes de chaque configuration ;
6. transforme les domaines sans routage ni interpolation scientifique ;
7. produit les deux variantes depuis la même liste de modèles.

Contrôle visuel exécuté sur les deux PNG après une itération de correction d'espacement : aucun texte ni panneau coupé, aucune collision entre le panneau principal et les titres inférieurs, légende contenue, couleurs cohérentes et label `(a)` visible. La version article n'a pas de titre principal. Les PNG ont été exportés à 360 dpi : `2592×2934` pixels pour la version principale et `2592×2790` pour la version article. Les PDF sont vectoriels, en une page, et les SVG conservent le texte et les chemins vectoriels.

## 7. Assets produits

| Variante | Format | Chemin | SHA256 |
|---|---|---|---|
| Main, avec titre | PDF | `figures/main/p3_modal_formulations.pdf` | `0eff24d63c5a5f7613250547216c552804a822b2fc6a7fb06a594bc8d62b81d1` |
| Main, avec titre | SVG | `figures/main/p3_modal_formulations.svg` | `058d58aa176acabf06c4c4c66681b90193834e58f7cdcac96f65e2d83d38cc8c` |
| Main, avec titre | PNG | `figures/main/p3_modal_formulations.png` | `c6b376df6aa82684370f50e027b553e22f569ee1503f3d03f5b45a23d18b0204` |
| Article, sans titre | PDF | `figures/article/p3_modal_formulations_article.pdf` | `aa664127d7e1a8acded5909b5025566d1457356a3214b15376af74501b0638e7` |
| Article, sans titre | SVG | `figures/article/p3_modal_formulations_article.svg` | `10a42dfd92ce6857481ad2d80259683fa4c10c0cb211b06319d571796b3d2177` |
| Article, sans titre | PNG | `figures/article/p3_modal_formulations_article.png` | `02add78bf7f7da5f2ffd78e924f1ed13f5b752010a5e3b7bd21bb78a0fbc814e` |

## 8. Proposition de légende anglaise

> **Modal representations used in the canonical C50/N720 atlas.** The chart domains are rectangles in `(M,eta)`, with `eta=alpha/sqrt(1-M^2)`, and therefore have curved boundaries in the physical `(M,alpha)` plane. Panel (a) overlays the boundaries of all 50 overlapping training domains; panels (b–d) separate the three modal representations for clarity. The subsonic-coordinate-enriched pressure–gradient representation predicts the same complex fields `(p,q)` as the standard pressure–gradient representation but augments the network inputs with subsonic and mode-shape coordinates. The wavenumber-scaled representation predicts `(p,Q)`, where `Q=q/alpha`, and uses consistently scaled residuals and far-field conditions. The dashed curve is the analytical neutral boundary `alpha=sqrt(1-M^2)`. The displayed domains are training charts, not exclusive routing cells.

## 9. Informations non vérifiées ou non démontrées

- Aucune comparaison contrôlée n'établit la supériorité causale d'une famille sur les autres.
- L'intention historique exacte ayant conduit au choix de chaque famille n'est pas intégralement certifiée ; la motivation donnée ici combine les transformations vérifiées dans le code et leur intérêt numérique théorique.
- Les différences de performance entre familles ne peuvent pas être isolées des régions, budgets, capacités et généalogies d'entraînement.
- La figure ne représente pas le routage effectif point par point et ne doit pas être interprétée comme une partition exclusive du domaine.

Aucun entraînement, shooting, chargement de checkpoint, recalcul de référence ou modification de la release n'a été effectué. Aucun fichier du manuscrit original n'a été modifié.

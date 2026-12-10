# Audit scientifique ciblé — Section 4.3 : construction de l’atlas subsonique

Date : 2026-11-25  
Périmètre exclusif : `results/p3/atlas_campaign_snapshots/releases/C50_N720_BASELINE_FULL_MODAL_RELEASE_v1/`  
Campagne exécutée : `C50_N720_SPECTRAL_MODAL_FULL_01`  
Figure auditée : `figures/article/p3_modal_formulations_article.pdf`

## 1. Portée, vocabulaire de preuve et conclusion courte

Cet audit ne réutilise aucun protocole C50/N340 pour déduire la méthode C50/N720. Il lit uniquement la release canonique C50/N720, ses reçus d’exécution, le générateur figé des coordonnées C50/N720 et les assets locaux de l’article. Aucun entraînement, shooting, chargement de checkpoint ou réévaluation PINN n’a été exécuté.

Les statuts employés sont :

- **FAIT VÉRIFIÉ** : directement porté par un artefact exécuté, une configuration finale ou du code canonique ;
- **CHOIX MÉTHODOLOGIQUE DOCUMENTÉ** : règle explicitement inscrite dans le générateur ou le manifeste, sans prétention d’optimalité physique ;
- **INTERPRÉTATION** : explication cohérente avec les équations et la géométrie, mais non certifiée comme motivation historique de la décision ;
- **NOT VERIFIED** : aucune preuve locale suffisante dans le périmètre autorisé.

Conclusion courte : la géométrie finale, la génération des 720 coordonnées, les 864 affectations, les trois formulations, la figure et le routage final sont auditables. En revanche, la release ne reconstitue pas la règle scientifique ou algorithmique ayant initialement produit les 50 rectangles, ni la justification historique chart par chart du choix de formulation.

## 2. Chaîne de preuves canonique

| Élément | Source primaire | Élément de preuve |
|---|---|---|
| 50 experts exécutés, domaines et familles | `runs/C50_N720_SPECTRAL_MODAL_FULL_01/atlas/ATLAS.json` | 50 entrées `models[]`; SHA256 `a9482f5be19a74237b310721515dd0087a81dfaad06e77f25cea8ebbdb58b325` |
| Configurations figées | `configs/experts/*.json` | identité, famille et quatre bornes vérifiées contre `ATLAS.json`; 50/50 SHA256 concordants |
| Plan des 720 coordonnées | `data/p3/coordinates/KH_C50_N720_COORDINATES_FROZEN_v1/GENERATE_AND_AUDIT_C50_N720_TEST2000.py` | règles de génération, seeds, séparation et écriture des identifiants |
| Manifeste du plan | `data/p3/coordinates/KH_C50_N720_COORDINATES_FROZEN_v1/generated/MANIFEST.json` | 720 TRAIN, 2000 TEST, règles et SHA256 des trois CSV figés |
| Statut de gel | `data/p3/coordinates/KH_C50_N720_COORDINATES_FROZEN_v1/FREEZE_STATUS.json` | unicité, absence de recouvrement TRAIN/TEST, distance minimale et hash des coordonnées |
| Affectation géométrique | `scripts/common.py`, lignes 41–64 de la release | rectangles fermés, contrôle des `eligible_charts`, 864 usages et union de 720 IDs |
| Affectations effectivement entraînées | 50 fichiers `runs/C50_N720_SPECTRAL_MODAL_FULL_01/<chart>/joint/COMPLETE.json` | listes `classically_supervised_ids`, supervision modale active et empreintes des sorties |
| Routage final | `scripts/evaluation_core.py`, lignes 4–12 ; `ATLAS.json`, lignes 607–608 | tri aire, distance centrale normalisée, identifiant ; tolérance `5e-10` |
| Figure | `scripts/generate_figures/generate_p3_modal_formulations.py` | transformation exacte `(M,eta) -> (M,alpha)`, séparation 24/17/9 et panneaux (a–d) |

Limite de packaging : les CSV `ANCHORS_720_SPECTRAL_MODAL_COORDINATES.csv`, `TEST_2000_SEALED_COORDINATES.csv` et `CHART_USAGE_50.csv` ne sont pas copiés dans le sous-répertoire local de la release canonique. Leurs SHA256 sont cependant fixés dans `configs/global/training.json`, `generated/MANIFEST.json`, `FREEZE_STATUS.json` et `provenance/audit_anchors_readonly.py`. Les 50 reçus JOINT conservent en outre les listes d’IDs réellement utilisées. Cette absence empêche une nouvelle inspection ligne par ligne du CSV canonique depuis ce seul dossier, mais elle ne rend pas ambiguës la règle, les comptages exécutés ou la géométrie finale inscrite dans `ATLAS.json`.

## 3. Construction effective des 50 charts

### 3.1 Géométrie finale vérifiée

**FAIT VÉRIFIÉ.** L’atlas final contient 50 rectangles fermés dans le plan `(M,eta)`, avec

`eta = alpha / sqrt(1-M^2)` et donc `alpha = eta sqrt(1-M^2)`.

L’enveloppe déclarée est `[0.02,0.98] x [0.02,0.98]`. Les rectangles se recouvrent : ils ne constituent ni une partition disjointe, ni les cellules exclusives du routeur. Après transformation dans le plan physique `(M,alpha)`, les bords à `eta` constant deviennent les courbes `alpha(M)=eta sqrt(1-M^2)` et les bords à `M` constant restent verticaux.

Les bornes finales sont portées à la fois par les 50 configurations et par l’`ATLAS.json` assemblé après entraînement. L’audit local de cette réponse a vérifié les 50 identités, les 50 familles, les 200 bornes et les 50 SHA256 de configuration : aucune divergence.

### 3.2 Comment les bornes ont été choisies

**FAIT VÉRIFIÉ.** Le générateur C50/N720 ne crée pas les rectangles. Il exige en entrée un tableau de 50 charts existants, en lit `chart_id`, `family`, `mach_min`, `mach_max`, `eta_min`, `eta_max`, puis vérifie uniquement leur unicité et leur inclusion dans `[0.02,0.98]^2` (`GENERATE_AND_AUDIT_C50_N720_TEST2000.py`, lignes 37–50). Les configurations finales qualifient ces valeurs de `FROZEN_COORDINATE_DOMAIN` et citent `CHART_USAGE_50.csv` comme source.

**NOT VERIFIED.** Aucun artefact de la release canonique ne décrit un algorithme qui aurait calculé ces 50 rectangles, une séquence d’ajustements manuels, un seuil d’erreur, une densification adaptative ou une combinaison explicite de ces procédés. La méthode initiale de choix des bornes ne peut donc pas être classée honnêtement comme algorithmique, manuelle ou hybride. Ce qui est démontré est une **réutilisation figée de 50 rectangles préexistants**, pas leur historique de conception.

Formulation admissible pour l’article : « We retained 50 overlapping rectangular chart domains in `(M,eta)` from the frozen atlas design. »  
Formulation non admissible : « The chart boundaries were generated adaptively from a prescribed error threshold. »

## 4. Sélection des 720 coordonnées classiques

### 4.1 Règle exacte

**CHOIX MÉTHODOLOGIQUE DOCUMENTÉ.** Les 720 coordonnées ont été générées une seule fois dans `(M,eta)` puis partagées par la supervision spectrale et modale :

1. **320 ancres globales** issues d’une séquence de Sobol brouillée sur `(0.02,0.98)^2`, seed `20261020` ; le générateur prépare `2^11` candidats et accepte les 320 premiers qui satisfont les garde-fous.
2. **400 ancres à quota local**, soit 8 par chart pour les 50 rectangles ; pour le chart d’indice `j`, une séquence de Sobol brouillée est générée dans son rectangle avec la seed `20261021+j`, à partir de `2^8` candidats.
3. Toute coordonnée est arrondie à 12 décimales avant insertion.
4. Une séparation euclidienne minimale de `0.0015` dans le plan `(M,eta)` est imposée entre nouvelles ancres et ancres déjà acceptées.
5. Une coordonnée proposée doit être couverte par au moins un chart ; pour un quota local, elle doit aussi être couverte par le chart source.
6. Les doublons exacts sont rejetés. Si le holdout historique de 2048 points est fourni, ses coordonnées sont également interdites.
7. Le contrôle final exige au moins une ancre dans chacune des 64 cellules d’un maillage de contrôle `8 x 8` du domaine global.

Sources : constantes et seeds aux lignes 18–26 ; filtrage aux lignes 53–95 ; Sobol aux lignes 98–101 ; génération TRAIN aux lignes 127–134 ; contrôle `8 x 8` aux lignes 158–162 du générateur figé.

### 4.2 Signification géométrique

**CHOIX MÉTHODOLOGIQUE DOCUMENTÉ.** Le bloc global assure la couverture de l’ensemble du domaine. Les quotas égaux par chart augmentent mécaniquement la densité par unité d’aire dans les petits rectangles spécialisés. Le manifeste appelle explicitement ce mécanisme un **proxy géométrique**, et non une adaptation fondée sur une erreur physique mesurée.

Le processus est séquentiel : les 320 ancres globales sont acceptées d’abord, puis les quotas locaux dans l’ordre des 50 charts. Un point créé pour le quota d’un chart peut appartenir géométriquement à plusieurs charts, mais il ne devient jamais plusieurs ancres globales.

### 4.3 Séparation avec TEST

**FAIT VÉRIFIÉ.** TEST2000 n’a pas servi à choisir ou ajuster les 720 ancres. Il a été généré **après** les ancres : 1500 points globaux puis 10 par chart. Les ancres sont passées comme ensemble bloquant et une distance minimale TRAIN–TEST de `0.002` est exigée. Le statut figé enregistre :

- 720 TRAIN uniques ;
- 2000 TEST uniques ;
- zéro recouvrement TRAIN/TEST aux arrondis de 6 à 12 décimales ;
- distance minimale observée `0.002074769842863476` dans `(M,eta)` ;
- zéro recouvrement avec l’ancien holdout de 2048 points, lorsque fourni.

Il serait imprécis d’écrire que les ancres ont été optimisées « contre » TEST : TEST a été tenu hors sélection et construit ensuite sous contrainte de disjonction.

## 5. Affectation des ancres aux charts et 864 usages locaux

### 5.1 Règle d’appartenance

**FAIT VÉRIFIÉ.** Une ancre `(M,eta)` est affectée à **tous** les charts dont le rectangle fermé la contient :

`mach_min <= M <= mach_max` et `eta_min <= eta <= eta_max`.

Les frontières sont donc inclusives. Aucune tolérance n’est appliquée à l’affectation TRAIN dans `common.py`; la tolérance `5e-10` appartient au routeur d’inférence, pas à la construction des listes d’entraînement. Les champs `eligible_charts` du CSV figé sont contrôlés contre cette recomposition géométrique.

Dans une zone de recouvrement, une même ancre globale supervise chacun des experts couvrants. Elle conserve le même identifiant et les mêmes références spectrale et modale ; elle n’est ni dupliquée dans l’ensemble global, ni arbitrée par le routeur pendant l’entraînement.

### 5.2 Comptages exécutés

Les 50 reçus JOINT fournissent les listes exactes `classically_supervised_ids`. Leur lecture agrégée donne :

- 50 charts ;
- 864 usages locaux ;
- union exacte `A720_0000` à `A720_0719`, soit 720 IDs ;
- 144 usages supplémentaires dus aux recouvrements ;
- 585 ancres utilisées par 1 chart, 130 par 2 charts, 1 par 3 charts et 4 par 4 charts ;
- 10 à 52 ancres par expert.

Cette distribution satisfait `585 + 2*130 + 3*1 + 4*4 = 864`.

| Chart | Famille | Domaine `(M,eta)` | Ancres locales exécutées |
|---|---|---|---:|
| `ULTRALOW_M002_006_eta002_006` | `pQscaled` | `[0.02,0.06] x [0.02,0.06]` | 10 |
| `LMEDGE_VLOW` | `pQscaled` | `[0.02,0.06] x [0.05,0.13]` | 13 |
| `LMEDGE_LOW` | `pq_etaaware` | `[0.02,0.06] x [0.12,0.40]` | 18 |
| `LMEDGE_MID` | `pq_etaaware` | `[0.02,0.06] x [0.35,0.55]` | 14 |
| `LMEDGE_HIGH` | `pq_etaaware` | `[0.02,0.06] x [0.55,0.65]` | 10 |
| `LMEDGE_NEUTRAL1` | `pq_etaaware` | `[0.02,0.06] x [0.65,0.80]` | 12 |
| `LMEDGE_NEUTRAL2` | `pq_etaaware` | `[0.02,0.06] x [0.80,0.92]` | 11 |
| `LMEDGE_NEUTRAL3` | `pq_etaaware` | `[0.02,0.06] x [0.92,0.98]` | 11 |
| `ETAEDGE_LM` | `pQscaled` | `[0.05,0.35] x [0.02,0.06]` | 17 |
| `LOWM_EXT_VLOW_EXTREME` | `pQscaled` | `[0.05,0.10] x [0.05,0.12]` | 14 |
| `LOWM_EXT_VLOW_MOD` | `pQscaled` | `[0.05,0.10] x [0.12,0.25]` | 11 |
| `LOWM_EXT_LOW` | `pq_etaaware` | `[0.05,0.10] x [0.25,0.40]` | 14 |
| `LOWM_EXT_MID` | `pq_etaaware` | `[0.05,0.10] x [0.35,0.55]` | 18 |
| `LOWM_EXT_HIGH` | `pq_etaaware` | `[0.05,0.10] x [0.55,0.65]` | 13 |
| `LOWM_EXT_NEUTRAL1` | `pq_etaaware` | `[0.05,0.10] x [0.65,0.80]` | 11 |
| `LOWM_EXT_NEUTRAL2` | `pq_etaaware` | `[0.05,0.10] x [0.80,0.92]` | 13 |
| `LOWM_EXT_NEUTRAL3` | `pq_etaaware` | `[0.05,0.10] x [0.92,0.98]` | 10 |
| `VLOW_EXTREME_CI_ONLY` | `pQscaled` | `[0.10,0.70] x [0.05,0.12]` | 25 |
| `VLOW_MOD_QSCALED` | `pQscaled` | `[0.10,0.70] x [0.12,0.25]` | 37 |
| `LOW` | `pq_legacy` | `[0.10,0.70] x [0.25,0.40]` | 40 |
| `MID` | `pq_legacy` | `[0.10,0.70] x [0.35,0.55]` | 52 |
| `HIGH_LOWM_COMPACTY` | `pq_legacy` | `[0.10,0.40] x [0.55,0.65]` | 21 |
| `NEUTRAL1_LOWM` | `pq_legacy` | `[0.10,0.40] x [0.65,0.80]` | 27 |
| `NEUTRAL2_LOWM` | `pq_legacy` | `[0.10,0.40] x [0.80,0.92]` | 20 |
| `NEUTRAL3_LOWM` | `pq_legacy` | `[0.10,0.40] x [0.92,0.98]` | 17 |
| `ETAEDGE_MM` | `pQscaled` | `[0.30,0.70] x [0.02,0.06]` | 18 |
| `HIGH_HIM` | `pq_legacy` | `[0.35,0.70] x [0.50,0.65]` | 29 |
| `NEUTRAL1_HIM` | `pq_legacy` | `[0.35,0.70] x [0.65,0.80]` | 26 |
| `NEUTRAL2_HIM` | `pq_legacy` | `[0.35,0.70] x [0.80,0.92]` | 23 |
| `N3_LOW` | `pQscaled` | `[0.35,0.55] x [0.92,0.98]` | 18 |
| `N3_HIGH` | `pQscaled` | `[0.50,0.70] x [0.92,0.98]` | 15 |
| `ETAEDGE_HM1` | `pQscaled` | `[0.68,0.86] x [0.02,0.06]` | 14 |
| `HM1_VLOW_EXTREME` | `pQscaled` | `[0.70,0.85] x [0.05,0.12]` | 13 |
| `HM1_VLOW_MOD` | `pQscaled` | `[0.70,0.85] x [0.12,0.25]` | 13 |
| `HM1_LOW` | `pq_etaaware` | `[0.70,0.85] x [0.25,0.40]` | 20 |
| `HM1_MID` | `pq_etaaware` | `[0.70,0.85] x [0.35,0.55]` | 22 |
| `HM1_HIGH` | `pq_etaaware` | `[0.70,0.85] x [0.55,0.65]` | 13 |
| `HM1_NEUTRAL1` | `pq_etaaware` | `[0.70,0.85] x [0.65,0.80]` | 16 |
| `HM1_NEUTRAL2` | `pq_etaaware` | `[0.70,0.85] x [0.80,0.92]` | 15 |
| `HM1_NEUTRAL3` | `pq_etaaware` | `[0.70,0.85] x [0.92,0.98]` | 11 |
| `ETAEDGE_HM2A` | `pQscaled` | `[0.84,0.93] x [0.02,0.06]` | 12 |
| `HM2_VLOW_EXTREME` | `pQscaled` | `[0.85,0.98] x [0.05,0.12]` | 14 |
| `HM2_VLOW_MOD` | `pQscaled` | `[0.85,0.98] x [0.12,0.25]` | 15 |
| `HM2_LOW` | `pq_etaaware` | `[0.85,0.98] x [0.25,0.40]` | 16 |
| `HM2_MID` | `pq_etaaware` | `[0.85,0.98] x [0.35,0.55]` | 20 |
| `HM2_HIGH` | `pq_etaaware` | `[0.85,0.98] x [0.55,0.65]` | 12 |
| `HM2_NEUTRAL1` | `pq_etaaware` | `[0.85,0.98] x [0.65,0.80]` | 16 |
| `HM2_NEUTRAL2` | `pq_etaaware` | `[0.85,0.98] x [0.80,0.92]` | 14 |
| `HM2_NEUTRAL3` | `pq_etaaware` | `[0.85,0.98] x [0.92,0.98]` | 10 |
| `ETAEDGE_HM2B` | `pQscaled` | `[0.92,0.98] x [0.02,0.06]` | 10 |

## 6. Attribution des trois représentations modales

### 6.1 Attribution exécutée

**FAIT VÉRIFIÉ.** Chaque chart a exactement une famille inscrite dans sa configuration et dans `ATLAS.json` :

- 24 `pq_etaaware` : représentation pression–gradient enrichie en coordonnées subsoniques ;
- 17 `pQscaled` : représentation pression–gradient mise à l’échelle par le nombre d’onde ;
- 9 `pq_legacy` : représentation pression–gradient standard.

La release C50/N720 n’exécute pas un algorithme de sélection de famille. Elle charge la famille déjà affectée à chaque configuration (`train_stage.py`, lignes 16–24 et 69–73). L’attribution est donc un paramètre figé du chart, non une décision prise pendant l’entraînement.

### 6.2 Définitions physiques et numériques prouvées

**FAIT VÉRIFIÉ — `pq_legacy`.** Le réseau reçoit les coordonnées normalisées `y/ymax`, `alpha`, `M` et des caractéristiques de Fourier en `y/ymax`, puis prédit les champs complexes `(p,q)`, où `q=p_y`. Il emploie directement les résidus du système pression–gradient du premier ordre.

**FAIT VÉRIFIÉ — `pq_etaaware`.** Le réseau prédit les mêmes champs physiques `(p,q)` et emploie le même système de résidus, mais son encodage ajoute `eta`, la coupure subsonique `sqrt(1-M^2)`, `tanh(alpha y)` et `tanh(sqrt(1-M^2)y)`. Le code indique explicitement que ces dernières coordonnées aident à distinguer les modes larges et compacts (`source/runtime/eta.py`, lignes 11–20 et 74–97).

**FAIT VÉRIFIÉ — `pQscaled`.** Le second champ appris est `Q=q/alpha`; le champ physique est reconstruit par `q=alpha Q`. Les résidus et les conditions sortantes sont réécrits de façon cohérente sous cette mise à l’échelle (`source/runtime/scaled.py`, lignes 11–29 et 51–72). Le docstring qualifie explicitement cette variante de formulation « low-alpha scaled ».

### 6.3 Motivation : documenté versus interprété

**Motivation documentée dans le code.** `pq_etaaware` encode la géométrie subsonique et des coordonnées de forme ; `pQscaled` retire un facteur `alpha` en apprenant `Q=q/alpha`. Ces transformations sont exactes et modifient le conditionnement numérique sans changer le champ physique reconstruit.

**Observation de configuration.** Les 24 `pq_etaaware` occupent principalement les bords de Mach pour les bandes `eta >= 0.12` ou `0.25`. Quinze des 17 `pQscaled` couvrent les très faibles bandes de `eta` ; les deux exceptions sont `N3_LOW` et `N3_HIGH`, à `eta in [0.92,0.98]`. Les 9 `pq_legacy` couvrent le cœur en Mach intermédiaire et `eta >= 0.25`.

**INTERPRÉTATION, pas fait historique certifié.** Il est physiquement et numériquement cohérent d’associer l’encodage enrichi aux régions où les échelles subsoniques et la compacité modale varient fortement, et la mise à l’échelle `Q=q/alpha` aux faibles nombres d’onde. Cependant, aucune note de décision contemporaine dans la release ne prouve que ces motivations ont été le critère causal de chaque affectation. Les deux N3 interdisent notamment de présenter « faible alpha » comme règle universelle de `pQscaled`.

**NOT VERIFIED.** L’historique exact ayant conduit à la famille de chacun des 50 charts, et une ablation contrôlée démontrant la supériorité de chaque famille sur sa région, ne sont pas disponibles dans la release canonique.

## 7. Géométrie et sens des panneaux de `p3_modal_formulations_article.pdf`

Le PDF a été rendu visuellement en lecture seule. Il contient une page vectorielle de `518.4 x 558 pt`. SHA256 : `aa664127d7e1a8acded5909b5025566d1457356a3214b15376af74501b0638e7`.

- **Panneau (a)** — contours non remplis des 50 domaines d’entraînement, superposés dans le plan physique `(M,alpha)` et colorés par famille. Les superpositions visibles sont des recouvrements de charts, pas des cellules de décision du routeur.
- **Panneau (b)** — les 24 domaines `pq_etaaware`, remplis en bleu translucide. Ils correspondent à la représentation pression–gradient enrichie en coordonnées subsoniques.
- **Panneau (c)** — les 17 domaines `pQscaled`, remplis en orange translucide. Ils correspondent à la représentation `(p,Q)` avec `Q=q/alpha`.
- **Panneau (d)** — les 9 domaines `pq_legacy`, remplis en violet translucide. Ils correspondent à la représentation standard `(p,q)`.
- **Axes** — abscisse `Mach number, M`, ordonnée `Wavenumber, alpha`. La transformation des rectangles est exacte, sans interpolation de données scientifiques.
- **Courbe noire discontinue** — frontière neutre analytique `alpha=sqrt(1-M^2)`, équivalente à `eta=1`. Les charts s’arrêtent à `eta=0.98`, donc légèrement sous cette frontière.
- **Ce que la figure ne montre pas** — ni les 720 ancres, ni les 864 affectations, ni les cellules exclusives du routeur, ni une mesure de performance ou de continuité entre experts.

### Légende scientifique proposée

> **Modal representations used in the canonical C50/N720 subsonic atlas.** The 50 training charts are closed rectangles in `(M,eta)`, where `eta=alpha/sqrt(1-M^2)`, and therefore have curved constant-`eta` boundaries in the physical `(M,alpha)` plane. Panel (a) overlays the boundaries of all chart domains, coloured by modal representation. Panels (b–d) show separately the 24 subsonic-coordinate-enriched pressure–gradient charts, the 17 wavenumber-scaled pressure–gradient charts, and the 9 standard pressure–gradient charts. The enriched and standard formulations predict the complex physical fields `(p,q)`, whereas the scaled formulation predicts `(p,Q)` with `Q=q/alpha` and reconstructs `q=alpha Q`. The black dashed curve is the analytical neutral boundary `alpha=sqrt(1-M^2)`. The displayed regions are overlapping training domains, not exclusive routing cells.

## 8. Routage final et continuité entre experts

### 8.1 Règle exacte de routage

**FAIT VÉRIFIÉ.** Pour une requête `(M,eta)`, le routeur :

1. conserve tous les charts qui contiennent le point après élargissement de chaque borne de `5e-10` ;
2. calcule l’aire du rectangle dans `(M,eta)` ;
3. calcule la distance quadratique au centre, normalisée séparément par les demi-largeurs en `M` et `eta` ;
4. choisit le minimum lexicographique selon `(aire, distance normalisée, chart_id)`.

Ainsi, dans un recouvrement, le plus petit rectangle est prioritaire ; à aire égale, le chart dont le centre normalisé est le plus proche gagne ; une égalité restante est résolue par l’identifiant du chart. Un point non couvert provoque un arrêt explicite. La règle inscrite dans l’`ATLAS.json` correspond exactement à `scripts/evaluation_core.py`, lignes 4–12.

### 8.2 Continuité

**FAIT VÉRIFIÉ.** Le routeur retourne un seul expert. Il ne moyenne pas, ne mélange pas et ne pondère pas plusieurs experts dans les recouvrements.

**FAIT VÉRIFIÉ.** La loss exécutée de chaque expert combine ses propres résidus physiques, sa parité, ses pertes modales locales `L_p` et `L_q`, puis `L_ci` au stade JOINT (`train_stage.py`, lignes 103–125). L’audit textuel des configurations et du code runtime ne trouve aucun terme de couture, d’égalité inter-experts, de partition de l’unité, de pénalité d’interface ou de continuité sur les recouvrements.

Conclusion admissible : chaque réseau définit une fonction continue à l’intérieur de son chart et le routage est déterministe.  
Conclusion non admissible : l’atlas impose une continuité globale exacte aux frontières. La continuité empirique ou l’amplitude d’éventuels sauts n’a pas été évaluée dans cet audit.

## 9. Texte de méthode directement exploitable

> The canonical subsonic atlas comprises 50 overlapping rectangular charts in `(M,eta)`, with `eta=alpha/sqrt(1-M^2)`. We used 720 fixed classical training coordinates, shared by the spectral and complex-modal supervision. The coordinate design combined 320 globally space-filling scrambled Sobol points with eight additional scrambled Sobol points seeded in each chart; the latter equal quotas increased the sampling density of small specialist charts. A global minimum separation of 0.0015 was imposed in `(M,eta)`. The sealed test coordinates were generated only after the training set had been frozen and were constrained to remain disjoint from it.
>
> Every training anchor was assigned to all closed chart rectangles containing its coordinates. Overlaps therefore produced 864 local training uses from the 720 unique anchors, with 10–52 anchors per expert. At inference, all charts containing a query within a tolerance of `5e-10` were ranked by increasing rectangle area, then by the normalized squared distance to the chart centre, and finally by chart identifier. The selected expert alone supplied the prediction; no explicit cross-chart continuity or blending constraint was imposed.

Réserve obligatoire après ce texte : la release prouve les rectangles finaux mais pas la règle historique qui les a initialement créés.

## 10. Contrôles réalisés pendant cet audit

- lecture et hachage de l’`ATLAS.json` final ;
- contrôle des 50 SHA256 de configurations, identités, familles et domaines ;
- agrégation en lecture seule des 50 listes `classically_supervised_ids` des reçus JOINT ;
- vérification de l’union exacte des 720 IDs et des 864 usages ;
- recomptage 24/17/9 des familles ;
- lecture des règles du générateur Sobol et de disjonction TEST ;
- lecture de l’implémentation du routeur et recherche de toute contrainte inter-experts ;
- rendu visuel du PDF article et vérification du contenu des quatre panneaux ;
- aucune utilisation d’un protocole C50/N340 pour déduire C50/N720 ;
- aucune modification de résultat, modèle ou figure.

## 11. Décision

Blocages restants uniquement :

1. la règle historique de création des 50 rectangles — algorithmique, manuelle ou hybride — n’est pas reconstruite par la release canonique ;
2. la justification causale chart par chart de l’attribution des trois formulations n’est pas documentée par une note de décision ou une ablation contrôlée.

**NOT READY**

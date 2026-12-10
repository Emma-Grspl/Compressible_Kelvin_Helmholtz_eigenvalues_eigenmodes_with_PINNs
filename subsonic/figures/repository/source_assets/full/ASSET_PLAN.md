# Plan exhaustif des assets scientifiques et éditoriaux

## Portée et règles

Ce plan couvre P0 à P4, l'article, les suppléments et les supports de communication. Il a été établi à partir du dépôt réorganisé, des résultats figés et de l'article antérieur `Learning_compressible_Kelvin__Helmholtz_eigenvalues_and_eigenmodes_with_physics_informed_neural_networks__Part_I__Subsonic_spectral_branches.pdf` (82 pages).

Règles de production :

- aucune nouvelle campagne d'entraînement, de solveur classique, de GEP ou d'évaluation complète ;
- aucune interpolation visuelle présentée comme une donnée ;
- PDF et SVG vectoriels pour l'article, PNG haute résolution pour la vérification et la communication ;
- valeurs, seuils, classifications et conventions de phase issus exclusivement des protocoles figés ;
- provenance de chaque asset consignée dans `ASSET_CATALOG.csv` et, pour les sorties générées, dans `audit_exports/GENERATED_CORE_ASSET_MANIFEST.csv`.

## Audit de l'article antérieur

L'article antérieur contient 56 assets distincts : 18 figures et 38 tables. Sa structure visuelle fournit la colonne vertébrale suivante :

- Figures principales 1–2 : paysage spectral classique et mode représentatif ;
- Figure 3 : architecture/réseau et protocole ;
- Figures 4–8 : atlas, branche fixe, précision spectrale, interfaces et cartes d'erreur ;
- Figure 9 : comparaison modale ;
- Figure 10 : coupes près de la neutralité ;
- Supplément S1 : références classiques, comparaison historique et convergence ;
- S2 : sensibilité aux seeds, matching indépendant, pénalité et interpolation ;
- S3 : ancres, catalogue des charts, architectures, optimisation et jeux d'évaluation ;
- S4 : convergence GEP ;
- S5 : budgets d'ancres, répétabilité, sélection, cartes d'erreur et continuité ;
- S6–S8 : erreurs modales, résidus physiques et cas proches de la neutralité ;
- S9 : charge d'entraînement et temps CPU.

La nouvelle liste conserve ces fonctions scientifiques, mais les adapte à la structure P0–P4 et au jeu scellé P3 actuel. Les éléments GEP historiques sans équivalent dans la campagne actuelle ne sont pas recréés artificiellement.

### Inventaire exhaustif des 56 assets antérieurs

Figures (18) :

- Figure 1 — taux de croissance classiques ;
- Figure 2 — mode propre subsonique représentatif ;
- Figure 3 — architecture et flux d'entraînement ;
- Figure 4 — 49 régions locales recouvrantes ;
- Figure 5 — identification de branche à `M=0.5` ;
- Figure 6 — précision spectrale selon le budget d'ancres ;
- Figure 7 — discontinuités aux 473 interfaces ;
- Figure 8 — erreurs pointwise joint versus anchors-only ;
- Figure 9 — modes neural/GEP versus référence classique ;
- Figure 10 — coupes near-neutral à haut Mach ;
- Figures S1.1–S1.3 — mode classique, comparaison Blumen et convergence classique ;
- Figure S3.1 — ancres classiques de l'atlas ;
- Figure S4.1 — convergence GEP ;
- Figure S5.1 — carte d'erreur spectrale régularisée ;
- Figure S6.1 — ECDF des erreurs modales ;
- Figure S8.1 — erreur GEP versus distance à la neutralité.

Tables (38) :

- Table 1 — erreurs modales sur 20 points représentatifs ;
- Tables S1.1–S1.2 — sensibilité spectrale et modale des références classiques ;
- Tables S2.1–S2.4 — seeds, matching Riccati, pénalité de monotonie et interpolation PCHIP ;
- Tables S3.1–S3.3 — catalogues des trois familles de charts ;
- Tables S3.4–S3.6 — architectures, optimisation/échantillonnage et poids de loss ;
- Tables S3.7–S3.8 — répétabilité inter-seeds et jeux de sélection/évaluation ;
- Tables S4.1–S4.2 — discrétisation et étude de résolution GEP ;
- Tables S5.1–S5.3 — budgets d'ancres, erreurs régularisées et répétabilité de pipeline ;
- Tables S5.4–S5.6 — cas near-neutral difficiles, coupe `M=0.98` et interpolation IDW ;
- Tables S5.7–S5.9 — joint versus anchors-only, comparaison régionale et intervalles de confiance ;
- Tables S5.10–S5.13 — règles de sélection, TEST 1000, accord inter-charts et interfaces ;
- Table S6.1 — erreurs modales sur le TEST représentatif ;
- Tables S7.1–S7.4 — résidus Sobol, ODE active, résidus par chart et erreurs de contrainte ;
- Table S8.1 — plus grands écarts near-neutral ;
- Tables S9.1–S9.2 — charge d'entraînement et temps CPU.

## Figures principales proposées

1. **Géométrie et domaine subsonique** — couche de cisaillement, variables, domaine `(M, alpha, eta)` et frontière neutre. Statut : `READY`, notation finale à valider.
2. **P0 : paysage spectral classique** — deux panneaux `c_i` et `omega_i` sur les 2 000 points TEST. Statut : `GENERATED`.
3. **P0 : mode propre classique** — parties réelle et imaginaire de `p`, `rho`, `u`, `v`. Statut : `GENERATED`.
4. **P1/P2/P3 : schémas d'entraînement PINN** — entrées, pertes, ancres, familles d'experts, routage et checkpoints joints. Statut : `GENERATED` et obligatoire.
5. **P1 : sensibilité des cinq seeds et mode canari** — stabilité spectrale et forme modale. Statut : `READY`.
6. **P2 : branches spectrales physics-only et hybride** — cinq seeds, référence classique et quatre ancres. Statut : `GENERATED`.
7. **P3 : atlas C50/N720 et erreurs TEST** — 50 charts, 720 ancres, heatmaps d'erreurs, 16 échecs conjoints. Statut : `GENERATED`.
8. **P3 : modes des trois familles** — inférences CPU réelles pour `pQscaled`, `pq_etaaware` et `pq_legacy`, comparées aux références scellées. Statut : `GENERATED`.
9. **P3 : routage déterministe et résultat global** — point vers chart/expert, définition explicite du succès `1 984/2 000`. Statut : `READY`.
10. **P4 : comparaison des méthodes** — taux de succès, ECDF spectrale et effet budget/seed sur 42 000 évaluations. Statut : `GENERATED`.
11. **P4 : effet du rescoring** — transitions originales vers classifications rescored pour les 834 points concernés. Statut : `READY`.

## Figures supplémentaires proposées

### P0 — socle classique

- cartes d'erreur de raffinement `c_i`, pression et vitesse transverse — `GENERATED` ;
- ECDF des estimations d'erreur R0/R1/R2 — `READY` ;
- continuité locale et distributions de sauts entre voisins — `READY` ;
- galerie de modes à bas, moyen et haut Mach — `READY` ;
- comparaison Blumen — `BLOCKED`, source numérisée absente.

### P1 — point spectral physics-only

- erreur spectrale par seed — `READY` ;
- erreurs modales indépendantes par champ — `READY` ;
- résidus ODE, bords et normalisation — `NEEDS_REVIEW`, colonnes exactes à confirmer ;
- historiques d'optimisation disponibles — `NEEDS_REVIEW`.

### P2 — branche à Mach fixé

- heatmaps seed × alpha des erreurs spectrales et modales — `GENERATED` ;
- bandes inter-seeds — `READY` ;
- ECDF physics-only versus hybride — `READY` ;
- erreur versus distance aux quatre ancres — `READY` ;
- profils modaux représentatifs — `READY` ;
- historiques d'optimisation — `NEEDS_REVIEW`.

### P3 — atlas 50 experts

- ECDF d'erreurs par famille — `READY` ;
- table et carte des 16 échecs conjoints — `READY` ;
- ablation N680/N720/N800 — `READY` ;
- reproductibilité inter-seeds — `READY` ;
- continuité aux interfaces — `NEEDS_REVIEW`, export C50 exact à localiser ;
- coupes près de la neutralité sur points existants — `READY` ;
- diagnostics d'entraînement primary/prefit/joint — `NEEDS_REVIEW` ;
- résidus physiques indépendants — `NEEDS_REVIEW`.

### P4 — incertitude et méthodes

- heatmaps d'erreur pointwise par méthode — `READY` ;
- différences appariées direct/seeded — `READY` ;
- effet budget/seed sur les 21 configurations — `READY` ;
- robustesse des classifications originales/rescored — `READY` ;
- coût versus précision — `BLOCKED`, chronométrages homogènes manquants.

## Tables proposées

- qualité et cardinalité des références P0 ;
- synthèse des 15 checkpoints P1/P2 — `GENERATED` pour les agrégats best ;
- catalogue détaillé des 50 experts P3 ;
- synthèse TEST P3 et liste des 16 échecs — synthèse `GENERATED`, détail `READY` ;
- succès P4 par méthode — `GENERATED` ;
- transitions de classification et configurations P4 — `READY`.

## Assets de communication

- pipeline visuel P0→P4 — `GENERATED` ;
- atlas P3 expliqué, carte résultat `1 984/2 000`, bannière article et vignettes — `READY` ;
- ces assets seront dérivés des figures scientifiques validées, sans changer les données ni simplifier les définitions de succès.

## Sorties déjà produites

Les neuf familles de figures suivantes existent en PDF/SVG/PNG, sauf le workflow showcase en SVG/PNG :

- `figures/main/training_schematics_p1_p2_p3` ;
- `figures/main/p0_classical_spectral_landscape` ;
- `figures/main/p0_classical_mode_T2000_0000` ;
- `figures/supplementary/p0_refinement_error_maps` ;
- `figures/main/p2_best_spectral_branches` ;
- `figures/supplementary/p2_best_error_heatmaps` ;
- `figures/main/p3_atlas_coverage_and_test_errors` ;
- `figures/main/p3_three_family_mode_comparisons` ;
- `figures/main/p4_method_success_and_spectral_error` ;
- `assets/showcase/summary_diagrams/p0_p4_workflow`.

Tables produites : `p12_best_checkpoint_summary`, `p3_sealed_test_summary`, `p4_method_success_summary`.

## Ordre de finalisation recommandé

1. Valider éditorialement les neuf figures déjà produites et figer la notation de la figure de géométrie.
2. Compléter P1 et les profils P2, qui ferment le récit scientifique principal.
3. Produire les ECDF, ablations, coupes near-neutral et tables longues pour le supplément.
4. Résoudre les exports `NEEDS_REVIEW` sans relancer les campagnes.
5. Dériver bannière, vignettes et cartes de résultat des figures acceptées.

Le détail ligne par ligne, les sources exactes, méthodes, limitations et correspondances avec l'ancien article se trouvent dans `ASSET_CATALOG.csv`.
# Finalisation 2026-11-23

L'audit visuel préalable a classé les dix familles existantes `NEEDS_STYLE_REVISION` et aucune `NEEDS_SCIENTIFIC_REVISION`. Les révisions sont limitées à la langue anglaise, aux tailles de police, aux légendes et au code couleur obligatoire (classical black, PINN pink, random shooting blue, PINN-seeded shooting green). Les sources et valeurs scientifiques sont inchangées.

La finalisation ajoute 16 familles scientifiques PDF/SVG/PNG, dont quatre assets P1, ainsi que cinq tableaux CSV/LaTeX. Les profils P1 et P2 issus de la reconstruction historique V2 restent `NEEDS_REVIEW`, car le source normalisé historique et les tableaux de profils alignés ne sont pas archivés localement. Aucun profil de substitution n'a été fabriqué.

Les deux blocages sont maintenus après recherche : aucune donnée source Blumen numérisée n'est disponible ; le tableau P4 de timing mélange PINN direct GPU, génération de seed GPU et shooting CPU, sans protocole homogène de bout en bout pour les trois méthodes.

Les assets showcase sont générés après validation scientifique : bannière, explicateur de routage P3, résumé chiffré, aperçu README et six miniatures. Le catalogue final contient 50 identifiants stables : 37 `GENERATED`, 5 `READY`, 6 `NEEDS_REVIEW` et 2 `BLOCKED`.

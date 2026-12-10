# Validation des assets scientifiques

Statut : **PASS**

## Livrables

- Catalogue : 48 assets (13 générés, 28 prêts, 5 à revoir, 2 bloqués).
- Manifeste : 34 fichiers générés, tous contrôlés par SHA256.
- Rendus : 9 PDF d'une page, 10 SVG XML valides, 10 PNG lisibles.
- Inspection visuelle : contact sheets PNG et PDF vérifiées manuellement ; aucun rognage ou panneau manquant observé.

## Contrôles scientifiques

- P0 : 720 TRAIN et 2000 TEST.
- P1/P2 : 5 + 10 checkpoints.
- P3 : 50 experts, 1984/2000 réussites conjointes.
- P4 : 42000 évaluations, 834 promotions après rescoring, 21 configurations.
- Non-régression figée : 25561/25561 SHA256 conformes.
- Canaris : PASS pour P1 physics-only, P2 physics-only/hybride et trois familles P3.

## Limites explicites

- Aucun résultat scientifique n'a été régénéré ; les figures ne font que lire les exports figés.
- Les cartes P3 utilisent des bins fixes sans interpolation ; les bins vides restent vides.
- La figure de modes P3 exécute trois canaris CPU, pas les 2 000 inférences.
- Deux assets restent bloqués : comparaison Blumen (source numérisée absente) et coût/précision P4 (timings homogènes absents).

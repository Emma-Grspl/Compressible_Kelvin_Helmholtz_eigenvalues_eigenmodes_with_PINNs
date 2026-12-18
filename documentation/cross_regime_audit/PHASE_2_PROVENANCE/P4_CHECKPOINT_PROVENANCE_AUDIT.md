# Audit de provenance des 450 checkpoints P4

**Date :** 2026-12-12  
**Méthode :** inspection des fichiers, tailles, SHA-256, configurations et reçus. Aucun chargement PyTorch, aucune inférence et aucun entraînement.

## Verdict

Les neuf atlas P4 sont désormais **reproductibles au niveau des poids et configurations sélectionnés** : 450/450 `model_state.pt` sont présents et vérifiés. Les 50 poids N720/seed1234 restent dans l'emplacement canonique du dépôt ; les 400 variants sont conservés dans l'archive de provenance restaurée, sans duplication silencieuse dans l'arbre des modèles canoniques.

## 1. Correspondance des neuf configurations

| Configuration P4 | Release source sélectionnée | Campagne | Checkpoints | Statut |
|---|---|---|---:|---|
| N680 / 1234 | `C50_N720_ANCHOR_THRESHOLD_ABLATION_V2_20261106/N680` | `C50_N680_ANCHOR_THRESHOLD_V2` | 50 | archive, hashes vérifiés |
| N720 / 1234 | `C50_N720_BASELINE_FULL_MODAL_RELEASE_v1` | `C50_N720_SPECTRAL_MODAL_FULL_01` | 50 | canonique, hashes vérifiés |
| N800 / 1234 | `C50_N720_ANCHOR_BUDGET_ABLATION_V1/N800` | `C50_N800_ANCHOR_BUDGET_V1` | 50 | archive, hashes vérifiés |
| N680 / 2345 | `C50_N680_N720_N800_SEED_REPRO_V1_20261107/N680/seed_2345` | `C50_N680_SEED2345_REPRO_V1` | 50 | archive, hashes vérifiés |
| N680 / 3456 | même release, `N680/seed_3456` | `C50_N680_SEED3456_REPRO_V1` | 50 | archive, hashes vérifiés |
| N720 / 2345 | même release, `N720/seed_2345` | `C50_N720_SEED2345_REPRO_V1` | 50 | archive, hashes vérifiés |
| N720 / 3456 | même release, `N720/seed_3456` | `C50_N720_SEED3456_REPRO_V1` | 50 | archive, hashes vérifiés |
| N800 / 2345 | même release, `N800/seed_2345` | `C50_N800_SEED2345_REPRO_V1` | 50 | archive, hashes vérifiés |
| N800 / 3456 | même release, `N800/seed_3456` | `C50_N800_SEED3456_REPRO_V1` | 50 | archive, hashes vérifiés |

Cette sélection est celle de `subsonic/experiments/results/p4/KH_SUB_P4_HARMONIZED_20261212_V1/KH_SUB_P4_INFERENCE_REPRISE_V4/direct_common_actual_loader.py`, SHA `730676fd22b74a20268c0584057da274cd4d4883772ed10be190d3b206982766`, lignes 46–70. Le loader exige exactement 50 checkpoints par configuration et charge `model_state.pt` sans substituer `model_terminal.pt` ou un autre poids, lignes 111–125.

## 2. Contrôles effectués

### Variants restaurés — 400 fichiers

Source : `subsonic/provenance/KH_SUB_P4_PROVENANCE_20261212_V1/extracted/`.

- `ORIGINAL_FILES.json`, SHA `c79600230b34c34846b72e798753f120cc7e41807876ac83c27aeb59c780f63e`, décrit 400 poids, leurs tailles et SHA ;
- les 400 chemins existent ;
- 400/400 tailles concordent ;
- 400/400 SHA concordent ;
- les 400 reçus archivés `joint/COMPLETE.json` sont byte-identiques aux reçus déjà migrés sous `subsonic/experiments/results/p3/atlas_campaign_snapshots/releases/` ;
- les 400 configurations choisies sous `configs/experts/{chart}.json` ont le SHA `config_sha256` du reçu ;
- zéro divergence.

### Atlas canonique N720/1234 — 50 fichiers

Les poids sous `subsonic/atlas/models/p3_atlas/checkpoints/{chart}/joint/model_state.pt` correspondent aux 50 `checkpoint_sha256` de `C50_N720_BASELINE_FULL_MODAL_RELEASE_v1`. Ils sont également présents comme objets LFS locaux. Résultat : 50/50 hashes vérifiés.

### Matrice exhaustive

`documentation/cross_regime_audit/MISSING_CANONICAL_CHECKPOINTS.csv`, SHA `c17574d4dddaead08b8884689c7a5352d79f3b67794372d95ac4cbf32bd8a32f`, contient les 450 lignes avec : budget, seed, chart, SHA du poids, SHA de configuration, reçu, chemin local vérifié et statut. Malgré son nom historique d'inventaire de récupération, il indique maintenant :

- `PRESENT_HASH_VERIFIED_CANONICAL` : 50 ;
- `PRESENT_HASH_VERIFIED_PROVENANCE_ARCHIVE` : 400 ;
- `recovery_required=FALSE` : 450.

## 3. Charts, résultats P4 et routage

Chaque configuration contient les mêmes 50 identifiants de charts attendus. Les neuf produits P4 contiennent chacun 2 000 IDs TEST uniques. Le routeur historique subsonique opère à partir de la géométrie des charts ; le loader final vérifie que l'atlas et le checkpoint appartiennent à la campagne attendue. Aucune correspondance n'est déduite uniquement du nom de fichier.

Les 800 fichiers de configuration trouvés dans l'archive variants incluent des copies de `version_history` en plus des 400 configs courantes. Ils ne constituent pas 800 candidats concurrents : seuls les chemins courants `configs/experts/{chart}.json`, dont le SHA est porté par le reçu, ont été retenus.

## 4. Incohérences de métadonnées

- Certaines métadonnées anciennes peuvent conserver une seed héritée de 1234 dans un manifeste de construction. L'identité opérationnelle est déterminée par le chemin de release, la configuration exécutée et les SHA des reçus, qui concordent pour les huit variants.
- Le TAR de provenance ne duplique volontairement pas les 50 poids N720/1234 ; son `README_ARCHIVE.txt` le déclare. Cette absence est intentionnelle et compensée par les fichiers canoniques vérifiés.
- Les profils directs des 18 000 inférences finales n'ont pas été persistés par `direct_common_actual_loader.py`; la restauration des poids permettrait un replay futur, mais n'est pas en elle-même un nouveau rescoring.

## Décisions

| Question | Décision |
|---|---|
| Identité des 450 poids | **VALIDÉ** |
| Identité des 450 configurations/reçus | **VALIDÉ** |
| Correspondance 9×50 | **VALIDÉ** |
| Checkpoints réellement manquants | **AUCUN** |
| Rejeu immédiat sans reconstruire l'environnement Python | **VALIDÉ AVEC RÉSERVES** |
| Besoin de réentraînement | **NON** |

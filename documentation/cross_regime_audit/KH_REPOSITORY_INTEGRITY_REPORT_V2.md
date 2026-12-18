# Rapport d'intégrité du dépôt — V2

**Date :** 2026-12-12  
**Racine :** `/Users/emma.grospellier/Documents/ARTICLE_KH`

## Verdict

Les preuves nécessaires à l'audit corrigé sont présentes. Les résultats scientifiques historiques sont intacts. Les sources C1 et les 400 checkpoints variants restaurés passent leurs contrôles SHA. Aucun fichier des deux dépôts sources n'a été modifié.

## 1. Release nearest-anchor

| Objet | Lignes/objets | SHA-256 | Contrôle |
|---|---:|---|---|
| `POINTWISE_REFERENCE_2000.csv` | 2 000 | `56861d36035bcdb2da7721d91b85be3d133961d57185cb1fb0812eb356b1fbb1` | comptes 1880/1991/1879 |
| `POINTWISE_SEED_2345_2000.csv` | 2 000 | `70f6de7db829f3b664f5531f297df0c84c69d5ec4430e2bbdf9d9da313adc1db` | 1841/1991/1837 |
| `POINTWISE_SEED_3456_2000.csv` | 2 000 | `742e7ffc143b00c947fda3a9ed3a8a78ecb465b6555ab0f36a76fccee8913761` | 1890/1991/1886 |
| `ROUTING_2000.csv` | 2 000 | `58db8dd9bb2b30e99a5eafe5eae0b3a47122a4b4c8d9fa3fc3a23d70626d009d` | 0 divergence recomposée |
| nearest shooting `ALL_POINTWISE.csv` | 12 000 | `e92b80bc2ff3454d76703426ecbcf14151299fa1829e4416790b0b52b3aea59d` | 5847 seeded, 3079 random |

## 2. Archive C1 restaurée

- TAR SHA `b30841cb6a9549502c58192366b32837f0b9a85f00da2b5354644eb040f8a874` ;
- `ORIGINAL_FILES.json` SHA `c79600230b34c34846b72e798753f120cc7e41807876ac83c27aeb59c780f63e` ;
- `CHECKSUMS.sha256` SHA `37d03a77594b3691e7b77ecc5105b077ea5f6ffebe6d0f9d815feac29008734c` ;
- neuf sources/plans : tous `OK` ;
- cinq sources demandées : SHA identiques au preflight ;
- 400 checkpoints : 400 présents, 400 tailles conformes, 400 SHA conformes ;
- 400 reçus : byte-identiques aux snapshots migrés ;
- 400 configs courantes : SHA conformes aux reçus.

Le cœur Riccati récupéré et `supersonic/benchmarks/shooting/PIPELINE/p1_riccati_physical_v1.py` partagent le SHA `655695d1fe44b2fd6092cc587371674a7fc9029751d94943135d93fcad8cf`.

## 3. Checkpoints P4

L'inventaire `MISSING_CANONICAL_CHECKPOINTS.csv`, SHA `c17574d4dddaead08b8884689c7a5352d79f3b67794372d95ac4cbf32bd8a32f`, contient 450 lignes : 50 `PRESENT_HASH_VERIFIED_CANONICAL`, 400 `PRESENT_HASH_VERIFIED_PROVENANCE_ARCHIVE`, zéro récupération requise.

`MISSING_RUNTIME_FILES.csv`, SHA `bc01773cc47b7da626eb1c7d507acfb17436ac06d8f5c7e6e7e7900734f5ddb8`, conserve les chemins Jean Zay originaux et indique désormais les cinq récupérations vérifiées.

## 4. Scorabilité

- `COMMON_MODE_METRICS_24000.csv` : SHA `83a38c1bad505d62c1ec576f8bc8554d6197f0ed626afd45999845c7763d98c7` ;
- `UNSCORABLE_MODES.csv` : SHA `eccff1e8bd715440176eb3c68b486fb549b70fe26101db9c13c4db501aa16d4c` ;
- `DERIVED_FULLGRID_SCORING_10257.csv` : SHA `b639b9bf1dbb455b3a13d2ed9834555636ff2dba7f4ab42ae7e23ef59fb92e38` ;
- 10 257 lignes rescored, zéro changement.

## 5. Post-traitement random V2

| Fichier | Lignes | SHA-256 |
|---|---:|---|
| `NUMERIC_STOP_POINTWISE_12000.csv` | 12 000 | `0a05b7d1e82404c2f6f249002890b2e1c7d639d46d38564efe841e906252e5b3` |
| `NUMERIC_STOP_SUMMARY_6_PERMUTATIONS.csv` | 6 | `f0cb3fafc0c6fb7d1f93f316937ab52cd3ee154ad898e79e1d5e4cb1b6451121` |
| `MANIFEST.json` | 1 | `6930aa00497b80794434e21c77be263a186bc2d7a24b1248ff415a0e885cfa23` |

Le générateur lit uniquement les sorties archivées. Il ne lance pas de solveur.

## 6. Limites d'intégrité versus autonomie

- Les profils bruts de tous les 22 581 shootings ne sont pas empaquetés localement, bien qu'ils aient été accessibles et rehashés au closeout.
- Les 18 000 profils directs rescored n'ont pas été persistés.
- Les imports historiques du code C1 demandent un assemblage documenté avec les helpers exacts présents côté supersonique.
- Aucun lock logiciel exhaustif de l'environnement Jean Zay n'est restauré.

Ces limites empêchent un replay « clone et exécute » intégral, mais n'affectent pas l'identité des résultats pointwise et des preuves auditées.

## Fichiers ajoutés par l'audit

Seuls des rapports, inventaires et un post-traitement statistique dérivé ont été ajoutés sous `documentation/cross_regime_audit/`. Aucune release, référence, checkpoint ou donnée TEST n'a été modifiée.

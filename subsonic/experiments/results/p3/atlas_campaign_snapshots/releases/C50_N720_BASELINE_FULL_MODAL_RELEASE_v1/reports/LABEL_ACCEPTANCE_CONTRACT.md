# Adaptation des références : schéma réel et acceptation distincte

## Source vérifiée

Le code retrouvé est `C50_N720_classical_reference_runner_v1.py`, extrait comme texte inerte de `Downloads/C50_N720_FREEZE_CLASSICAL_TOOLS_v1.zip`. Ses empreintes sont dans `provenance/producer/SOURCE.json`. Il n’est jamais importé par les programmes d’entraînement. Sa fonction globale `get_inputs` ouvre les deux jeux : c’est précisément pourquoi elle n’est pas réutilisée dans le loader TRAIN.

Les sorties réelles du producteur et les cinq pilotes n’ont pas été trouvés localement. La correspondance du code retrouvé avec la révision réellement exécutée sur Jean Zay reste à confirmer. Le schéma vérifié dans ce code correspond aux clés indiquées dans la demande.

## Transformation déterministe

| Producteur | Schéma adapté | Règle |
| --- | --- | --- |
| point_id | anchor_id pour TRAIN; test_id pour le programme final séparé | Même chaîne, aucune renumérotation |
| Mach, eta, alpha | Mêmes valeurs | Égalité numérique exacte avec le CSV gelé; sinon rejet, aucune correction |
| ci_modal_solver | ci | Même valeur, associée au mode enregistré |
| ci_robust_shooting, ci_solver_difference | Champs conservés | Aucun remplacement de ci par le second solveur |
| status | status et original_status | Texte conservé, aucune promotion |
| mode_npz_sha256 | Provenance source | Contrôlé avant conversion |
| y,p,q,rho,u,v du NPZ | Six tableaux identiques + métadonnées ID/coordonnées/ci | Dtype, forme et octets numériques contrôlés après écriture |

Le producteur calcule déjà `q=-i alpha (tanh(y)-i ci_modal_solver) v`. L’adaptateur reprend q tel quel; il ne résout aucune équation, ne calcule aucune nouvelle trajectoire et n’interpole aucun champ. Le choix de ci_modal_solver est une correspondance de schéma cohérente avec l’eigenpair enregistré, pas une décision affirmant qu’il est plus juste que ci_robust_shooting.

Le JSON source complet est conservé dans les métadonnées adaptées, augmenté des champs nécessaires au lecteur et des hashes de provenance. La sérialisation NPZ est déterministe. La conversion refuse les IDs inattendus, doublons, noms/index incompatibles avec le producteur, hashes erronés, coordonnées modifiées, incohérences de métadonnées et tableaux invalides. Un point `FAILED_NO_LABEL` demeure dans l’inventaire des échecs, sans pseudo-label.

## Sorties provisoires, sans écrasement

Pour chaque snapshot neuf, l’adaptateur écrit :

- `PROVISIONAL_LABELS.json` : manifeste **non accepté**;
- `REFERENCE_INVENTORY.tsv` : état de chacun des 720 IDs attendus, y compris absences, erreurs et statut source;
- `ADAPTER_REPORT.json` : présents, convertis, manquants, erreurs, statuts, NPZ orphelins, décisions encore requises;
- `SOURCE_HASHES.json` et `labels/` : provenance et nouvelles copies.

Les fichiers originaux restent dans `TRAIN/classical/TRAIN_720/`. Les nouveaux fichiers sont sous la livraison v2, `adapted_references/TRAIN/<snapshot>/`. L’adaptateur refuse un snapshot existant. Un nouveau passage pendant ou après les calculs distants exige un autre nom; les snapshots anciens restent intacts.

L’option `--pilots` ne lit que `TRAIN/classical/PILOT_5_UNVALIDATED_v1/` et écrit sous `adapted_references/PILOTS/`. Ce scope est interdit à l’acceptation de production. Si les pilotes ne couvrent que cinq des 720 IDs, les autres restent manquants; aucun complément n’est calculé.

## Décision scientifique explicite

`PROVISIONAL_NUMERIC_AGREEMENT_MODAL_AUDIT_REQUIRED` et `REQUIRES_SPECTRAL_REVIEW` ne deviennent **jamais automatiquement** `SCIENTIFICALLY_ACCEPTED`, même avec 720 fichiers structurellement valides. Tous les statuts restent identiques dans les JSON adaptés.

Après audit scientifique externe, une décision explicite par ID peut être enregistrée par `record_reference_acceptance.py`. Le document de décisions doit identifier :

```json
{
  "provisional_manifest_sha256": "empreinte réelle du snapshot examiné",
  "decisions": [
    {
      "point_id": "ID exact",
      "decision": "SCIENTIFICALLY_ACCEPTED",
      "reviewer": "identité du responsable scientifique",
      "evidence": "rapport et contrôles scientifiques précis",
      "original_status": "statut réellement enregistré",
      "source_json_sha256": "empreinte du JSON producteur",
      "source_npz_sha256": "empreinte du NPZ producteur"
    }
  ]
}
```

Ce bloc décrit l’interface, pas une approbation fournie dans le paquet. Le programme exige la liste complète et exacte, les hashes concordants, des preuves et un responsable. Il refuse les snapshots incomplets ou pilotes. Il écrit exclusivement un nouveau `ACCEPTED_LABELS.json` avec les décisions attachées, sans modifier les fichiers adaptés, leurs statuts, le manifeste provisoire ou les originaux. Il n’existe pas d’option d’acceptation globale automatique.

Le préflight exige ensuite le hash épinglé de ce manifeste, le nom du snapshot TRAIN, la revue de release et 720 contrôles individuels réussis. Il recalcule aussi les hashes des originaux au chemin TRAIN fixe. La présence d’un manifeste provisoire, d’un succès numérique ou d’une déclaration d’audit générique ne suffit jamais.

# Validation locale de l'inférence P1/P2/P3

Statut global : **FAIL**

- Environnement CPU : **PASS** ; MPS : **NOT_TESTED**.
- Chargement strict : **PASS** — P1 5/5, P2 10/10, P3 50/50.
- Canaris : **PASS** — 3 P1/P2 et 3 P3 exécutés réellement.
- Non-régression SHA256 des fichiers figés : **NOT_TESTED** — 0/25561.
- Contrôles de cardinalité scientifiques : **PASS**.
- Portabilité des chemins : **PASS** — les chemins absolus historiques sont de la provenance, pas des dépendances d'exécution.
- Suites unitaires historiques : **FAIL** — diagnostic séparé, non utilisé comme seuil d'inférence portable ; détails dans `TEST_EXECUTION_REPORT.json`.

Commande reproductible :

```bash
MPLCONFIGDIR=/private/tmp/kh_mpl .venv/bin/python scripts/verify/validate_local_inference.py
```

Voir `CANARY_INFERENCE_REPORT.json` pour toutes les valeurs réellement obtenues et `CHECKPOINT_LOADABILITY.csv` pour l'inventaire modèle par modèle.

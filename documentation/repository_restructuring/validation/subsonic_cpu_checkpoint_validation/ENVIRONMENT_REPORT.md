# Rapport d'environnement local

Statut : **PASS**

- Python : `3.11.14` (`/Users/emma.grospellier/Documents/KH_ARTICLE_SUBSONIC/.venv/bin/python`), armature `arm64`.
- Environnement isolé `.venv` : `False`.
- PyTorch : `2.1.1` ; NumPy : `1.26.4` ; SciPy : `1.17.1` ; pandas : `3.0.6`.
- CPU : `PASS` (10 threads PyTorch).
- MPS : `NOT_TESTED` (construit=True, disponible=False).
- CUDA : `NOT_TESTED` (hors cible macOS).

PyTorch 2.1.1 correspond exactement au runtime P3 figé. NumPy reste en ABI 1.x mais la version locale 1.26.4 n'est pas la version historique 1.24.4. Les autres dépendances non épinglées ne sont pas présentées comme un lock historique.

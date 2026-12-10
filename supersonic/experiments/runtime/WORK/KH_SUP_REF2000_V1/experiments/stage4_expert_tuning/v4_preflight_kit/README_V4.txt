BLUMEN — V4 / PRE-FLIGHT SCIENTIFIQUE
===================================
État : PREPARATION UNIQUEMENT. Aucune continuation V4 n'est exécutée par ce kit.

Objectif
--------
Collecter les interfaces exactes de la continuation V1, de la réversibilité V2,
de la continuité modale V3 et leurs rapports, sans changer les originales.
Le solveur V4 pourra ensuite être dérivé de ces sources, dans un emplacement
nouveau et versionné, sans inventer les APIs P1/P3.

Contenu
-------
- blumen_v4_preflight.sh : collecte et archivage non destructifs sur Jean Zay.
- blumen_v4_contour_audit.py : audit indépendant des isolignes géométriques
  pour un futur CSV de continuation V4 (alpha, cr, ci[, M]).

Utilisation
-----------
1. Transférer ces deux scripts sur Jean Zay, dans un même dossier.
2. Sur Jean Zay, lancer :
     bash blumen_v4_preflight.sh
3. L'exécution imprime le chemin exact de l'archive V4_INPUTS_*.tar.gz.
4. Rapatrier cette archive sur le Mac et la joindre à la conversation.
   Ce paquet contient les scripts V1-V3, leurs interfaces, les rapports et SHA256.

IMPORTANT
---------
- Aucun sbatch n'est soumis.
- Aucune ancienne référence, ancienne expérience ou checkpoint n'est modifié.
- Aucun chiffre approximatif de la passation ne sert de graine numérique.
- Ne pas entraîner S4-A2 avant validation de branche.
- Le validateur des isolignes NE constitue PAS une certification de branche.
- Il refuse l'extrapolation : les points de comparaison doivent figurer
  explicitement au bon alpha dans le CSV. Tolérance spectrale absolue < 0,01.

Test du validateur (après obtention d'un CSV V4 contenant les alpha cibles) :
  python3 blumen_v4_contour_audit.py --csv resultats_v4.csv \
      --output verdict_contours_v4.json

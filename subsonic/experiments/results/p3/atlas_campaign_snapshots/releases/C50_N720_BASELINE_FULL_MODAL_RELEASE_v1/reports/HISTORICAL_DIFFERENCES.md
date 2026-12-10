# Différences historiques et décisions de la baseline v2

| Élément | Historique | Nouvelle baseline | Nature / preuve |
| --- | --- | --- | --- |
| Origine des poids | Champ primaire historique repris par 48; BASE repris par N3 | PRIMARY aléatoire, puis uniquement les poids de la même campagne | Changement explicitement demandé; hash et filiation vérifiés |
| Ancres | Grilles propres aux phases, 718 coordonnées finales distinctes sous label N340 | 720 TRAIN fixes, 864 occurrences locales avec recouvrements | Changement demandé; géométrie recalculée |
| Spectral primaire | CiGridIDW fixe; défauts eta/mach_scale=.25, power=4 | Même classe et constantes, labels N720 locaux uniquement | Aucune banque historique, aucun appel de solveur |
| Modes | 48 standards : physique seule, classiques pour diagnostic | Identique pour les 50; NPZ acceptés requis, diagnostics sur TRAIN | Aucun nouveau terme Gamma ni w_gamma |
| N3 final | Reprise champ+ci, champ figé, 1 000 epochs, w_ci=5, Gamma | Champ repris du nouveau PRIMARY, ci neuf, préfit 3 000, joint non figé, w_ci=1 000 | Normalisation demandée. Les 1 000 epochs ne sont pas transférées |
| N3 LR/seed communs | 0/5e−5, seed21234 au raffinement | 5e−5/2e−4, seed1234 du protocole standard | Valeurs communes aux 48, sourcées, explicitement appliquées à la demande |
| N3 capacités/physique/supports | Valeurs finales documentées | Conservées dans la méthode standard proposée | Transfert local documenté, non preuve d’un ancien primaire standard |
| N3 budgets PRIMARY et JOINT | Aucun budget standard propre aux deux sous-domaines retrouvé | 30 000 PRIMARY et 30 000 JOINT pour chacun | Décision nouvelle demandée, analogie NEUTRAL3_LOWM, même bande eta et n_train=8192; aucune certification historique propre aux N3 |
| Paramètres primaires non explicites | Défauts des vrais parsers connus; exécution exacte non prouvée | Défauts transcrits, provenance et gate d’acceptation du snapshot | Pas de valeur inventée; choix de baseline soumis à revue |
| Préfit séparé | Inclus dans le même main que joint | Étape distincte, état RNG sauvegardé/restauré avant joint | Reprise du dernier préfit, non de son minimum; conserve la succession numérique visée |
| Meilleur checkpoint | Loss observée avant update, poids sauvés après update | Conservé | Désynchronisation historique documentée, non corrigée silencieusement |
| Diagnostics classiques | Solveurs appelés aux grilles de diagnostic | Labels acceptés uniquement; aucun solveur dans runtime | Changement nécessaire au budget fermé N720; grilles historiques non générées |
| Évaluation | Solveur à la volée, anciens points | Références figées hors ancres, uniquement par programme final séparé | Aucun retour de TEST dans sélection; règles explicites figées |
| Optimisation | AdamW; defaults betas/eps implicites | Même appel, version PyTorch à épingler et auditer | Aucune valeur betas/eps devinée; états optimiseur conservés |
| Slurm | fdb@v100, gpu_p13, module pytorch-gpu/py3/2.1.1 dans launcher standard | Mêmes valeurs candidates, gate de vérification sur cible | Pas de prétention de disponibilité actuelle du compte/partition |

Les 3 familles sont conservées (pQscaled 17, pq_etaaware 24, pq_legacy 9). Les architectures/supports primaire et joint concordent pour les configurations générées. Les poids physiques, n_train/n_sym, budgets standards, LR et schedules restent propres aux phases et experts; la matrice les sépare. Le changement de coordonnées peut modifier les performances et le champ primaire; aucune identité de trajectoire avec N340 n’est annoncée.

Les fonctions runtime d’architecture, physique, IDW, échantillonnage, parité, CiAtlasNet et loss ci sont des segments textuels exacts des sources : `provenance/EXTRACTED_SYMBOLS.tsv`. Les boucles d’orchestration sont nouvelles pour les contrôles de données, le découpage des étapes, la filiation et l’interdiction d’écrasement. Elles restent à exécuter/tester avec PyTorch après revue; leur compilation ne démontre ni convergence ni équivalence tensorielle complète.

Cette baseline peut servir de protocole figé pour des ablations une fois les blocages levés. Aucun code d’ablation ni règle de fusion d’experts n’est implémenté ici.

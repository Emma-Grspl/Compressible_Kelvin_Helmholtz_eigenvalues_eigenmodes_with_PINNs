# T0 — Décision exécutive

## Statuts

| Axe | Statut | Motif |
|---|---|---|
| `HISTORICAL_TIMING_AUDIT` | **PASS** | sources, drivers, manifestes, périmètres, SHA et populations inventoriés |
| `DIRECT_INFERENCE_TIMING_COVERAGE` | **PARTIAL_ONLY** | supersonique final exact ; sous-sonique incompatible avec le contrat commun 241 points / 1 thread |
| `SPECTRAL_SHOOTING_TIMING_COVERAGE` | **REUSABLE_WITH_QUALIFICATION** | 18k hybrid + 6k random subsoniques et 12k supersoniques complets, mais matériel/périmètres non homogènes |
| `MODAL_RECONSTRUCTION_TIMING_COVERAGE` | **MISSING** | aucune durée modale subsonique persistée |
| `CROSS_REGIME_COMPARABILITY` | **INCOMPATIBLE** | grilles, threads, preuve CPU et composantes diffèrent |
| `T1_READINESS` | **READY_AFTER_READONLY_PREFLIGHT** | checkpoints et populations inventoriés ; même matériel et environnement restent à confirmer |
| `T2_READINESS` | **BLOCKED_BY_ROOT_METADATA_PREFLIGHT** | paquet autonome exhaustif des 22 581 racines subsoniques non démontré localement |
| `COMPUTATIONAL_BENCHMARK` | **NOT_CLOSED** | aucune comparaison homogène directe + shooting + modal disponible |

## Ce qui peut être affirmé

- Les timings supersoniques nearest-anchor sont component-wise, sur 241 points, un thread, avec Xeon Gold 6248 persisté.
- Les 18 000 timings spectraux PINN-seeded et 6 000 random subsoniques sont complets pour `solve_total_s` et les compteurs d'optimisation.
- Les 22 581 modes subsoniques sont scientifiquement certifiés, mais non chronométrés.
- Les 10 257 cas hors support historique ne sont pas des failures numériques.
- Le résidu de raccordement est le vecteur brut des écarts `kappa` et `q`; aucune normalisation par dénominateur n'est codée.

## Ce qui doit rester interdit dans l'article

- présenter les latences directes historiques sub/sup comme une comparaison équitable ;
- additionner une inférence PINN archivée si elle n'a pas été exécutée dans le pipeline chronométré ;
- traiter les zéros modaux no-root comme des reconstructions ;
- déduire la loi random finale subsonique de son intervalle empirique ;
- utiliser une référence classique comme règle d'arrêt ou de sélection du multistart ;
- annoncer un coût modal subsonique ou un coût amorti inter-régimes avant T1/T2.

## Action recommandée

Exécuter uniquement le script de préflight en lecture seule sur Jean Zay. Si T1 passe, réaliser plus tard un pilote direct commun. Pour T2, restaurer d'abord la preuve du paquet racines puis exécuter, après autorisation séparée, le pilote stratifié de 768 reconstructions. Aucun benchmark n'a été exécuté dans T0.

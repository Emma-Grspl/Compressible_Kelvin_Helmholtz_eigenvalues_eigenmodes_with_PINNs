# Verdict de préparation de l'article commun Kelvin–Helmholtz

**Date :** 2026-12-12  
**Périmètre :** résultats historiques subsoniques P1–P4 et release supersonique nearest-anchor/FIX1 présents dans `ARTICLE_KH`.  
**Méthode :** inspection statique des sources, configurations, manifestes, SHA-256 et résultats pointwise ; aucune nouvelle expérience.

## 1. Verdict exécutif

L'article commun est **préparable avec réserves explicites**, mais les deux campagnes ne doivent pas être présentées comme une expérience contrôlée où seul le nombre de Mach varie. Le noyau physique réduit, les observables finales et les comptages pointwise sont suffisamment établis. La parité stricte des solveurs/certificateurs, un routage supersonique autonome et une comparaison end-to-end homogène des coûts ne sont pas démontrés.

| Grande catégorie | Verdict | Conséquence éditoriale immédiate |
|---|---|---|
| Intégrité de l'import P4 | **VALIDÉ** | Les résultats harmonisés peuvent être cités depuis l'import canonique. |
| Problème physique réduit commun | **VALIDÉ AVEC RÉSERVES** | Présenter la même ODE et les mêmes observables ; ne pas inventer la normalisation primitive de `M`. |
| Atlas et entraînements | **VALIDÉ AVEC RÉSERVES** | Décrire deux protocoles adaptés, pas une architecture commune ni une nécessité physique des choix neuronaux. |
| Routage et indépendance TEST | **INCOHÉRENT** pour une revendication commune d'autonomie | Le routeur P3 subsonique est géométrique ; la route supersonique finale est une table FIX1 choisie post-hoc. |
| Solveur supersonique | **VALIDÉ** | DOP853, TRF, résidu complexe, bornes et fallbacks sont inspectables dans le code exécuté. |
| Solveur subsonique C1 P4 | **NON DÉMONTRÉ** au niveau implémentation | Les paramètres sont déclarés et hashés, mais deux sources exécutées essentielles sont absentes du Mac. |
| Résultats pointwise finaux | **VALIDÉ** | Les succès directs et shooting peuvent être rapportés pour leurs populations TEST propres. |
| Parité des critères spectraux/modaux | **VALIDÉ AVEC RÉSERVES** | Les seuils finaux sont documentés ; le chemin subsonique comporte des versions `min_count=20/32` et des cas non scorables. |
| Random multistart commun | **INCOHÉRENT** | Ne pas assimiler l'OR post-hoc subsonique à l'arrêt séquentiel numérique supersonique. |
| Timings et accélérations inter-régimes | **NON DÉMONTRÉ** | Aucun speedup end-to-end commun ne doit être publié. |
| Reproductibilité autonome depuis le dépôt | **VALIDÉ AVEC RÉSERVES** | Résultats auditables ; replay intégral impossible sans sources C1, checkpoints externes et cibles `/lustre`. |

## 2. Décisions détaillées

### 2.1 Import P4 et provenance — VALIDÉ

**Preuve.** Le TAR a le SHA-256 `eb6a5d785a14353967d1c56b916ff2e8bf5c720f3baa8b12d07eb12bbbf400da`. La copie contient 3 781 fichiers réguliers, 98 208 017 octets et 8 liens symboliques ; les types, tailles, hashes et cibles ont été comparés sans divergence. Voir `documentation/cross_regime_audit/KH_P4_IMPORT_MANIFEST.json` et `documentation/migration/KH_P4_IMPORT_MANIFEST.json`.

**Importance scientifique.** Critique : elle conditionne l'identité des résultats audités.  
**Preuve manquante.** Aucune pour l'identité de la copie. Les huit cibles `/lustre` restent externes.  
**Conséquence.** Les artefacts copiés peuvent servir de source canonique ; l'import seul ne permet pas de rejouer P4.  
**Action requise.** Clarification documentaire seulement pour l'article ; restauration externe requise pour un replay.

### 2.2 Modèle physique et conventions — VALIDÉ AVEC RÉSERVES

**Preuve directe.** `subsonic/classical/source/subsonic/shooting_subsonic.py:96-153` et `supersonic/benchmarks/shooting/PIPELINE/p1_riccati_physical_v1.py:166-217` implémentent `U=tanh(y)`, la même ODE de pression et `gamma=p_y/p`. La convention supersonique explicite donne `omega_i=alpha c_i`; le subsonique impose `c=i c_i`.

**Importance scientifique.** Critique pour la section modèle.  
**Preuve manquante.** La nondimensionnalisation primitive définissant `M`, la pression et la densité n'est pas intégralement archivée. La convention modale subsonique est compatible, mais moins explicitement énoncée dans le code historique.  
**Conséquence.** L'équivalence du problème réduit est défendable ; une définition dimensionnelle détaillée ne l'est pas sans source supplémentaire. Le symbole `q` doit distinguer `Im(gamma)` de `p_y` dans certains jeux subsoniques.  
**Action requise.** Clarification documentaire suffisante, à condition de limiter le texte à la normalisation opérationnelle vérifiée.

### 2.3 Atlas subsonique P3 — VALIDÉ AVEC RÉSERVES

**Preuve directe.** `subsonic/evaluation/validation/provenance/ARTICLE_P3_SECTION_43_ATLAS_CONSTRUCTION_AUDIT.md:21-115,170-236`, les configurations sous `subsonic/experiments/results/p3/c50_all17_campaigns/C50_N680_N720_N800_SEED_REPRO_V1_20261107/` et `scripts/train_stage.py:10-18,61-136` fixent les 50 charts, la construction Sobol, le routage géométrique, les trois représentations, AdamW et les stages.

**Importance scientifique.** Élevée pour la méthode neuronale et les comparaisons multi-seeds.  
**Preuve manquante.** L'import P4 n'embarque pas les 450 poids des neuf atlas ; seuls 50 checkpoints canoniques de base sont locaux. Certaines métadonnées initiales de seed sont historiques et doivent être supplantées par les configs/SHA finaux.  
**Conséquence.** Le protocole et les résultats sont auditables, mais les neuf évaluations ne sont pas toutes rejouables depuis le seul dépôt.  
**Action requise.** Récupération documentaire/archivistique des checkpoints ; aucune nouvelle expérience nécessaire.

### 2.4 Atlas supersonique — VALIDÉ AVEC RÉSERVES

**Preuve directe.** `supersonic/reports/documentation/MANUSCRIPT_AUDITS/SECTION_04_NEURAL_METHODOLOGY_AUDIT.md:17-184` établit 17 experts, 246 ancres uniques, les représentations modales, architectures, losses et stages. `supersonic/classical/references/FIXED_ROUTING_2000.csv` fixe l'affectation des 2 000 cibles.

**Importance scientifique.** Élevée.  
**Preuve manquante.** Les schedules historiques exacts de PINN_02 et PINN_16 REFERENCE ne sont pas récupérés. La table finale ne démontre pas un routeur autonome hors FIX1.  
**Conséquence.** Les performances FIX1 sont publiables comme évaluation à routage figé ; la généralisation d'un routeur nearest-anchor autonome ne l'est pas.  
**Action requise.** Clarification documentaire ; un nouveau benchmark hors FIX1 serait indispensable seulement pour revendiquer l'autonomie/généralisation.

### 2.5 Comparabilité des entraînements — VALIDÉ AVEC RÉSERVES

**Preuve.** P3 emploie AdamW, scheduler et clipping, avec stages longs et précisions mixtes selon le stage ; la release supersonique emploie Adam sans scheduler/clipping dans les trainers sélectionnés, avec protocole standard 2k/4k/4k et exceptions. PINN_04 modifie le poids spectral et les dénominateurs pointwise de normalisation, pas seulement le poids. Sources : `subsonic/.../N720/seed_2345/scripts/train_stage.py:61-136` et `SECTION_04_NEURAL_METHODOLOGY_AUDIT.md:127-184`.

**Importance scientifique.** Élevée pour attribuer les écarts.  
**Preuve manquante.** Aucun plan expérimental factoriel n'isole l'effet du régime de celui de l'architecture ou de l'entraînement.  
**Conséquence.** Les taux de réussite peuvent être comparés descriptivement, pas causalement.  
**Action requise.** Clarification documentaire suffisante pour l'article actuel ; une expérience contrôlée serait nécessaire pour une attribution causale.

### 2.6 Solveur supersonique et sélection des racines — VALIDÉ

**Preuve directe.** `supersonic/benchmarks/shooting/PIPELINE/shooting_roots.py:107-165,216-310,348-459,560-671` et `p1_riccati_physical_v1.py:187-279,287-464` établissent l'absence de référence dans le solveur, le résidu `[Delta kappa,Delta q]`, DOP853, `least_squares(method='trf',jac='3-point')`, les bornes, la paramétrisation de `c_i`, les seuils et fallbacks.

**Importance scientifique.** Critique.  
**Preuve manquante.** Aucune pour le pipeline inspecté. La contrainte `c_r>=0` reste un choix de demi-branche numérique, non une admissibilité physique générale.  
**Conséquence.** Le protocole exécuté est publiable avec cette qualification.  
**Action requise.** Clarification documentaire seulement.

### 2.7 Solveur subsonique C1 P4 — NON DÉMONTRÉ

**Métadonnée déclarative.** `subsonic/experiments/results/p4/KH_SUB_P4_HARMONIZED_20261212_V1/02_P4/P4_PROTOCOL_CLOSEOUT_V1_20261211/01_PREFLIGHT/INPUT_CODE_SHA256.json` fixe les SHA de `kh_sub_shooting_1d.py` et `kh_sub_modal_fixedroot_v1_1.py`, mais ces deux fichiers ne sont pas présents localement. Les liens vers leurs environnements `/lustre` sont rompus.

**Importance scientifique.** Critique pour une revendication d'identité de solveur/certificateur.  
**Preuve manquante.** Sources exécutées exactes et environnement verrouillé. Les solveurs historiques RK45/`minimize_scalar` ne sont pas des substituts.  
**Conséquence.** DOP853/TRF et la procédure C1 peuvent être décrits comme protocole archivé, pas comme implémentation entièrement réauditée.  
**Action requise.** Restaurer les sources par SHA suffit pour l'inspection ; une nouvelle expérience ne serait nécessaire que pour démontrer empiriquement la parité complète.

### 2.8 Initialisations et absence de substitution de référence — VALIDÉ AVEC RÉSERVES

**Preuve.** Côté supersonique, `shooting_roots.py:348-459,560-671` transmet seulement `(c_r,c_i)` au solveur ; FIX1 est chargé au scoring. Côté subsonique, le preflight P4 concorde exactement avec les 18 000/6 000 initialisations archivées, mais le driver C1 manque.

**Importance scientifique.** Critique pour l'équité des méthodes.  
**Preuve manquante.** Inspection ligne à ligne du driver subsonique exécuté et loi random exacte dans sa source.  
**Conséquence.** L'absence de fuite est directe côté supersonique et fortement étayée, mais déclarative côté subsonique.  
**Action requise.** Restauration du code ; aucune nouvelle expérience nécessaire.

### 2.9 Certification spectrale et modale — VALIDÉ AVEC RÉSERVES

**Preuve directe supersonique.** `supersonic/benchmarks/shooting/PIPELINE/score_roots_fix1.py:207-230` implémente S5 ; `shooting_modal_fix1.py:346-535,640-658` implémente reconstruction sans référence, grille 241, masque 2 %, minimum 32, alignement complexe unique et S8.

**Contradiction subsonique.** `P4_SCIENTIFIC_SCORING.../REPORT.json` utilise `min_count=20`; `P4_PROTOCOL_CLOSEOUT.../02_MODAL_COMMON/REPORT.json` requiert `>=32`, avec 10 257/24 000 shootings non scorables. Une étape ultérieure `P4_DIRECT_MODAL_COMMON_FINAL_V1_20261211/DIRECT_COMMON241_CONSOLIDATED.json` rescored les 18 000 directs, avec zéro changement, sans conserver leurs champs bruts.

**Importance scientifique.** Critique pour comparer les taux.  
**Preuve manquante.** Application inspectable du certificateur subsonique exact et profils directs bruts 18k.  
**Conséquence.** Les classifications finales directes sont stables et publiables ; la parité stricte de tous les modes shooting ne l'est pas.  
**Action requise.** Clarification documentaire pour rapporter l'historique ; nouvelle réévaluation contrôlée indispensable seulement pour revendiquer une parité intégrale.

### 2.10 Résultats pointwise — VALIDÉ

**Recomposition indépendante.** Les CSV donnent : subsonique direct 17 878/18 000, PINN-seeded 17 991/18 000, random 4 580/6 000 ; supersonique direct 1 924/1 858/1 877, PINN-seeded 5 854/6 000, random 3 079/6 000. Les IDs sont uniques dans chaque population attendue et les hashes sont consignés dans `KH_REPOSITORY_INTEGRITY_REPORT.md`.

**Importance scientifique.** Critique pour les résultats.  
**Preuve manquante.** Aucune pour les agrégats sur les supports archivés.  
**Conséquence.** Les nombres peuvent être cités avec le nom exact de la campagne, son dénominateur, sa population TEST et son routage. Ils ne décrivent ni une frontière globale ni une population commune aux deux régimes.  
**Action requise.** Clarification documentaire seulement.

### 2.11 Random multistart — INCOHÉRENT

**Preuve.** Le closeout subsonique `03_MULTISTART/REPORT.json` réalise un OR post-hoc des labels scientifiques et compte toujours `k` starts. Le fichier supersonique `RANDOM_MULTISTART_POINTWISE.csv` est cohérent sur 36 000/36 000 lignes avec un arrêt à la première reconstruction `modal_status=EVALUATED`, indépendant de `joint_pass`; le générateur exécuté n'est toutefois pas archivé.

**Importance scientifique.** Élevée si les courbes de budget sont comparées.  
**Preuve manquante.** Script générateur supersonique et politique séquentielle subsonique réellement exécutée — cette dernière n'existe pas dans les résultats actuels.  
**Conséquence.** Les courbes multistart ne peuvent pas être qualifiées de protocole commun. Les résultats subsoniques restent une analyse rétrospective de couverture.  
**Action requise.** Renommer/clarifier suffit si les résultats sont présentés séparément ; une nouvelle expérience serait indispensable pour une comparaison séquentielle stricte.

### 2.12 Timings et speedups — NON DÉMONTRÉ

**Preuve.** La campagne supersonique mesure sur Xeon Gold 6248 mono-thread un direct warm préchargé et des pipelines shooting dont le scoring de référence est exclu. Le P4 subsonique archive surtout la phase spectrale ; le direct indique `NO_FULL_END_TO_END_TIMES_MEASURED` et la durée modale par point manque.

**Importance scientifique.** Élevée pour toute revendication de coût.  
**Preuve manquante.** Même matériel, même périmètre, mêmes phases et mesure end-to-end pour les deux régimes.  
**Conséquence.** Les distributions internes de chaque campagne peuvent être décrites avec leur périmètre ; aucun speedup commun ne peut être calculé honnêtement.  
**Action requise.** Clarification documentaire pour l'article actuel ; nouvelle campagne de timing indispensable pour un speedup inter-régimes.

### 2.13 Reproductibilité autonome — VALIDÉ AVEC RÉSERVES

**Preuve.** Les données pointwise, références principales, manifests et checkpoints supersoniques sélectionnés sont présents. L'import P4 contient huit liens `/lustre` rompus, zéro checkpoint `.pt` et cinq sources de closeout absentes ; 50 checkpoints P3 canoniques seulement sont locaux.

**Importance scientifique.** Élevée pour l'archivage, sans invalider les résultats historiques.  
**Preuve manquante.** Sources C1 exactes, neuf atlas complets, générateur multistart supersonique et lock logiciel historique.  
**Conséquence.** Audit et recalcul statistique possibles ; reproduction intégrale impossible depuis un clone autonome.  
**Action requise.** Restauration d'artefacts et documentation, sans nouvel entraînement.

## 3. Affirmations autorisées dans le manuscrit

1. Les deux régimes utilisent la même équation réduite de pression autour de `U=tanh(y)` et comparent les observables physiques `p`, `p_y` et `alpha c_i`.
2. Le subsonique étudié impose `c_r=0`, tandis que le solveur supersonique recherche la demi-branche numérique `c_r>=0` avec `c_i>0`.
3. Les atlas sont des constructions méthodologiquement distinctes adaptées à des domaines et données distincts.
4. Les comptages pointwise finaux sont ceux vérifiés dans les CSV, exclusivement sur leurs supports TEST respectifs.
5. Le PINN-seeded shooting améliore les succès conjoints dans les campagnes figées correspondantes.
6. Les coûts supersoniques et subsoniques ne sont comparables quantitativement qu'à l'intérieur de leurs périmètres chronométrés propres.

## 4. Affirmations à exclure

- que seul `M` change entre les expériences ;
- que les populations TEST, atlas, entraînements ou routeurs sont identiques ;
- qu'une parité stricte des solveurs et certificateurs a été démontrée ;
- que FIX1 est un holdout vierge pour le choix du routeur ou certifie une frontière de stabilité ;
- que le routage supersonique final est autonome hors de la table FIX1 ;
- que les deux random multistart utilisent la même règle d'arrêt ;
- qu'un speedup end-to-end inter-régimes a été mesuré ;
- que les 18 000 profils directs subsoniques bruts ont été archivés ;
- que les différences d'architecture sont imposées par la physique.

## 5. Priorités avant soumission

1. **Obligatoire, documentaire :** intégrer les réserves de routage, certification, multistart et timing dans le texte et les captions.
2. **Obligatoire, archivistique :** tenter de restaurer par SHA les deux sources C1 subsoniques et le générateur multistart supersonique ; consigner explicitement tout échec.
3. **Fortement recommandé :** rapatrier les checkpoints des neuf atlas subsoniques et un lock d'environnement, sans les réentraîner.
4. **Seulement si une revendication plus forte est maintenue :** conduire ultérieurement une réévaluation commune du certificateur, un multistart séquentiel subsonique ou une campagne de timing homogène. Ces expériences ne sont pas requises pour publier les résultats historiques sous les réserves ci-dessus.

## 6. Conclusion

**Verdict global : VALIDÉ AVEC RÉSERVES.** Les résultats historiques et harmonisés sont suffisamment intègres pour soutenir un article comparatif descriptif et méthodologique. Ils ne soutiennent pas une équivalence expérimentale stricte, une attribution causale au seul régime de Mach, une parité complète des certificateurs ni une accélération end-to-end commune.

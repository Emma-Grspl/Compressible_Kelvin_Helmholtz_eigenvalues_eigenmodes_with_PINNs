# Divergences historiques entre les 50 experts

**Les 50 experts n’ont pas suivi un protocole uniforme.** Le schéma final majoritaire (48 reprises de champ avec préfit ci) coexiste avec deux raffinements N3; trois familles de champ et des tailles/pondérations différentes sont attestées par les arguments et les sorties. Preuves principales : [KH_C50_N340_AUDIT_TOTAL_REPO_v1/CHECKPOINT_ARGS_50_COMPLETE.json](../evidence/prior_audits/KH_C50_N340_AUDIT_TOTAL_REPO_v1/CHECKPOINT_ARGS_50_COMPLETE.json), les historiques et métadonnées de chaque expert dans [l’index](../experts/INDEX.md).

La [conclusion de classement](METHOD_CLASSIFICATION_CONCLUSION.md) distingue les adaptations prescrites, les hyperparamètres à justification incomplète et les changements de méthode. La liste ci-dessous inventorie toutes les différences; elle ne les assimile pas toutes à une nouvelle méthode.

La matrice exhaustive [EXPERT_PROTOCOL_COMPARISON.tsv](EXPERT_PROTOCOL_COMPARISON.tsv) distingue phases primaires et finales. [ALL_RECORDED_PARAMETER_VARIATIONS.tsv](ALL_RECORDED_PARAMETER_VARIATIONS.tsv) contient chaque champ d’args variable et la liste de ses experts, y compris les absences de champ. Une absence de clé ne signifie pas une valeur nulle ou False.

## 1. Adaptations locales : prescription et justification à distinguer

Les domaines M/eta, coordonnées d’ancres et de diagnostic, chemins de sortie et identifiants de jobs varient par construction. ymax, central_ymax et sym_ymax adaptent le support spatial; n_train/n_sym et epochs varient également. **CONFIRMÉ** : ces variations sont enregistrées. **INFÉRÉ seulement** : elles répondent à un protocole prévu, car les justifications historiques exhaustives ne sont pas disponibles.

Leur classement descriptif n’autorise pas à les négliger : ymax modifie les BC et les caractéristiques d’entrée; la répartition de collocation et le nombre d’updates peuvent modifier les performances. Pour A, leur conservation par expert maintiendrait la référence méthodologique; pour B, leur adaptation aux nouveaux domaines nécessite une règle explicite à décider. Les valeurs sont présentes individuellement dans les args de la matrice.

## 2. Différences établies : formulations, stratégies et hyperparamètres

### D1 — Trois familles de champ

| Paramètre | Valeur | Nombre | Experts |
| --- | --- | --- | --- |
| field_family_resolved | pQscaled | 17 | ULTRALOW_M002_006_eta002_006, LMEDGE_VLOW, ETAEDGE_LM, LOWM_EXT_VLOW_EXTREME, LOWM_EXT_VLOW_MOD, VLOW_EXTREME_CI_ONLY, VLOW_MOD_QSCALED, ETAEDGE_MM, N3_LOW, N3_HIGH, ETAEDGE_HM1, HM1_VLOW_EXTREME, HM1_VLOW_MOD, ETAEDGE_HM2A, HM2_VLOW_EXTREME, HM2_VLOW_MOD, ETAEDGE_HM2B |
| field_family_resolved | pq_etaaware | 24 | LMEDGE_LOW, LMEDGE_MID, LMEDGE_HIGH, LMEDGE_NEUTRAL1, LMEDGE_NEUTRAL2, LMEDGE_NEUTRAL3, LOWM_EXT_LOW, LOWM_EXT_MID, LOWM_EXT_HIGH, LOWM_EXT_NEUTRAL1, LOWM_EXT_NEUTRAL2, LOWM_EXT_NEUTRAL3, HM1_LOW, HM1_MID, HM1_HIGH, HM1_NEUTRAL1, HM1_NEUTRAL2, HM1_NEUTRAL3, HM2_LOW, HM2_MID, HM2_HIGH, HM2_NEUTRAL1, HM2_NEUTRAL2, HM2_NEUTRAL3 |
| field_family_resolved | pq_legacy | 9 | LOW, MID, HIGH_LOWM_COMPACTY, NEUTRAL1_LOWM, NEUTRAL2_LOWM, NEUTRAL3_LOWM, HIGH_HIM, NEUTRAL1_HIM, NEUTRAL2_HIM |


pQscaled utilise Q=q/alpha et des résidus/BC mis à l’échelle; pq_etaaware enrichit les entrées; pq_legacy conserve les caractéristiques de base. Les sorties physiques similaires ne rendent pas les objectifs numériques identiques. Preuves de code et équations : [GLOBAL_TRAINING_PROTOCOL.md](GLOBAL_TRAINING_PROTOCOL.md), symboles de [ARCHITECTURE_AND_LOSS_SYMBOLS.tsv](../source/architectures/ARCHITECTURE_AND_LOSS_SYMBOLS.tsv).

**Ablations** : A devrait conserver les familles historiques par expert si seul N change; B exige une décision explicite sur la famille attribuée à chaque nouvelle région. Ne pas choisir automatiquement une famille unique.

### D2 — Capacités et résolutions distinctes (hyperparamètres locaux)

| Paramètre | Valeur | Nombre | Experts |
| --- | --- | --- | --- |
| width | 256 | 40 | ULTRALOW_M002_006_eta002_006, LMEDGE_VLOW, LMEDGE_LOW, LMEDGE_MID, LMEDGE_HIGH, LMEDGE_NEUTRAL1, LMEDGE_NEUTRAL2, LMEDGE_NEUTRAL3, ETAEDGE_LM, LOWM_EXT_VLOW_EXTREME, LOWM_EXT_VLOW_MOD, LOWM_EXT_LOW, LOWM_EXT_MID, LOWM_EXT_HIGH, LOWM_EXT_NEUTRAL1, LOWM_EXT_NEUTRAL2, LOWM_EXT_NEUTRAL3, LOW, MID, ETAEDGE_MM, HIGH_HIM, ETAEDGE_HM1, HM1_VLOW_EXTREME, HM1_VLOW_MOD, HM1_LOW, HM1_MID, HM1_HIGH, HM1_NEUTRAL1, HM1_NEUTRAL2, HM1_NEUTRAL3, ETAEDGE_HM2A, HM2_VLOW_EXTREME, HM2_VLOW_MOD, HM2_LOW, HM2_MID, HM2_HIGH, HM2_NEUTRAL1, HM2_NEUTRAL2, HM2_NEUTRAL3, ETAEDGE_HM2B |
| width | 384 | 8 | VLOW_EXTREME_CI_ONLY, NEUTRAL1_LOWM, NEUTRAL2_LOWM, NEUTRAL3_LOWM, NEUTRAL1_HIM, NEUTRAL2_HIM, N3_LOW, N3_HIGH |
| width | 320 | 2 | VLOW_MOD_QSCALED, HIGH_LOWM_COMPACTY |
| depth | 7 | 40 | ULTRALOW_M002_006_eta002_006, LMEDGE_VLOW, LMEDGE_LOW, LMEDGE_MID, LMEDGE_HIGH, LMEDGE_NEUTRAL1, LMEDGE_NEUTRAL2, LMEDGE_NEUTRAL3, ETAEDGE_LM, LOWM_EXT_VLOW_EXTREME, LOWM_EXT_VLOW_MOD, LOWM_EXT_LOW, LOWM_EXT_MID, LOWM_EXT_HIGH, LOWM_EXT_NEUTRAL1, LOWM_EXT_NEUTRAL2, LOWM_EXT_NEUTRAL3, LOW, MID, ETAEDGE_MM, HIGH_HIM, ETAEDGE_HM1, HM1_VLOW_EXTREME, HM1_VLOW_MOD, HM1_LOW, HM1_MID, HM1_HIGH, HM1_NEUTRAL1, HM1_NEUTRAL2, HM1_NEUTRAL3, ETAEDGE_HM2A, HM2_VLOW_EXTREME, HM2_VLOW_MOD, HM2_LOW, HM2_MID, HM2_HIGH, HM2_NEUTRAL1, HM2_NEUTRAL2, HM2_NEUTRAL3, ETAEDGE_HM2B |
| depth | 8 | 10 | VLOW_EXTREME_CI_ONLY, VLOW_MOD_QSCALED, HIGH_LOWM_COMPACTY, NEUTRAL1_LOWM, NEUTRAL2_LOWM, NEUTRAL3_LOWM, NEUTRAL1_HIM, NEUTRAL2_HIM, N3_LOW, N3_HIGH |
| n_freq | 12 | 40 | ULTRALOW_M002_006_eta002_006, LMEDGE_VLOW, LMEDGE_LOW, LMEDGE_MID, LMEDGE_HIGH, LMEDGE_NEUTRAL1, LMEDGE_NEUTRAL2, LMEDGE_NEUTRAL3, ETAEDGE_LM, LOWM_EXT_VLOW_EXTREME, LOWM_EXT_VLOW_MOD, LOWM_EXT_LOW, LOWM_EXT_MID, LOWM_EXT_HIGH, LOWM_EXT_NEUTRAL1, LOWM_EXT_NEUTRAL2, LOWM_EXT_NEUTRAL3, LOW, MID, ETAEDGE_MM, HIGH_HIM, ETAEDGE_HM1, HM1_VLOW_EXTREME, HM1_VLOW_MOD, HM1_LOW, HM1_MID, HM1_HIGH, HM1_NEUTRAL1, HM1_NEUTRAL2, HM1_NEUTRAL3, ETAEDGE_HM2A, HM2_VLOW_EXTREME, HM2_VLOW_MOD, HM2_LOW, HM2_MID, HM2_HIGH, HM2_NEUTRAL1, HM2_NEUTRAL2, HM2_NEUTRAL3, ETAEDGE_HM2B |
| n_freq | 16 | 8 | VLOW_EXTREME_CI_ONLY, NEUTRAL1_LOWM, NEUTRAL2_LOWM, NEUTRAL3_LOWM, NEUTRAL1_HIM, NEUTRAL2_HIM, N3_LOW, N3_HIGH |
| n_freq | 14 | 2 | VLOW_MOD_QSCALED, HIGH_LOWM_COMPACTY |
| n_train | 4096 | 40 | ULTRALOW_M002_006_eta002_006, LMEDGE_VLOW, LMEDGE_LOW, LMEDGE_MID, LMEDGE_HIGH, LMEDGE_NEUTRAL1, LMEDGE_NEUTRAL2, LMEDGE_NEUTRAL3, ETAEDGE_LM, LOWM_EXT_VLOW_EXTREME, LOWM_EXT_VLOW_MOD, LOWM_EXT_LOW, LOWM_EXT_MID, LOWM_EXT_HIGH, LOWM_EXT_NEUTRAL1, LOWM_EXT_NEUTRAL2, LOWM_EXT_NEUTRAL3, LOW, MID, ETAEDGE_MM, HIGH_HIM, ETAEDGE_HM1, HM1_VLOW_EXTREME, HM1_VLOW_MOD, HM1_LOW, HM1_MID, HM1_HIGH, HM1_NEUTRAL1, HM1_NEUTRAL2, HM1_NEUTRAL3, ETAEDGE_HM2A, HM2_VLOW_EXTREME, HM2_VLOW_MOD, HM2_LOW, HM2_MID, HM2_HIGH, HM2_NEUTRAL1, HM2_NEUTRAL2, HM2_NEUTRAL3, ETAEDGE_HM2B |
| n_train | 8192 | 8 | VLOW_EXTREME_CI_ONLY, NEUTRAL1_LOWM, NEUTRAL2_LOWM, NEUTRAL3_LOWM, NEUTRAL1_HIM, NEUTRAL2_HIM, N3_LOW, N3_HIGH |
| n_train | 6144 | 2 | VLOW_MOD_QSCALED, HIGH_LOWM_COMPACTY |
| n_sym | 768 | 40 | ULTRALOW_M002_006_eta002_006, LMEDGE_VLOW, LMEDGE_LOW, LMEDGE_MID, LMEDGE_HIGH, LMEDGE_NEUTRAL1, LMEDGE_NEUTRAL2, LMEDGE_NEUTRAL3, ETAEDGE_LM, LOWM_EXT_VLOW_EXTREME, LOWM_EXT_VLOW_MOD, LOWM_EXT_LOW, LOWM_EXT_MID, LOWM_EXT_HIGH, LOWM_EXT_NEUTRAL1, LOWM_EXT_NEUTRAL2, LOWM_EXT_NEUTRAL3, LOW, MID, ETAEDGE_MM, HIGH_HIM, ETAEDGE_HM1, HM1_VLOW_EXTREME, HM1_VLOW_MOD, HM1_LOW, HM1_MID, HM1_HIGH, HM1_NEUTRAL1, HM1_NEUTRAL2, HM1_NEUTRAL3, ETAEDGE_HM2A, HM2_VLOW_EXTREME, HM2_VLOW_MOD, HM2_LOW, HM2_MID, HM2_HIGH, HM2_NEUTRAL1, HM2_NEUTRAL2, HM2_NEUTRAL3, ETAEDGE_HM2B |
| n_sym | 1024 | 10 | VLOW_EXTREME_CI_ONLY, VLOW_MOD_QSCALED, HIGH_LOWM_COMPACTY, NEUTRAL1_LOWM, NEUTRAL2_LOWM, NEUTRAL3_LOWM, NEUTRAL1_HIM, NEUTRAL2_HIM, N3_LOW, N3_HIGH |


CiAtlasNet reste width=96, depth=3 dans les 50 args. Le nombre de points PDE n’est pas le nombre d’ancres. Ces capacités sont établies documentairement, pas par inspection des tenseurs. **Ablations** : conserver par expert ou justifier une nouvelle règle; tout changement silencieux de capacité confondrait l’effet du budget d’ancres ou du nombre de charts.

### D3 — Pondérations physiques non uniformes (réglage de l’objectif)

| Paramètre | Valeur | Nombre | Experts |
| --- | --- | --- | --- |
| w_compat | 20.0 | 37 | ULTRALOW_M002_006_eta002_006, LMEDGE_VLOW, LMEDGE_LOW, LMEDGE_MID, LMEDGE_HIGH, LMEDGE_NEUTRAL1, LMEDGE_NEUTRAL2, LMEDGE_NEUTRAL3, ETAEDGE_LM, LOWM_EXT_VLOW_EXTREME, LOWM_EXT_VLOW_MOD, LOWM_EXT_LOW, LOWM_EXT_MID, LOWM_EXT_HIGH, LOWM_EXT_NEUTRAL1, LOWM_EXT_NEUTRAL2, LOWM_EXT_NEUTRAL3, ETAEDGE_MM, ETAEDGE_HM1, HM1_VLOW_EXTREME, HM1_VLOW_MOD, HM1_LOW, HM1_MID, HM1_HIGH, HM1_NEUTRAL1, HM1_NEUTRAL2, HM1_NEUTRAL3, ETAEDGE_HM2A, HM2_VLOW_EXTREME, HM2_VLOW_MOD, HM2_LOW, HM2_MID, HM2_HIGH, HM2_NEUTRAL1, HM2_NEUTRAL2, HM2_NEUTRAL3, ETAEDGE_HM2B |
| w_compat | 50.0 | 7 | VLOW_EXTREME_CI_ONLY, VLOW_MOD_QSCALED, HIGH_LOWM_COMPACTY, NEUTRAL1_LOWM, NEUTRAL2_LOWM, NEUTRAL1_HIM, NEUTRAL2_HIM |
| w_compat | 35.0 | 2 | LOW, MID |
| w_compat | 60.0 | 3 | NEUTRAL3_LOWM, N3_LOW, N3_HIGH |
| w_compat | 40.0 | 1 | HIGH_HIM |
| w_bc | 30.0 | 40 | ULTRALOW_M002_006_eta002_006, LMEDGE_VLOW, LMEDGE_LOW, LMEDGE_MID, LMEDGE_HIGH, LMEDGE_NEUTRAL1, LMEDGE_NEUTRAL2, LMEDGE_NEUTRAL3, ETAEDGE_LM, LOWM_EXT_VLOW_EXTREME, LOWM_EXT_VLOW_MOD, LOWM_EXT_LOW, LOWM_EXT_MID, LOWM_EXT_HIGH, LOWM_EXT_NEUTRAL1, LOWM_EXT_NEUTRAL2, LOWM_EXT_NEUTRAL3, LOW, MID, ETAEDGE_MM, HIGH_HIM, ETAEDGE_HM1, HM1_VLOW_EXTREME, HM1_VLOW_MOD, HM1_LOW, HM1_MID, HM1_HIGH, HM1_NEUTRAL1, HM1_NEUTRAL2, HM1_NEUTRAL3, ETAEDGE_HM2A, HM2_VLOW_EXTREME, HM2_VLOW_MOD, HM2_LOW, HM2_MID, HM2_HIGH, HM2_NEUTRAL1, HM2_NEUTRAL2, HM2_NEUTRAL3, ETAEDGE_HM2B |
| w_bc | 60.0 | 3 | VLOW_EXTREME_CI_ONLY, NEUTRAL1_LOWM, NEUTRAL1_HIM |
| w_bc | 50.0 | 2 | VLOW_MOD_QSCALED, HIGH_LOWM_COMPACTY |
| w_bc | 70.0 | 2 | NEUTRAL2_LOWM, NEUTRAL2_HIM |
| w_bc | 80.0 | 3 | NEUTRAL3_LOWM, N3_LOW, N3_HIGH |
| w_gauge | 100.0 | 43 | ULTRALOW_M002_006_eta002_006, LMEDGE_VLOW, LMEDGE_LOW, LMEDGE_MID, LMEDGE_HIGH, LMEDGE_NEUTRAL1, LMEDGE_NEUTRAL2, LMEDGE_NEUTRAL3, ETAEDGE_LM, LOWM_EXT_VLOW_EXTREME, LOWM_EXT_VLOW_MOD, LOWM_EXT_LOW, LOWM_EXT_MID, LOWM_EXT_HIGH, LOWM_EXT_NEUTRAL1, LOWM_EXT_NEUTRAL2, LOWM_EXT_NEUTRAL3, VLOW_EXTREME_CI_ONLY, VLOW_MOD_QSCALED, LOW, MID, HIGH_LOWM_COMPACTY, ETAEDGE_MM, HIGH_HIM, ETAEDGE_HM1, HM1_VLOW_EXTREME, HM1_VLOW_MOD, HM1_LOW, HM1_MID, HM1_HIGH, HM1_NEUTRAL1, HM1_NEUTRAL2, HM1_NEUTRAL3, ETAEDGE_HM2A, HM2_VLOW_EXTREME, HM2_VLOW_MOD, HM2_LOW, HM2_MID, HM2_HIGH, HM2_NEUTRAL1, HM2_NEUTRAL2, HM2_NEUTRAL3, ETAEDGE_HM2B |
| w_gauge | 120.0 | 4 | NEUTRAL1_LOWM, NEUTRAL2_LOWM, NEUTRAL1_HIM, NEUTRAL2_HIM |
| w_gauge | 150.0 | 3 | NEUTRAL3_LOWM, N3_LOW, N3_HIGH |
| w_parity | 0.2 | 37 | ULTRALOW_M002_006_eta002_006, LMEDGE_VLOW, LMEDGE_LOW, LMEDGE_MID, LMEDGE_HIGH, LMEDGE_NEUTRAL1, LMEDGE_NEUTRAL2, LMEDGE_NEUTRAL3, ETAEDGE_LM, LOWM_EXT_VLOW_EXTREME, LOWM_EXT_VLOW_MOD, LOWM_EXT_LOW, LOWM_EXT_MID, LOWM_EXT_HIGH, LOWM_EXT_NEUTRAL1, LOWM_EXT_NEUTRAL2, LOWM_EXT_NEUTRAL3, ETAEDGE_MM, ETAEDGE_HM1, HM1_VLOW_EXTREME, HM1_VLOW_MOD, HM1_LOW, HM1_MID, HM1_HIGH, HM1_NEUTRAL1, HM1_NEUTRAL2, HM1_NEUTRAL3, ETAEDGE_HM2A, HM2_VLOW_EXTREME, HM2_VLOW_MOD, HM2_LOW, HM2_MID, HM2_HIGH, HM2_NEUTRAL1, HM2_NEUTRAL2, HM2_NEUTRAL3, ETAEDGE_HM2B |
| w_parity | 0.5 | 7 | VLOW_EXTREME_CI_ONLY, VLOW_MOD_QSCALED, HIGH_LOWM_COMPACTY, NEUTRAL1_LOWM, NEUTRAL2_LOWM, NEUTRAL1_HIM, NEUTRAL2_HIM |
| w_parity | 0.3 | 2 | LOW, MID |
| w_parity | 0.6 | 3 | NEUTRAL3_LOWM, N3_LOW, N3_HIGH |
| w_parity | 0.4 | 1 | HIGH_HIM |


w_ode=1 et w_q_center=2 dans les 50 args. Chaque coefficient est vérifié par recomposition des losses de l’historique, à l’arrondi numérique près; ce contrôle porte sur la phase finale. Les coefficients des phases primaires ne sont attribués que s’ils sont explicites dans leurs launchers. **Ablations** : maintenir les poids spécifiques si l’on isole N; décider explicitement de leur transfert ou recalibration quand une chart change. Les rendre identiques serait un changement méthodologique supplémentaire.

### D4 — Séquence d’initialisation et préfit

**48 experts** (tous sauf N3_LOW/HIGH) : champ préentraîné repris; CiAtlasNet neuf; préfit 3000 pas; optimisation conjointe. **N3_LOW/HIGH** : reprise champ+ci depuis BASE, préfit 0, champ figé, ci raffiné. Sources : deux trainers, args, métadonnées et logs finaux N3. BASE LOW a un log producteur compatible; BASE HIGH n’en a pas dans ce transfert. Les étapes primaires exactes restent partiellement ouvertes.

**Ablations** : pour A, conserver un champ préentraîné ayant vu davantage d’ancres peut empêcher d’isoler le budget total d’information classique. Il faut décider si N concerne la seule dernière phase ou toute la généalogie; ce choix ne peut être fait implicitement. Pour B, les poids de reprise des anciennes charts ne définissent pas automatiquement ceux des nouvelles. Remplacer la chaîne par un entraînement aléatoire unique doit être traité comme un facteur séparé.

### D5 — Supervision spectrale et Gamma

| Paramètre | Valeur | Nombre | Experts |
| --- | --- | --- | --- |
| w_ci | 1000.0 | 48 | ULTRALOW_M002_006_eta002_006, LMEDGE_VLOW, LMEDGE_LOW, LMEDGE_MID, LMEDGE_HIGH, LMEDGE_NEUTRAL1, LMEDGE_NEUTRAL2, LMEDGE_NEUTRAL3, ETAEDGE_LM, LOWM_EXT_VLOW_EXTREME, LOWM_EXT_VLOW_MOD, LOWM_EXT_LOW, LOWM_EXT_MID, LOWM_EXT_HIGH, LOWM_EXT_NEUTRAL1, LOWM_EXT_NEUTRAL2, LOWM_EXT_NEUTRAL3, VLOW_EXTREME_CI_ONLY, VLOW_MOD_QSCALED, LOW, MID, HIGH_LOWM_COMPACTY, NEUTRAL1_LOWM, NEUTRAL2_LOWM, NEUTRAL3_LOWM, ETAEDGE_MM, HIGH_HIM, NEUTRAL1_HIM, NEUTRAL2_HIM, ETAEDGE_HM1, HM1_VLOW_EXTREME, HM1_VLOW_MOD, HM1_LOW, HM1_MID, HM1_HIGH, HM1_NEUTRAL1, HM1_NEUTRAL2, HM1_NEUTRAL3, ETAEDGE_HM2A, HM2_VLOW_EXTREME, HM2_VLOW_MOD, HM2_LOW, HM2_MID, HM2_HIGH, HM2_NEUTRAL1, HM2_NEUTRAL2, HM2_NEUTRAL3, ETAEDGE_HM2B |
| w_ci | 5.0 | 2 | N3_LOW, N3_HIGH |
| n_ci_anchors | 20 | 13 | ULTRALOW_M002_006_eta002_006, LMEDGE_VLOW, LMEDGE_LOW, LMEDGE_MID, LMEDGE_HIGH, LMEDGE_NEUTRAL1, LMEDGE_NEUTRAL2, LMEDGE_NEUTRAL3, ETAEDGE_LM, ETAEDGE_MM, ETAEDGE_HM1, ETAEDGE_HM2A, ETAEDGE_HM2B |
| n_ci_anchors | 16 | 24 | LOWM_EXT_VLOW_EXTREME, LOWM_EXT_VLOW_MOD, LOWM_EXT_LOW, LOWM_EXT_MID, LOWM_EXT_HIGH, LOWM_EXT_NEUTRAL1, LOWM_EXT_NEUTRAL2, LOWM_EXT_NEUTRAL3, HM1_VLOW_EXTREME, HM1_VLOW_MOD, HM1_LOW, HM1_MID, HM1_HIGH, HM1_NEUTRAL1, HM1_NEUTRAL2, HM1_NEUTRAL3, HM2_VLOW_EXTREME, HM2_VLOW_MOD, HM2_LOW, HM2_MID, HM2_HIGH, HM2_NEUTRAL1, HM2_NEUTRAL2, HM2_NEUTRAL3 |
| n_ci_anchors | 28 | 8 | VLOW_EXTREME_CI_ONLY, VLOW_MOD_QSCALED, LOW, MID, HIGH_LOWM_COMPACTY, NEUTRAL1_LOWM, NEUTRAL2_LOWM, NEUTRAL3_LOWM |
| n_ci_anchors | 32 | 3 | HIGH_HIM, NEUTRAL1_HIM, NEUTRAL2_HIM |
| n_ci_anchors | 22 | 2 | N3_LOW, N3_HIGH |
| ci_prefit_steps | 3000 | 48 | ULTRALOW_M002_006_eta002_006, LMEDGE_VLOW, LMEDGE_LOW, LMEDGE_MID, LMEDGE_HIGH, LMEDGE_NEUTRAL1, LMEDGE_NEUTRAL2, LMEDGE_NEUTRAL3, ETAEDGE_LM, LOWM_EXT_VLOW_EXTREME, LOWM_EXT_VLOW_MOD, LOWM_EXT_LOW, LOWM_EXT_MID, LOWM_EXT_HIGH, LOWM_EXT_NEUTRAL1, LOWM_EXT_NEUTRAL2, LOWM_EXT_NEUTRAL3, VLOW_EXTREME_CI_ONLY, VLOW_MOD_QSCALED, LOW, MID, HIGH_LOWM_COMPACTY, NEUTRAL1_LOWM, NEUTRAL2_LOWM, NEUTRAL3_LOWM, ETAEDGE_MM, HIGH_HIM, NEUTRAL1_HIM, NEUTRAL2_HIM, ETAEDGE_HM1, HM1_VLOW_EXTREME, HM1_VLOW_MOD, HM1_LOW, HM1_MID, HM1_HIGH, HM1_NEUTRAL1, HM1_NEUTRAL2, HM1_NEUTRAL3, ETAEDGE_HM2A, HM2_VLOW_EXTREME, HM2_VLOW_MOD, HM2_LOW, HM2_MID, HM2_HIGH, HM2_NEUTRAL1, HM2_NEUTRAL2, HM2_NEUTRAL3, ETAEDGE_HM2B |
| ci_prefit_steps | 0 | 2 | N3_LOW, N3_HIGH |
| field_lr | 5e-05 | 48 | ULTRALOW_M002_006_eta002_006, LMEDGE_VLOW, LMEDGE_LOW, LMEDGE_MID, LMEDGE_HIGH, LMEDGE_NEUTRAL1, LMEDGE_NEUTRAL2, LMEDGE_NEUTRAL3, ETAEDGE_LM, LOWM_EXT_VLOW_EXTREME, LOWM_EXT_VLOW_MOD, LOWM_EXT_LOW, LOWM_EXT_MID, LOWM_EXT_HIGH, LOWM_EXT_NEUTRAL1, LOWM_EXT_NEUTRAL2, LOWM_EXT_NEUTRAL3, VLOW_EXTREME_CI_ONLY, VLOW_MOD_QSCALED, LOW, MID, HIGH_LOWM_COMPACTY, NEUTRAL1_LOWM, NEUTRAL2_LOWM, NEUTRAL3_LOWM, ETAEDGE_MM, HIGH_HIM, NEUTRAL1_HIM, NEUTRAL2_HIM, ETAEDGE_HM1, HM1_VLOW_EXTREME, HM1_VLOW_MOD, HM1_LOW, HM1_MID, HM1_HIGH, HM1_NEUTRAL1, HM1_NEUTRAL2, HM1_NEUTRAL3, ETAEDGE_HM2A, HM2_VLOW_EXTREME, HM2_VLOW_MOD, HM2_LOW, HM2_MID, HM2_HIGH, HM2_NEUTRAL1, HM2_NEUTRAL2, HM2_NEUTRAL3, ETAEDGE_HM2B |
| field_lr | 0.0 | 2 | N3_LOW, N3_HIGH |
| ci_lr | 0.0002 | 48 | ULTRALOW_M002_006_eta002_006, LMEDGE_VLOW, LMEDGE_LOW, LMEDGE_MID, LMEDGE_HIGH, LMEDGE_NEUTRAL1, LMEDGE_NEUTRAL2, LMEDGE_NEUTRAL3, ETAEDGE_LM, LOWM_EXT_VLOW_EXTREME, LOWM_EXT_VLOW_MOD, LOWM_EXT_LOW, LOWM_EXT_MID, LOWM_EXT_HIGH, LOWM_EXT_NEUTRAL1, LOWM_EXT_NEUTRAL2, LOWM_EXT_NEUTRAL3, VLOW_EXTREME_CI_ONLY, VLOW_MOD_QSCALED, LOW, MID, HIGH_LOWM_COMPACTY, NEUTRAL1_LOWM, NEUTRAL2_LOWM, NEUTRAL3_LOWM, ETAEDGE_MM, HIGH_HIM, NEUTRAL1_HIM, NEUTRAL2_HIM, ETAEDGE_HM1, HM1_VLOW_EXTREME, HM1_VLOW_MOD, HM1_LOW, HM1_MID, HM1_HIGH, HM1_NEUTRAL1, HM1_NEUTRAL2, HM1_NEUTRAL3, ETAEDGE_HM2A, HM2_VLOW_EXTREME, HM2_VLOW_MOD, HM2_LOW, HM2_MID, HM2_HIGH, HM2_NEUTRAL1, HM2_NEUTRAL2, HM2_NEUTRAL3, ETAEDGE_HM2B |
| ci_lr | 5e-05 | 2 | N3_LOW, N3_HIGH |
| seed | 1234 | 48 | ULTRALOW_M002_006_eta002_006, LMEDGE_VLOW, LMEDGE_LOW, LMEDGE_MID, LMEDGE_HIGH, LMEDGE_NEUTRAL1, LMEDGE_NEUTRAL2, LMEDGE_NEUTRAL3, ETAEDGE_LM, LOWM_EXT_VLOW_EXTREME, LOWM_EXT_VLOW_MOD, LOWM_EXT_LOW, LOWM_EXT_MID, LOWM_EXT_HIGH, LOWM_EXT_NEUTRAL1, LOWM_EXT_NEUTRAL2, LOWM_EXT_NEUTRAL3, VLOW_EXTREME_CI_ONLY, VLOW_MOD_QSCALED, LOW, MID, HIGH_LOWM_COMPACTY, NEUTRAL1_LOWM, NEUTRAL2_LOWM, NEUTRAL3_LOWM, ETAEDGE_MM, HIGH_HIM, NEUTRAL1_HIM, NEUTRAL2_HIM, ETAEDGE_HM1, HM1_VLOW_EXTREME, HM1_VLOW_MOD, HM1_LOW, HM1_MID, HM1_HIGH, HM1_NEUTRAL1, HM1_NEUTRAL2, HM1_NEUTRAL3, ETAEDGE_HM2A, HM2_VLOW_EXTREME, HM2_VLOW_MOD, HM2_LOW, HM2_MID, HM2_HIGH, HM2_NEUTRAL1, HM2_NEUTRAL2, HM2_NEUTRAL3, ETAEDGE_HM2B |
| seed | 21234 | 2 | N3_LOW, N3_HIGH |


48 phases conjointes : ci scalaire, w_ci=1000; pas de supervision modale classique à cette phase (métadonnée False). N3 : w_ci=5, w_gamma=999.648886885917, Gamma sur 10 ancres/expert et ci sur 22; masques Gamma .15, 97 points/ancres. Les N340 canoniques ne sont pas les seules ancres spectrales réellement utilisées (718 coordonnées finales distinctes). Les counts args concordent avec les CSV.

**Ablations** : A nécessite une décision explicite sur la variation séparée ou conjointe des ancres ci et Gamma et sur les 12 points ci ajoutés par N3. B nécessite une règle de répartition et de partage aux frontières. Conserver ou adapter les jeux par étape est une décision scientifique, pas une normalisation automatique.

### D6 — Champ figé, clipping et sélection N3

Le gel se fait par field_lr=0, pas par suppression d’autograd. Gamma demeure dans la loss et dans la norme globale de clipping; sa valeur est constante dans les historiques N3. **CONFIRMÉ** : ces mécanismes sont visibles dans le snapshot et les logs. **INFÉRÉ** : la contribution des gradients du champ figé peut changer le clipping de ci; son amplitude causale n’a pas été mesurée. Les checkpoints sont choisis sur le minimum de loss d’entraînement, comme les 48 autres, et non sur le score holdout.

**Ablations** : maintenir ce mécanisme si la référence choisie est le raffinement historique; le retirer ou geler par requires_grad=False doit faire l’objet d’une décision explicite et d’une qualification méthodologique. Les erreurs autograd historiques montrent qu’un gel superficiellement équivalent ne l’est pas dans ce code.

### D7 — Budget d’optimisation et déterminisme

| Paramètre | Valeur | Nombre | Experts |
| --- | --- | --- | --- |
| epochs | 45000 | 7 | ULTRALOW_M002_006_eta002_006, LMEDGE_VLOW, ETAEDGE_LM, ETAEDGE_MM, ETAEDGE_HM1, ETAEDGE_HM2A, ETAEDGE_HM2B |
| epochs | 40000 | 6 | LMEDGE_LOW, LMEDGE_MID, LMEDGE_HIGH, LMEDGE_NEUTRAL1, LMEDGE_NEUTRAL2, LMEDGE_NEUTRAL3 |
| epochs | 30000 | 7 | LOWM_EXT_VLOW_EXTREME, LOWM_EXT_VLOW_MOD, NEUTRAL3_LOWM, HM1_VLOW_EXTREME, HM1_VLOW_MOD, HM2_VLOW_EXTREME, HM2_VLOW_MOD |
| epochs | 25000 | 18 | LOWM_EXT_LOW, LOWM_EXT_MID, LOWM_EXT_HIGH, LOWM_EXT_NEUTRAL1, LOWM_EXT_NEUTRAL2, LOWM_EXT_NEUTRAL3, HM1_LOW, HM1_MID, HM1_HIGH, HM1_NEUTRAL1, HM1_NEUTRAL2, HM1_NEUTRAL3, HM2_LOW, HM2_MID, HM2_HIGH, HM2_NEUTRAL1, HM2_NEUTRAL2, HM2_NEUTRAL3 |
| epochs | 22000 | 2 | VLOW_EXTREME_CI_ONLY, HIGH_LOWM_COMPACTY |
| epochs | 18000 | 4 | VLOW_MOD_QSCALED, LOW, MID, HIGH_HIM |
| epochs | 24000 | 2 | NEUTRAL1_LOWM, NEUTRAL1_HIM |
| epochs | 26000 | 2 | NEUTRAL2_LOWM, NEUTRAL2_HIM |
| epochs | 1000 | 2 | N3_LOW, N3_HIGH |


48 seeds finales à 1234 contre 2 à 21234; déterminisme demandé explicitement uniquement dans les args N3. AdamW/cosinus/clipping sont communs aux snapshots finaux, avec LR zéro pour le champ N3 : aucun changement d’optimiseur entre les 50 phases finales n’est démontré. Les trainers primaires utilisent CiGridIDW fixe et CosineAnnealingLR sur le champ seul. La différence de scheduler d’API et de variable optimisée doit être rattachée à l’étape, pas présentée comme 50 optimisations identiques.

**Ablations** : maintenir le budget d’updates propre aux experts ou décider d’un nouveau budget explicite; préciser comment traiter les seeds et le déterminisme. La comparaison ne doit pas cacher un changement d’epochs, de batch ou d’étapes.

## 3. Divergences potentielles et conflits non résolus

| Sujet | Experts concernés | Preuves | Ce qui reste ouvert et décision future |
| --- | --- | --- | --- |
| Révision exacte exécutée | Tous | SOURCE_VERSIONS.tsv, index antérieurs et copies | Hash du snapshot ≠ hash attesté du code exécuté; retrouver la version avant de certifier un replay |
| Phase primaire effective | 48 hors N3 | metadata.json, 48 launchers exact-output_dir | Sorties primaires absentes; argv implicite, versions et éventuelles étapes antérieures non certifiés |
| BASE LOW | N3_LOW | log 616584_0 et log final 680387_0 | Producteur documentaire retrouvé, identité binaire non démontrée |
| BASE HIGH | N3_HIGH | reprise réussie, N3VAL, LAST_N3HQ_JOB | Producteur/initialisation non retrouvés; ne pas extrapoler LOW |
| Libellé random_seeded_p3 | N3_LOW/HIGH | métadonnées et reprise explicite | Étiquette contredite par resume effectif au final; conserver le conflit et sa cause de code |
| Référence primaire/finale | 48 hors N3 | manifestes vs chemins de résultats | Résolution vers output_dir démontrée; ne pas utiliser les primaires sous prétexte de nom C50 |
| P3_FINAL_49 et représentation 49×3 | Plusieurs, dont ETAEDGE_HM2B | configs P3 et args finaux | Plans distincts, familles non assimilables; usage effectif démontré par résultat seulement |
| Origine w_gamma | N3_LOW/HIGH | plans, Slurm, logs | Valeur prouvée, dérivation/calibration pQscaled non démontrée; ne pas recalibrer tacitement |
| Sélection canonique N340 | Global | CSV canonique et anciennes listes | Générateur/commande initiale absents; ne pas confondre construction de la liste et génération des modes |
| Choix des variantes par validation | Tous | rechecks et essais conservés | Indépendance d’un test final après réglages non démontrée; décider du protocole de sélection futur |

Les défauts de fonctions ne comblent aucune case inconnue. Les différences entre champs manquants et champs explicites sont préservées dans la matrice. Aucune divergence potentielle n’est déclarée résolue par cohérence apparente.

## Tentative FROM_SCRATCH : exclusion documentée

Le run_one.py décrit explicitement des champs et ci aléatoires, N340 global, préfit 0 et supervision Gamma. Par exemple MID : seed=21234, w_ci=5 et w_gamma=100, contre seed=1234, w_ci=1000 et absence de Gamma pour sa phase historique conjointe. Preuves : [KH_C50_N340_FROM_SCRATCH_v1/run_one.py](../evidence/excluded_from_reference/KH_C50_N340_FROM_SCRATCH_v1/run_one.py), [KH_C50_N340_FROM_SCRATCH_v1/configs/MID.json](../evidence/excluded_from_reference/KH_C50_N340_FROM_SCRATCH_v1/configs/MID.json), [KH_C50_N340_FROM_SCRATCH_v1/READY.json](../evidence/excluded_from_reference/KH_C50_N340_FROM_SCRATCH_v1/READY.json). Différences des 50 configurations : [FROM_SCRATCH_DIFFERENCES.tsv](FROM_SCRATCH_DIFFERENCES.tsv). Ces fichiers sont conservés sous evidence/excluded_from_reference; aucune de leurs valeurs n’alimente les rapports historiques.

## Décisions laissées ouvertes pour les campagnes A et B

Conserver les particularités établies est l’hypothèse de comparaison historique; adapter une particularité ou changer la définition de N/du partitionnement exige une décision explicite. Les rubriques ci-dessus indiquent chaque choix à faire, sans l’imposer. Aucun script d’ablation ni nouvel entraînement n’a été créé.

## Complément du master historique

Les 5 526 membres du master sont désormais vérifiés. Les preuves directement attribuées aux 50 experts concordent avec les copies du premier audit; aucun paramètre historique n’est corrigé. L’archive ne fournit aucun checkpoint ni les pièces amont manquantes. Voir le [bilan des apports](MASTER_SNAPSHOT_COMPLEMENT.md), la [classification des différences d’entraînement](METHOD_CLASSIFICATION_CONCLUSION.md) et les [limites de certification actualisées](MISSING_FILES_AND_UNCERTAINTIES.md).

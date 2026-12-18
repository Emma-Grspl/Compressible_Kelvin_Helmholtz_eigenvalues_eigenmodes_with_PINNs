# Conclusion : adaptations locales et différences de méthode

**L’atlas C50 est un assemblage de protocoles apparentés, pas 50 répétitions d’un entraînement unique.** Les paramètres observés permettent de classer les différences; ils ne suffisent pas à prouver que chacune avait été fixée avant tout examen des résultats. Le master confirme les mêmes sources, sans fournir de prescription historique exhaustive supplémentaire.

## Critère de classement

Une adaptation locale conserve les variables apprises, les termes de supervision et la succession des étapes, tout en ajustant le domaine ou les hyperparamètres. Un changement de méthode modifie la représentation du champ, les variables effectivement optimisées, les informations supervisées ou la chaîne d’initialisation. Un réglage local peut avoir un effet scientifique important; « local » ne signifie donc pas interchangeable ou négligeable. « Prévu » est réservé à ce qui est prescrit par les configurations/launchers conservés, sans prétendre certifier leur date par rapport à tous les essais.

| Différence | Classement | Niveau de preuve et portée |
| --- | --- | --- |
| Bornes M/eta, coordonnées des grilles d’ancres et de diagnostic | Adaptations locales explicitement prescrites | CONFIRMÉ dans les launchers/plans; cohérence avec le découpage. Le choix initial complet des données reste ouvert. |
| ymax, central_ymax, sym_ymax | Adaptations du support spatial | Valeurs CONFIRMÉES; justification physique détaillée et prescription a priori non exhaustives. Affectent BC, entrées et collocation. |
| Largeur/profondeur/fréquences, n_train/n_sym, epochs | Variations de capacité, résolution et budget au sein d’une méthode | Valeurs CONFIRMÉES; intention adaptative INFÉRÉE. Ne constituent pas à elles seules un nouveau type de supervision, mais empêchent de parler de budgets/capacités identiques. |
| Pondérations des mêmes termes physiques | Réglages locaux de l’objectif | Valeurs et recomposition des losses CONFIRMÉES; calibration initiale non certifiée. Changer les coefficients change l’objectif numérique, même sans ajouter un terme. |
| Seed et déterminisme demandé | Conditions de réalisation | 1234 pour 48 phases finales, 21234 pour les deux N3. Une seed différente seule ne définit pas une nouvelle méthode; environnement et RNG complets non certifiés. |
| pq_legacy / pq_etaaware / pQscaled | Variantes méthodologiques de représentation | 9 / 24 / 17 experts; entrées différentes et, pour pQscaled, Q=q/alpha avec mise à l’échelle des résidus/BC. Adaptation régionale possible mais véritable différence de formulation. |
| 48 reprises du champ avec ci neuf et préfit, contre 2 reprises champ+ci avec champ figé | Changement de méthode d’optimisation et d’initialisation | CONFIRMÉ documentaire : les variables mises à jour et les étapes diffèrent. Les BASE restent non certifiés binairement. |
| Supervision Gamma présente dans les N3 finaux et absente des 48 autres phases finales | Changement de supervision et d’objectif | CONFIRMÉ. Ne pas extrapoler l’absence de Gamma à toute la généalogie des 48 sans leurs phases primaires. |

## Les deux groupes de phase finale

| Élément | 48 experts hors N3 | N3_LOW et N3_HIGH |
| --- | --- | --- |
| Entrée | Champ primaire préentraîné | Champ et ci repris du BASE propre à chaque N3 |
| Réseau ci | Neuf; préfit 3 000 pas | Repris; préfit 0 |
| Champ pendant la phase finale | Optimisé conjointement avec ci | LR champ=0; poids figés numériquement |
| LR champ / ci | 5e−5 / 2e−4 | 0 / 5e−5 |
| w_ci | 1 000 | 5 |
| Gamma final | Absente | w_gamma=999.648886885917, 10 ancres par N3, 97 points par profil |
| Durée finale | 18 000 à 45 000 epochs, selon expert | 1 000 epochs |
| Spectral | CSV propre à chaque expert | 22 ancres par N3, dont 12 ajouts denses hors N340 canonique |

Les deux N3 ont entre eux le même schéma final déclaré, avec des domaines, ancres, BASE et trajectoires distincts. L’origine du BASE HIGH ne peut pas être déduite de celle du LOW.

La valeur Gamma peut rester constante lorsque le champ est figé. Elle n’est pas pour autant démontrée sans effet sur la trajectoire ci : le snapshot conserve les gradients du champ et applique un clipping global, susceptible de modifier l’échelle des gradients ci. Ce mécanisme est une inférence de code, pas une mesure d’effet réalisée ici.

## Conclusion de certification

**Sont prévues explicitement au niveau des fichiers :** les adaptations de domaines/grilles et les valeurs locales inscrites dans les launchers/configurations. **N’est pas démontré :** un protocole a priori unique justifiant systématiquement tous les budgets, architectures et pondérations. Il serait excessif de classer ces réglages comme erreurs, mais aussi de les appeler tous « adaptations prévues » sans réserve.

**Sont de véritables différences méthodologiques :** les trois représentations du champ et la séparation 48 reprises avec préfit/conjoint contre 2 reprises des deux branches avec champ figé, densification spectrale et Gamma. Ces changements sont observés; l’archive ne démontre pas à elle seule leur caractère planifié ou improvisé. Le score global mesure cet atlas hétérogène; il n’isole pas l’effet de chaque différence.

Sources locales : [matrice des 50 experts](EXPERT_PROTOCOL_COMPARISON.tsv), [variations complètes](ALL_RECORDED_PARAMETER_VARIATIONS.tsv), [arguments primaires explicites](PRIMARY_STAGE_EXPLICIT_PARAMETERS.tsv), [divergences détaillées](TRAINING_DIVERGENCES.md), [protocole et équations](GLOBAL_TRAINING_PROTOCOL.md), [preuves du master par expert](../audit/MASTER_PER_EXPERT_EVIDENCE.tsv). Aucun paramètre de remplacement n’est proposé.

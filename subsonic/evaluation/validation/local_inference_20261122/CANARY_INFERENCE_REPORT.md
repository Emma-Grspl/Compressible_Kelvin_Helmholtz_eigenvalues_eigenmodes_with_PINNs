# Rapport des inférences canaris

Statut : **PASS**

## P1/P2

- `P1 physics_only seed=1234 alpha=0.5` : **PASS**, ci=0.2525324821472168, prédiction figée=0.2525324821472168, delta=0.
- `P2 physics_only seed=1234 alpha=0.52` : **PASS**, ci=0.22700837254524231, prédiction figée=0.22700837254524231, delta=0.
- `P2 hybrid seed=1234 alpha=0.52` : **PASS**, ci=0.25051447749137878, prédiction figée=0.25051447749137878, delta=0.

Les métriques modales P1/P2 sont `NOT_TESTED` : la source historique normalisée V2 n'est pas présente localement ; aucune implémentation scientifique de substitution n'a été utilisée.

## P3

- `T2000_0000` → `HM2_NEUTRAL2` (pq_etaaware) : **PASS**, ci=0.063452045105928265, décision six seuils=True, écart numérique maximal aux métriques figées=1.11e-15.
- `T2000_0001` → `VLOW_MOD_QSCALED` (pQscaled) : **PASS**, ci=0.675990672198167, décision six seuils=True, écart numérique maximal aux métriques figées=3.33e-16.
- `T2000_0002` → `HIGH_LOWM_COMPACTY` (pq_legacy) : **PASS**, ci=0.2841338298921835, décision six seuils=True, écart numérique maximal aux métriques figées=2.22e-16.

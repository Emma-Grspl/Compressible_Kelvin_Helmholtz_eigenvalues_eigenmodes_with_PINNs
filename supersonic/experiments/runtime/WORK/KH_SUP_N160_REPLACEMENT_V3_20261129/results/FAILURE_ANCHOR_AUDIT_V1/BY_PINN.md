# N160 hybride — échecs spectraux et modaux par PINN (S8 provisoire)

| PINN | Variante | N | Spectral seul | Modal seul | Les deux | Modal inconnu | Réussites conjointes | S5 échecs totaux | Ancres actives |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| PINN_01 | N120_COMPOSITE | 38 | 21 | 0 | 4 | 0 | 13 | 25 | 15 |
| PINN_02 | N120_COMPOSITE | 32 | 9 | 8 | 0 | 5 | 10 | 13 | 20 |
| PINN_10 | N120_COMPOSITE | 61 | 15 | 0 | 0 | 1 | 45 | 15 | 12 |
| PINN_07 | N160 | 178 | 14 | 0 | 0 | 4 | 160 | 16 | 28 |
| PINN_04 | N120_COMPOSITE | 27 | 14 | 0 | 0 | 0 | 13 | 14 | 16 |
| PINN_13 | N120_COMPOSITE | 271 | 9 | 0 | 0 | 2 | 260 | 9 | 13 |
| PINN_05 | N120_COMPOSITE | 49 | 8 | 0 | 0 | 1 | 40 | 8 | 19 |
| PINN_12 | N120_COMPOSITE | 115 | 8 | 0 | 0 | 0 | 107 | 8 | 9 |
| PINN_15 | N120_COMPOSITE | 153 | 8 | 0 | 0 | 0 | 145 | 8 | 7 |
| PINN_09 | N120_COMPOSITE | 231 | 7 | 0 | 0 | 0 | 224 | 7 | 14 |
| PINN_06 | N160 | 176 | 5 | 0 | 0 | 1 | 170 | 6 | 31 |
| PINN_08 | N120_COMPOSITE | 153 | 5 | 0 | 0 | 1 | 147 | 5 | 17 |
| PINN_14 | N120_COMPOSITE | 235 | 4 | 0 | 0 | 1 | 230 | 4 | 14 |
| PINN_11 | N120_COMPOSITE | 56 | 3 | 0 | 0 | 0 | 53 | 3 | 14 |
| PINN_03 | N120_COMPOSITE | 6 | 2 | 0 | 0 | 0 | 4 | 2 | 20 |
| PINN_17 | N120_COMPOSITE | 112 | 1 | 0 | 0 | 0 | 111 | 1 | 10 |
| PINN_16 | N120_COMPOSITE | 107 | 0 | 0 | 0 | 0 | 107 | 0 | 13 |
| **TOTAL** | — | **2000** | **133** | **8** | **4** | **16** | **1839** | **144** | — |

**Notes :** les 16 « modal inconnu » se décomposent en 9 succès S5 et 7 échecs S5. Les « échecs spectraux totaux » comprennent ces 7 échecs S5 dont le statut modal reste inconnu.
Les critères modaux S8 sont provisoires. REF2000 est un jeu de développement.

**Ancres :** 160 triplets classiques uniques produits, mais **152 triplets uniques effectivement utilisés** dans cet atlas hybride : N160 pour PINN_07/06 (+16 chacun) et N120 pour tous les autres. Les huit nouvelles ancres de PINN_01 ne sont pas utilisées par le checkpoint retenu.
PINN_02 utilise des enfants H2 dans le composite ; le tableau principal donne la distribution des ancres du parent N120 (20 uniques), pas celle des enfants.

## PINN_02 : ancres des enfants H2

| Enfant | Ancres complètes | Échecs spectraux | Échecs modaux seuls | Échecs conjoints | Modal inconnu |
|---|---:|---:|---:|---:|---:|
| H2_CHILD_A | 12 | 9 | 8 | 0 | 5 |
| H2_CHILD_B | 14 | 4 | 0 | 0 | 0 |

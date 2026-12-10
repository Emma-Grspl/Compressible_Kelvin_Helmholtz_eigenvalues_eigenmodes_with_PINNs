# Section 4.1 P1/P2 - limites et points non résolus

Date : 2026-11-25  
Statut global : aucun blocage restant pour le brouillon de publication ; les limites scientifiques ci-dessous encadrent toujours la portée des formulations.

## 1. Sélection historique mixte

Le mécanisme de sélection autorisait deux types de candidats : perte totale aux epochs ordinaires et score classique composite aux epochs d'audit. Les quinze gagnants finaux proviennent de la première catégorie. L'intention historique exacte de cette comparaison directe entre métriques hétérogènes n'est pas documentée au-delà du code.

Conséquence rédactionnelle : ne pas présenter le mécanisme général comme une validation purement indépendante ou comme un early stopping fondé exclusivement sur la perte. La phrase certifiée du rapport principal décrit exactement ce qui s'est produit.

## 2. Réemploi des références classiques

La grille spectrale finale P2 est incluse dans la grille d'audit spectral utilisée pendant l'entraînement, et les références appartiennent à la même famille de shooting. Les diagnostics modaux finaux sont calculés par un validateur distinct, mais l'ensemble n'est pas un test externe aveugle.

Conséquence : les huit valeurs non ancres peuvent être décrites comme « not directly used as supervision anchors », pas comme un jeu indépendant ou strictement hors échantillon.

## 3. Absence d'ablation spectrale/modale

P2 hybride ajoute simultanément les deux termes supervisés. Aucun protocole spectral-only ou modal-only apparié n'est archivé dans le périmètre final.

Conséquence : l'amélioration est attribuable au protocole combiné, sans séparation causale de la contribution de chaque terme.

## 4. Portée statistique

Les expériences utilisent cinq graines. Les agrégats sont descriptifs ; aucun plan d'inférence, intervalle de confiance ou test pré-enregistré n'est disponible. Les comptages appariés et différences moyennes ne doivent pas être présentés comme des tests d'hypothèse.

## 5. Métriques historiques non interchangeables

Certaines figures et tables historiques utilisent des checkpoints terminaux, l'epoch 10 000 ou d'anciennes définitions de pression. Elles ne sont pas interchangeables avec les métriques du validateur final des `model_best.pt`.

Assets à exclure d'une affirmation finale `model_best` sans régénération dédiée :

- `figures/supplementary/p2_anchor_influence.pdf`, fondé sur un résumé terminal historique ;
- `figures/supplementary/p1_physics_diagnostics.pdf`, généré à partir de diagnostics à l'epoch 10 000.

## 6. Présentation graphique P2 dépôt

La variante article `figures/article/p2_best_spectral_branches_article.pdf` place désormais une légende commune sur deux lignes sous les panneaux, sans recouvrir les labels d'axe $\alpha$. La variante dépôt avec titre utilise une légende commune sur une ligne sous les panneaux.

Le rendu des deux PDF et des deux PNG a été inspecté après régénération : aucun chevauchement, texte coupé ou élément de légende dans les zones de données n'a été observé. L'empreinte scientifique avant/après est identique. Ce point est **RESOLVED**.

## 7. Libellé P1

La légende graphique P1 emploie « Closest trajectory value ». L'axe exprime une erreur absolue et la légende TeX certifiée précise qu'il s'agit du minimum d'erreur spectrale enregistré. Une future retouche pourrait remplacer ce libellé par « Minimum trajectory error », sans changer le contenu scientifique.

## 8. Portée paramétrique

P1 porte sur un seul point, (M=0.5,\alpha=0.5). P2 porte sur (M=0.5) et (\alpha\in[0.1,0.8]). Aucune conclusion n'est certifiée hors de ces domaines, ni pour un autre profil de base.

## 9. État de résolution des lacunes antérieures

Résolu dans le présent audit :

- code exact de l'entraîneur, du modèle et du résidu retrouvé ;
- critère de sélection reconstitué ;
- epoch exacte des quinze checkpoints identifiée ;
- agrégats appariés P2 calculés à partir des 115 lignes figées ;
- population non-ancre explicitement séparée ;
- figures article P1/P2 rendues et inspectées.

Non résolu par conception expérimentale, et non par absence de fichier :

- absence d'ablation spectral-only/modal-only ;
- absence de jeu externe aveugle ;
- absence d'inférence statistique au-delà des cinq graines.

## 10. Décision

Décision actuelle : **READY FOR PUBLICATION DRAFT**. Les limites restantes sont compatibles avec un brouillon si le manuscrit emploie les définitions, populations et formulations certifiées. Elles deviendraient bloquantes seulement pour une affirmation plus forte d'indépendance, de causalité séparée ou d'impossibilité intrinsèque des PINNs physics-only.

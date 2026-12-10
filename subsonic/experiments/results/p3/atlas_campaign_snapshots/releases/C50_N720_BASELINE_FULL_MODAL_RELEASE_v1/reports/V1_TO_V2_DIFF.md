# Différences v1 → v2

V2 est une copie versionnée des fichiers réels de v1, modifiée en place dans son propre dossier. Aucun générateur historique de baseline n’a été relancé. Le dossier v1 original, son ZIP et ses caches sont seulement lus; leur inventaire avant/après est contrôlé séparément.

## Changements autorisés de protocole

Les seules valeurs d’entraînement modifiées sont les quatre budgets PRIMARY/JOINT de N3_LOW et N3_HIGH : null → 30 000. La provenance précise la décision nouvelle par analogie avec NEUTRAL3_LOWM. Toutes les autres valeurs des 50 configurations sont vérifiées inchangées, notamment les trois familles 17/24/9, capacités, domaines, seeds, collocation, coûts, LR, optimiseurs et schedulers. Les budgets standard N3 ne sont plus des inconnues; les conditions de release et de labels restent bloquantes.

## Adaptation et intégration

Ajout d’un adaptateur déterministe et sans solveur pour le schéma réel JSON + six tableaux NPZ. Il conserve ci_modal_solver comme ci associé au mode, les autres estimations spectrales, les coordonnées et les statuts d’origine. Les tableaux ne sont pas recalculés. Les références brutes restent aux chemins existants; les copies adaptées sont écrites dans des snapshots nouveaux sous v2.

Le loader TRAIN lit seulement un snapshot TRAIN explicitement accepté et épinglé. Il vérifie ses hashes et ceux des originaux sous le répertoire TRAIN existant. Le programme scellé possède un adaptateur séparé, inaccessible aux imports du training, et n’ouvre les données qu’après gel de l’atlas final. L’évaluation finale reçoit le nom de son snapshot scellé accepté.

Un outil distinct peut enregistrer des décisions scientifiques **fournies extérieurement**, une par ID et liées aux hashes examinés. Il ne déduit aucune acceptation des statuts provisoires et ne modifie aucun statut original. Aucun manifeste d’acceptation réel n’a été créé durant cette mission.

## Renforcement nécessaire de la filiation

La vérification des reçus de checkpoints était locale à l’étape dans `verify_stage`; un contrôle de prédécesseur existait dans le validateur séparé. V2 vérifie aussi récursivement PRIMARY → PREFIT → JOINT au moment de chaque reprise. Un reçu avec un hash de parent incorrect ou un parent modifié échoue, avant le chargement des tenseurs. Ce changement n’altère ni les états optimisés ni les hyperparamètres.

## Preuves et limites des essais

La revue externe de v1 (15 tests PyTorch et pas synthétiques sur cinq experts) est consignée comme information fournie par l’utilisateur. Son rapport et son environnement ne sont pas localement disponibles. Les tests locaux v2 ajoutent adaptation, conservation des statuts/tableaux, reproductibilité, rejet des erreurs/doublons, approbation explicite, filiation et comparaison des 50 configs.

Les cinq fichiers de l’essai d’adaptateur sont **synthétiques**, produits par les fonctions réelles de sérialisation et de construction de payload du producteur retrouvé, avec solveurs remplacés par des fonctions de test. Aucun solveur classique ni pas d’optimisation n’a été exécuté. Cela vérifie le schéma réel, mais ne remplace pas un essai sur les cinq pilotes Jean Zay manquants.

Les anciens audits et rapports v1 sont conservés sous `provenance/version_history/v1/`; ils constituent un état antérieur, pas les conclusions actives de v2. Un nouveau lock et un manifeste de livraison décrivent les fichiers actuels. Les divergences complètes par fichier figurent dans `audits/V1_V2_FILE_DIFF.tsv`.

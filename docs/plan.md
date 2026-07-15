# Plan — Défi IA 2019 (Fake News Detection), version "état de l'art à jour"

Statut : **plan validé dans son principe ; reste à coder (Palier 0 en premier).**
Dataset et stratégie de calcul détaillés dans [dataset.md](dataset.md) et [compute_strategy.md](compute_strategy.md).
Pour l'exhaustif (hypothèses, techniques, feuille de route priorisée), voir **[playbook.md](playbook.md)** —
c'est le document maître. Pour reprendre dans une nouvelle session : **[handoff.md](handoff.md)**.

## Objectif

Battre la solution originale (placement d'il y a 7 ans) en exploitant à la fois :
- le **contenu textuel** des 240 articles (193 train / 47 test),
- le **contexte social** (graphe user-user + diffusion news-user) — c'est le signal le moins exploitable
  "à la main" et probablement la plus grosse marge de progrès par rapport à une solution 2019 texte-only.

Métrique officielle : **F1** sur la classe "fake" (class=1).

## Protocole d'évaluation (avant tout modèle)

Avec seulement 193 exemples labellisés, un simple train/val split est trop bruité pour comparer des modèles
fiablement.
- **Stratified K-Fold (k=5), répété (ex. 5x5)**, moyenne + écart-type du F1 reporté à chaque étape.
- Attention à la **fuite d'information via le graphe** : un utilisateur peut avoir partagé plusieurs news du
  train ET du test — les features de graphe doivent être calculées sans utiliser le label des news (le
  graphe lui-même est non supervisé, donc pas de fuite de label, mais on vérifiera qu'aucune feature ne
  regarde en avant sur les IDs de test).
- Un seul jeu de features "gelé" par fold pour comparer les modèles à armes égales.

## Étape A0 — EDA (FAIT ✅)

Voir [eda_findings.md](eda_findings.md). Conclusions : fuite d'ID (soumission-trophée ≈ 1.0, ID banni comme
feature), signal social seul ≈ 0.92 F1 (baseline honnête à battre), pont transductif fort. La suite du plan
vise à **battre 0.92 F1 sans utiliser l'ID**, en mesurant chaque modèle contre l'oracle règle-ID.

## Étape A — Baselines classiques, en local (CPU)

Reproduire proprement une base de comparaison avant d'essayer de faire mieux :
- **Texte seul** : nettoyage minimal, TF-IDF (word + char n-grams) → Régression logistique / Linear SVM.
- **Graphe seul** : features "à la main" par news (nb de partages, nb d'utilisateurs uniques ayant partagé,
  degré moyen/max des partageurs dans UserUser, PageRank, coefficient de clustering, etc.) → gradient boosting
  (LightGBM/XGBoost).
- Objectif : avoir un chiffre de référence solide (F1 en CV) pour chaque source d'info séparément.

## Étape B — Fusion classique, en local (CPU)

- Concaténation des features texte (TF-IDF réduit ou embeddings statiques légers type FastText/Word2Vec
  pré-entraînés) + features de graphe dans un seul modèle gradient boosting.
- Sélection de features / régularisation vu le peu d'exemples (193).
- C'est la première étape où on s'attend à dépasser nettement une solution texte-only "2019".

## Étape C — Texte moderne (transformer), calcul distant (Kaggle GPU)

Avec seulement 193 exemples, un fine-tuning naïf d'un gros transformer va overfitter. Approches à comparer :
1. **Embeddings gelés d'un encodeur de phrases moderne** (type e5/gte/bge, "large" si le GPU le permet) +
   classifieur léger (logreg/MLP) — souvent très compétitif à si peu de données, coût GPU minime.
2. **Fine-tuning léger** d'un encodeur (RoBERTa/DeBERTa-v3 base) avec LoRA + régularisation forte + CV répétée,
   pour voir si le fine-tuning apporte un gain réel par rapport aux embeddings gelés.
3. **Zero/few-shot via un LLM instruct** (prompété directement sur le texte de l'article) comme référence
   "état de l'art" alternative, à comparer aux approches 1/2 plutôt qu'à exclure d'office.
- Sortie : un score/embedding par article, réutilisable en entrée de l'étape E.

## Étape D — Graphe (GNN), calcul distant (Kaggle GPU)

Construction d'un graphe hétérogène : nœuds `news` et `user`, arêtes `user→user` (follow) et `news↔user`
(diffusion, pondérée par nb de partages). Entraînement d'un GNN (GraphSAGE/GAT, ou un modèle hétérogène type
HGT) pour produire un embedding par news qui capture la structure de propagation — c'est l'équivalent moderne
de l'approche "Tri-Relationship" citée dans le brief original du challenge.
- Comparaison à l'étape A "graphe seul" (features à la main) pour vérifier que le GNN apporte réellement
  quelque chose au-delà des features manuelles.

## Étape E — Fusion finale & soumission

- Stacking/ensembling des sorties de B, C, D (au minimum une moyenne pondérée optimisée en CV, au mieux un
  méta-modèle simple).
- Calibration du seuil de décision pour le F1 (le seuil optimal F1 n'est pas forcément 0.5).
- Génération du fichier de soumission au format attendu (`doc,class`), sanity checks (mêmes IDs que
  `random_submission.txt`, distribution de classes plausible).

## Architecture technique (déjà en place, indépendante de la validation du plan ci-dessus)

```
data/original/   zips sources, intouchés
data/raw/        données décompressées, nettoyées (pas de __MACOSX)
docs/            brief original + dataset.md + ce plan + compute_strategy.md
src/defi_ia/     package Python : data / features / text / graph / models / eval / remote
remote/          scripts d'orchestration Kaggle (push/poll/pull) — étapes C/D
notebooks/       exploration ponctuelle
outputs/         modèles entraînés + soumissions
```

## Risques identifiés

- **Overfitting** : 193 exemples train → toute étape doit reporter un F1 en CV répétée, jamais un seul split.
- **Variance de la métrique** : sur un test de 47 docs, l'écart entre deux bons modèles peut être dû au
  bruit — on gardera un oeil sur l'écart-type de la CV plutôt que sur un seul nombre.
- **Dépendance à Kaggle pour C/D** : si le quota GPU pose problème en pratique, bascule PC perso (SSH) déjà
  documentée dans compute_strategy.md.

---
**En attente de ta validation avant d'attaquer le code (étape A en premier).**

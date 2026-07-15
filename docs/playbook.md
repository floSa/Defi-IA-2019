# Playbook — maximiser le F1 au leaderboard (Défi IA 2019, Fake News)

Document maître. Objectif unique : **pousser le score F1 le plus haut possible** sur le classement, de façon
robuste (pas un coup de chance sur le public LB). Écrit pour être exhaustif : on répertorie *tout* ce qui a du
sens sur ce dataset précis, avec pour chaque item l'impact attendu, l'effort, et le « pourquoi ici ».

Lié à : [dataset.md](dataset.md) (chiffres du dataset), [plan.md](plan.md) (déroulé A→E),
[compute_strategy.md](compute_strategy.md) (où tourne le GPU).

> **⚠️ Lire d'abord [eda_findings.md](eda_findings.md).** L'EDA a révélé (a) une **fuite d'ID** qui donne une
> soumission quasi-parfaite mais sans intérêt ML → **l'ID est banni comme feature** dans tout ce playbook ;
> (b) un **signal social seul ≈ 0.92 F1** = la vraie baseline à battre. Bonus : la règle-ID sert d'**oracle**
> pour estimer le F1-test de nos modèles honnêtes sans soumettre. Les hypothèses H1/H2/H4/H6/H7 sont déjà
> tranchées (voir §16).

Légende impact/effort : ⭐⭐⭐ fort / ⭐⭐ moyen / ⭐ faible. 🕒 = effort.

---

## 0. Les 5 réalités qui dominent TOUT le reste

Avant toute technique, quatre faits contraignent chaque décision. Les ignorer = illusion de progrès.

1. **Micro-dataset : 193 train / 47 test.** Le F1 sur 47 docs est *extrêmement* bruité. 1 doc mal classé ≈
   1.5–4 pts de F1. Toute comparaison de modèles doit passer par une **CV répétée** (mean ± std), jamais un
   seul split ni le score public. La std de la CV est aussi importante que la moyenne.
2. **Cadre transductif.** Les IDs de test sont connus *et* le graphe social relie articles train ↔ test via
   les utilisateurs partagés. On a donc le droit d'exploiter la structure du test (pas ses labels) →
   label propagation, GNN transductif, co-training. C'est un levier majeur, pas de la triche.
3. **Deux vues quasi-indépendantes : contenu (texte) + contexte social (graphe).** C'est le cadre canonique
   du **multi-view learning / co-training**. Le dataset est littéralement conçu pour ça (papier TriFN cité
   dans le brief).
4. **Leaderboard minuscule.** Le split public/privé porte sur ~47 docs → un public LB probablement de
   ~20–25 docs, donc du bruit pur. **Overfitter le public LB est le piège n°1.** On sélectionne les modèles
   à la CV, on utilise le LB seulement comme sanity-check grossier + estimation de prévalence.
5. **Classes équilibrées (96/97).** Pas de problème de déséquilibre ; l'accuracy et le F1 sont proches, mais
   on optimise et on seuille *spécifiquement* pour le F1 de la classe fake.

> Principe directeur : **des features fortes + des modèles simples et régularisés + un ensembling robuste**
> battront presque toujours un gros réseau entraîné from scratch à cette échelle.

---

## 1. Protocole d'évaluation (la fondation — à bâtir en premier, avant tout modèle)

Si cette partie est bâclée, tout le reste est du bruit. C'est la première chose à coder (étape A0).

| Élément | Détail | Impact |
|---|---|---|
| **Repeated Stratified K-Fold** | k=5, répété 5–10× avec seeds différentes. On reporte **mean ± std** du F1. | ⭐⭐⭐ |
| **Nested CV** | Boucle interne pour choisir les hyperparamètres, externe pour estimer la perf. Évite l'optimisme de sélection sur si peu de données. | ⭐⭐ |
| **OOF predictions** | Sauvegarder les prédictions out-of-fold de *chaque* modèle → base du stacking ET du réglage de seuil. À industrialiser dès le début. | ⭐⭐⭐ |
| **Seed averaging** | Moyenner plusieurs seeds pour chaque modèle stochastique : réduit la variance d'estimation. | ⭐⭐ |
| **Adversarial validation** | Classifieur train vs test sur les features. Si AUC ≫ 0.5 → shift de distribution à corriger (features à éviter, ou reweighting). | ⭐⭐ |
| **Fuite via le graphe** | Le graphe est non supervisé (pas de fuite de label en soi), MAIS toute feature « collaborative » utilisant les labels train (ex. fake-propensity d'un user) DOIT être calculée en **leave-one-fold-out** pour ne pas fuiter. Règle d'or : les features label-dépendantes se recalculent *dans* chaque fold. | ⭐⭐⭐ |
| **Simulation de variance LB** | Bootstrap sur les OOF pour estimer l'écart-type du F1 sur 20–47 docs → savoir quel écart de score est significatif vs bruit. | ⭐⭐ |
| **Un seul jeu de folds gelé** | Mêmes folds (mêmes seeds) pour tous les modèles → comparaisons à armes égales et OOF empilables. | ⭐⭐⭐ |

---

## 2. EDA / data understanding à faire absolument (avant de modéliser)

Petites vérifs à fort rendement — certaines peuvent débloquer des points « gratuits ».

- [ ] **Overlap utilisateurs train/test** dans newsUser : combien de users partagent à la fois des news
      train et test ? (mesure la force du pont transductif — si élevé, la voie graphe/collaborative est reine).
- [ ] **Doublons / quasi-doublons de texte** entre train et test (MinHash / cosine TF-IDF > 0.9). Un article
      test quasi-identique à un train labellisé = label quasi-certain. Fréquent sur les scrapes de fake news.
- [ ] **Fuite d'ordre des IDs** : les labels sont-ils corrélés à l'ID de la news (blocs contigus, parité,
      plage) ? À vérifier, parfois un artefact de construction du dataset donne des points gratuits.
- [ ] **Distribution des degrés** (users, news), **densité de la projection news-news**, présence de
      **super-spreaders** (users partageant énormément).
- [ ] **Signaux de style bruts** dans le texte : présence de « SHARE THIS / X SHARES », CAPS, « IMPEACH »,
      appels à l'action, URLs, noms de sources/domaines (l'exemple vu en contient → potentiel fort).
- [ ] **Longueur des docs** (troncature nécessaire pour transformers ? MIL sur chunks ?).
- [ ] **Langue / encodage** : tout est-il bien en anglais, encodage propre ?
- [ ] **Adversarial validation** train vs test (cf. §1).

---

## 3. Inventaire du signal (ce que chaque source apporte)

| Source | Volume | Signal probable | Exploitation |
|---|---|---|---|
| **Texte des news** | 240 docs, ~830 mots | Style/émotion/clickbait, sujet, entités, source | §4, §6 |
| **newsUser (diffusion)** | 32 791 triplets, biparti news↔user | **Qui partage quoi** → signal collaboratif (users « fake-affines »), similarité news-news via users communs | §5, §7 |
| **UserUser (follow)** | 574 744 arêtes, 23 865 users | Communautés, homophilie, propagation, centralité des spreaders | §5, §7 |

Hypothèse de travail forte : **le signal collaboratif de newsUser est probablement le plus rentable** (cf. H2
en §16). Les fake news se propagent via des communautés d'utilisateurs récurrentes.

---

## 4. Features & modèles TEXTE

### 4.1 Classique (baseline solide, CPU, à faire en premier)
- **TF-IDF** word (1–2 grams) + **char n-grams** (3–5) — les char-grams capturent le style/typos, très
  robustes en petit régime. ⭐⭐⭐ 🕒 faible.
- Modèles : **Logistic Regression (L2/ElasticNet)**, **Linear SVM**, **Complement/Multinomial NB**,
  **SGDClassifier**. Linéaire = roi ici. ⭐⭐⭐
- Réduction : **TruncatedSVD (LSA)** avant modèle non-linéaire si besoin.

### 4.2 Features stylométriques / méta (souvent décisives sur la fake news)
Concaténables dans un GBM ou un linéaire :
- Ratio de MAJUSCULES, densité de `!`/`?`, longueur moyenne des phrases, **lisibilité** (Flesch, LIX, ARI).
- **Sentiment & émotion** : VADER, lexique NRC (colère, peur, dégoût — marqueurs de fake). ⭐⭐
- **Lexique clickbait / sensationnalisme**, hedging, superlatifs, pronoms 1re/2e personne.
- **Appels à l'action** (« SHARE », « SUBSCRIBE », « IMPEACH »), compteurs de partages en clair (« 16.8k
  SHARES ») — potentiellement très discriminant, à traiter comme feature booléenne/numérique. ⭐⭐⭐
- **NER** (spaCy) : nb d'entités, ratio PERSON/ORG/GPE, présence de figures politiques.
- **Source / domaine / URL** si présents dans le texte (souvent le prédicteur n°1 en fake news). ⭐⭐⭐
- **Topic models** (LDA / NMF) → proportions de topics comme features. ⭐

### 4.3 Embeddings pré-entraînés (gelés) + tête légère — sweet spot GPU
- **Sentence embeddings modernes** (e5-large / bge-large / gte-large, ou nomic) → moyenne/[CLS] → **LogReg /
  MLP léger**. Très compétitif à 193 exemples, coût GPU minime, pas d'overfit de fine-tuning. ⭐⭐⭐ 🕒 faible.
- Docs longs : encoder par **chunks** (paragraphes) puis pooling (mean/max/attention) — voir MIL en §8.
- **Embeddings statiques** (fastText/GloVe) pooled : baseline légère CPU. ⭐

### 4.4 Fine-tuning transformer (avec précautions anti-overfit)
- **DeBERTa-v3 / RoBERTa base** + **LoRA** + régularisation forte (dropout élevé, weight decay, early stop
  sur CV), **head-only puis dégel progressif**. Comparer *honnêtement* aux embeddings gelés — souvent le
  fine-tuning ne gagne pas à cette taille (hypothèse H5). ⭐⭐ 🕒 moyen.
- **Longformer / BigBird** si la longueur (>512 tokens) fait perdre trop d'info.
- **Domain-adaptive pretraining** (MLM sur les 240 articles + éventuellement corpus externe) avant
  fine-tuning. ⭐⭐

### 4.5 LLM (état de l'art 2026)
- **Zero/few-shot** avec un LLM instruct fort : prompt « cet article est-il une fake news ? » + rationale.
  Sert de modèle de base ET de feature. ⭐⭐
- **LLM comme extracteur** : embeddings LLM, ou **rationales structurées** (score de sensationnalisme,
  vérifiabilité des claims, ton) transformés en features numériques. ⭐⭐
- **Retrieval-augmented** : vérifier les claims contre une base de connaissances / recherche → feature de
  « vérifiabilité ». ⭐ 🕒 élevé.
- **Fine-tuning LoRA d'un petit LLM** sur la tâche. ⭐ 🕒 élevé (risque overfit).

---

## 5. Features & modèles GRAPHE (hand-crafted — souvent le meilleur rapport impact/effort)

### 5.1 Features par news depuis newsUser (diffusion)
- **n_shares total**, **n_users uniques**, stats de la distribution des partages (max, entropie, gini).
- Propriétés des **users partageurs** agrégées à la news : leur degré de follow (in/out), leur PageRank,
  leur coefficient de clustering → moyenne/max/somme sur les partageurs. ⭐⭐

### 5.2 Signal COLLABORATIF (⭐⭐⭐ — probablement le levier n°1)
- **Fake-propensity par user** : fraction des news *train* qu'il a partagées qui sont fake. Agrégée à chaque
  news test (moyenne pondérée par nb de partages) → prédicteur très fort. **Impératif : calcul
  leave-one-fold-out** pour éviter la fuite (cf. §1). ⭐⭐⭐
- **Projection news-news** (deux news reliées si elles partagent des users, poids = nb users communs) →
  **kNN vote** / **label propagation** sur ce graphe (voir §6.2). ⭐⭐⭐
- Variantes : normalisation type Jaccard/cosine sur les ensembles d'users, pondération TF-IDF inverse par
  popularité du user (un user qui partage tout = peu informatif).

### 5.3 Features depuis UserUser (follow)
- **Détection de communautés** (Louvain/Leiden) → **fakeness moyenne de la communauté** des partageurs
  d'une news (leave-one-fold-out). ⭐⭐
- **Centralités** (PageRank, betweenness, eigenvector, k-core) des users, agrégées par news. ⭐
- **Homophilie** : les partageurs d'une news sont-ils densément connectés entre eux ? (densité du sous-graphe
  induit) — marqueur de propagation coordonnée. ⭐⭐
- Détection de **comportements coordonnés / bots** (users aux patterns de partage quasi-identiques). ⭐

### 5.4 Modèle
- Toutes ces features → **LightGBM / XGBoost** (gère non-linéarités + interactions) et un **linéaire**
  régularisé en parallèle (diversité pour l'ensemble). ⭐⭐⭐

---

## 6. Apprentissage de représentations sur le graphe

### 6.1 Node embeddings non supervisés
- **node2vec / DeepWalk** sur UserUser → embeddings users → agrégés par news. ⭐⭐
- node2vec sur le **graphe biparti** news-user → embeddings directs des news. ⭐⭐
- **Spectral / Laplacian eigenmaps**, **LINE**. ⭐

### 6.2 Label propagation / spreading (transductif, ⭐⭐⭐, effort faible — à faire tôt)
- Propager les labels train sur la **projection news-news** (§5.2). Simple, rapide, exploite pleinement le
  cadre transductif. Souvent une baseline étonnamment forte sur ce type de dataset. ⭐⭐⭐ 🕒 faible.
- **Belief propagation / GNN de propagation** (variantes de LinBP) sur le graphe hétérogène.

### 6.3 GNN (état de l'art graphe — étape D)
- **Graphe hétérogène** : nœuds `news` + `user` ; arêtes `user→user` (follow) et `news↔user` (diffusion,
  pondérée). Node features news = embedding texte (§4.3) → **GNN multimodal** (fusionne texte + structure
  d'un coup, très puissant ici). ⭐⭐⭐
- Architectures : **R-GCN**, **HGT** (hétérogène), **GraphSAGE**, **GAT**. Classification transductive des
  nœuds news.
- Anti-overfit (graphe petit) : 2 couches max, hidden dim modeste, dropout/DropEdge, weight decay, early
  stopping sur CV. ⭐⭐
- À comparer honnêtement aux features graphe faites main (§5) : le GNN doit prouver qu'il apporte au-delà.

---

## 7. Fusion multimodale (texte + graphe)

| Stratégie | Description | Impact |
|---|---|---|
| **Early fusion** | Concaténer features texte + graphe → un seul GBM / linéaire. Simple, fort. | ⭐⭐⭐ |
| **Late fusion / blend** | Moyenne (pondérée, optimisée en CV) des probas des modèles texte et graphe. Robuste. | ⭐⭐⭐ |
| **Stacking** | OOF de tous les modèles → méta-modèle **simple** (LogReg). Attention à ne pas sur-empiler (tiny data). | ⭐⭐ |
| **Co-training** | Vue texte ↔ vue graphe : chacune pseudo-labellise les exemples test où elle est confiante pour l'autre. Fit *naturel* du dataset. | ⭐⭐ |
| **GNN multimodal** | Texte comme node features du GNN (cf. §6.3). Fusion apprise. | ⭐⭐⭐ |

---

## 8. Semi-supervisé / transductif (exploiter les 47 docs de test — sans leurs labels)

- **Label propagation** (cf. §6.2) — le plus simple et le plus sûr. ⭐⭐⭐
- **Self-training / pseudo-labeling** : entraîner, prédire le test, ré-entraîner sur les prédictions
  confiantes. Contrôler la dérive (seuil de confiance haut, quelques itérations). ⭐⭐
- **Co-training** (§7) : particulièrement adapté (deux vues). ⭐⭐
- **Transductive SVM (S3VM)**. ⭐
- **Consistency regularization / UDA** : forcer des prédictions stables sous augmentation (back-translation)
  sur le test non labellisé. ⭐ 🕒 élevé.
- **Multiple Instance Learning (MIL)** pour les docs longs : chaque doc = sac de chunks, label au niveau du
  sac → pooling par attention. Aussi une forme d'augmentation. ⭐⭐

---

## 9. Data augmentation (combattre les 193 exemples)

- **Back-translation** (EN→FR→EN, EN→DE→EN) : paraphrases préservant le label. ⭐⭐
- **Paraphrase LLM** (température modérée) : plus riche que la back-translation. ⭐⭐
- **EDA** (synonym replace / random swap/delete) — prudence, peut casser le style qui *est* le signal. ⭐
- **Chunk sampling** : un doc long → plusieurs sous-documents (paragraphes) = plus d'exemples + MIL (§8). ⭐⭐
- **Mixup / manifold mixup sur embeddings** : interpolation d'embeddings + labels. ⭐
- **Nlpaug** (insertion contextuelle BERT). ⭐

Toujours : augmentation **dans le fold train uniquement**, jamais dans la validation.

---

## 10. Données externes & transfert (si le règlement l'autorise — à vérifier)

- **Pré-entraînement sur corpus fake news externes** : LIAR, ISOT, PHEME, FakeNewsNet complet, FakeNewsCorpus,
  Kaggle « Fake and Real News » → pré-entraîner puis fine-tuner sur nos 193. ⭐⭐ 🕒 moyen.
- **Domain-adaptive MLM** sur ces corpus + nos articles. ⭐⭐
- **Lexiques externes** (NRC emotion, listes de domaines non fiables type Media Bias/Fact Check). ⭐⭐
- ⚠️ Vérifier le règlement de la compétition sur les données externes ; sinon, à réserver au hors-classement.

---

## 11. Régime « tiny data » : règles de modélisation

- Préférer **modèles à haute variance-réduite** : linéaires régularisés, NB, GBM peu profonds. ⭐⭐⭐
- **Régularisation agressive** + **sélection de features** (L1, mutual info, importance-based). ⭐⭐
- Transformers : **geler** l'essentiel, entraîner une tête ; LoRA sinon ; **early stopping** sur CV. ⭐⭐
- **Éviter** les réseaux profonds from scratch. ⭐⭐⭐
- **Moyenner les seeds** systématiquement. ⭐⭐
- **Calibration** (Platt / isotonic) avant seuillage et avant blend. ⭐⭐

---

## 12. Optimisation du seuil pour le F1

- Le seuil F1-optimal **n'est pas forcément 0.5**. Le régler sur les **OOF** (jamais sur le test/LB). ⭐⭐⭐
- **Maximisation de l'espérance de F1** (algorithmes dédiés) plutôt qu'un balayage naïf si besoin. ⭐
- **Prevalence matching** : si le LB probing (§13) suggère une proportion de fake différente, ajuster le
  seuil pour matcher cette prévalence. ⭐⭐
- Reporter la **sensibilité du F1 au seuil** (courbe) : un modèle dont le F1 s'effondre hors du seuil optimal
  est fragile sur un test de 47 docs.

---

## 13. Tactiques spécifiques leaderboard (test de 47 docs)

- **Faire confiance à la CV, pas au public LB.** Corréler score CV ↔ score public : si décorrélés, le LB est
  du bruit → ignorer. ⭐⭐⭐
- **LB probing** (si soumissions limitées, à budgéter) : soumettre tout-0 puis tout-1 → déduit la prévalence
  de fake dans la portion publique et calibre le seuil / la prévalence attendue. ⭐⭐
- **Soumissions finales** : choisir 1–2 blends **robustes** sélectionnés par CV, pas le meilleur public LB.
  Si N soumissions finales autorisées, en garder une « best CV » et une « best public » pour couvrir. ⭐⭐⭐
- **Blender diversement** : la diversité des modèles réduit la variance sur un test minuscule. ⭐⭐⭐
- Ne pas sur-réagir à ±3 pts de F1 public (≈ 1 doc). ⭐⭐⭐

---

## 14. Reproductibilité & suivi d'expériences

- **Seeds fixés**, configs versionnées (YAML), déterminisme activé quand possible. ⭐⭐
- **Journal d'expériences** (CSV/markdown) : chaque run = {features, modèle, hyperparams, CV mean±std, public
  LB, notes}. Voir [experiments_log.md](experiments_log.md). ⭐⭐⭐
- Sauvegarder les **OOF de chaque modèle** (pour stacking/blend a posteriori). ⭐⭐⭐
- Outils : simple CSV suffit ; MLflow/W&B en option.

---

## 15. Feuille de route priorisée (impact / effort)

Ordre conseillé — on cherche les points « gratuits » d'abord, on complexifie ensuite.

**Palier 0 — Fondations (jour 1, CPU)**
1. Protocole CV répété + OOF + journal (§1, §14). *Sans ça, rien n'est mesurable.*
2. EDA + vérifs fuites/doublons/ordre IDs (§2) → potentiels points gratuits.

**Palier 1 — Baselines fortes & premiers gros signaux (CPU)**
3. TF-IDF word+char → LogReg/SVM (§4.1). Baseline texte.
4. Features stylométriques/méta + source/CTA (§4.2). Souvent gros gain fake news.
5. **Signal collaboratif + label propagation** (§5.2, §6.2). *Candidat n°1 au meilleur ratio impact/effort.*
6. Features graphe hand-crafted → LightGBM (§5).
7. **Early fusion + blend** texte+graphe (§7) → première soumission sérieuse.

**Palier 2 — État de l'art (GPU local)**
8. Embeddings de phrases gelés + tête (§4.3). Meilleur texte à faible risque.
9. GNN hétérogène multimodal (texte en node features) (§6.3).
10. Fine-tuning LoRA / LLM few-shot (§4.4, §4.5) — *seulement si* ça bat honnêtement les embeddings gelés.

**Palier 3 — Raffinements & squeeze final**
11. Semi-supervisé (co-training, self-training) (§8).
12. Data augmentation (§9), données externes (§10).
13. Stacking final + calibration + réglage de seuil (§11, §12).
14. Sélection des soumissions finales par CV + tactiques LB (§13).

---

## 16. Hypothèses falsifiables à tester explicitement

On liste des hypothèses claires ; chaque expérience en valide/invalide une. C'est ça, la démarche
« ultra poussée » : pas empiler des modèles au hasard, mais tester des idées.

| # | Hypothèse | Comment tester | Si vraie → |
|---|---|---|---|
| H1 | Le signal **social** seul ≥ le texte seul | Comparer CV graphe-only vs texte-only | Prioriser le graphe |
| H2 | La **fake-propensity collaborative** est le prédicteur dominant | Ablation : ce seul feature vs le reste | Investir §5.2 |
| H3 | **Homophilie** dans le graphe follow (spreaders de fake clusterisés) | Communautés vs labels, assortativité | Features de communauté (§5.3) |
| H4 | **Quasi-doublons** train↔test | MinHash/cosine | Points quasi-gratuits |
| H5 | Le **transformer fine-tuné ne bat pas** TF-IDF/embeddings gelés à n=193 | Comparaison CV | Économiser le GPU, rester simple |
| H6 | **Label propagation** ≈ ou > modèles supervisés coûteux | CV label-prop vs GBM | Baseline transductive forte |
| H7 | Un **artefact d'ID/ordre** leake le label | Corrélation label↔ID | Points gratuits |
| H8 | Le **style/sensationnalisme** (CAPS, CTA, émotion) porte l'essentiel du signal texte | Ablation stylométrie vs contenu | Features légères suffisent |
| H9 | La **fusion multimodale** > meilleure vue seule | CV fusion vs max(vues) | Valide l'approche multi-view |
| H10 | Le **public LB est décorrélé de la CV** (test trop petit) | Corréler sur plusieurs soumissions | Ignorer le LB, trust CV |
| H11 | Les **super-spreaders / bots** signalent la fake news | Features bots vs labels | Détection coordonnée (§5.3) |
| H12 | **Données externes** améliorent (si autorisées) | Pré-entraînement puis fine-tune | Transfert (§10) |

---

## 17. Pièges à éviter (anti-patterns)

- ❌ Choisir un modèle sur le **public LB** → overfit du bruit. Toujours la CV.
- ❌ Calculer une feature label-dépendante (fake-propensity, community-fakeness) **sur tout le train** puis
  CV dessus → fuite massive, score CV illusoire. Recalcul **par fold**.
- ❌ Augmenter/normaliser en utilisant des stats calculées sur train+val ensemble → fuite.
- ❌ Gros transformer fine-tuné sans régularisation → mémorise 193 exemples.
- ❌ Stacker 15 modèles avec un méta-modèle complexe sur 193 points → le stacker overfit.
- ❌ Optimiser le seuil sur le test/LB.
- ❌ Sur-interpréter ±1 doc de différence au LB.
- ❌ **Utiliser l'ID de la news comme feature** (ou toute transformation de l'ID) dans un modèle « honnête » :
  c'est la fuite identifiée en EDA, elle donne un score parfait mais ne mesure aucune vraie capacité de
  détection. L'ID ne sert QUE de soumission-trophée et d'oracle de validation, jamais d'entrée de modèle.

---

*Ce playbook est vivant : à mettre à jour au fil des résultats (ce qui marche / ne marche pas), avec renvois
vers le [journal d'expériences](experiments_log.md).*

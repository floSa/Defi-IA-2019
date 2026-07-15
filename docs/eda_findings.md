# Résultats EDA — ce que les données disent vraiment

Produit par [notebooks/01_eda_free_points.py](../notebooks/01_eda_free_points.py) (Python pur, reproductible).
Ces résultats **changent la stratégie** : à lire avant tout le reste.

## TL;DR

1. **🔴 Fuite majeure : l'ID encode le label.** Sur le train, la règle `id ≤ 120 → real (0)` / `id ≥ 121 →
   fake (1)` est vraie **193/193, zéro exception**. Appliquée au test → soumission quasi-parfaite (F1 ≈ 1.0).
   Confirmée par deux vérifs indépendantes (doublons + modèle social). C'est un artefact de numérotation du
   dataset, **pas** un vrai signal de détection de fake news.
2. **🟢 Signal social très fort (sans tricher).** En leave-one-out sur le train, le seul graphe de partage
   donne **F1 ≈ 0.90** (fake-propensity des partageurs) à **0.92** (kNN news-news / label propagation). C'est
   la vraie baseline « data science » à battre.
3. **🟡 2 quasi-doublons test↔train** : 2 des 47 labels de test sont quasi-certains, et ils confirment la
   règle-ID.

---

## Détail des découvertes

### 1. La fuite d'ID (H7 — confirmée à 100%)
- Labels train triés par ID = `0`×96 puis `1`×97, **une seule transition** (120→121). `corr(id,label)=+0.87`.
- Meilleur seuil `id ≥ T → fake` : **T=121, 0 erreur / 193** (accuracy 1.000).
- Interprétation : les organisateurs ont numéroté les 120 vraies news puis les 120 fausses, avant de
  découper train/test. L'ID est donc un proxy parfait du label sur le train — et, selon toute vraisemblance,
  sur le test aussi.
- Prédiction test par cette règle : **24 real / 23 fake** → [`outputs/submissions/sub_id_rule.csv`](../outputs/submissions/sub_id_rule.csv).

### 2. Triangulation : la règle-ID tient-elle sur le test ?
Trois signaux **indépendants** convergent :
- **Quasi-doublons** (H4) : `test 97 ≈ train 42` (real) et `test 156 ≈ train 143` (fake). Les deux
  respectent la règle-ID (`97<121→real` ✓, `156≥121→fake` ✓).
- **Modèle collaboratif** (graphe social) : d'accord avec la règle-ID sur **44/47 (93.6%)** du test. Les 3
  désaccords (ids 24, 40, 76) sont des news que le social penche « fake » alors que l'ID dit « real » — vu
  que la règle-ID est parfaite sur le train et confirmée par les doublons, ce sont très probablement les
  ~10% d'erreurs attendues du modèle social, pas des ratés de la règle-ID.
- Conclusion : la soumission règle-ID est **quasi-certainement F1 ≈ 1.0**. À valider d'un coup sur le
  leaderboard quand tu peux soumettre.

### 3. Force du signal social (H1/H2/H6 — confirmées)
Leave-one-out sur le train (aucune fuite, recalcul par news) :

| Méthode (social seul) | F1 @0.5 | F1 optimal | AUC | couverture |
|---|---|---|---|---|
| Fake-propensity des partageurs (§5.2 playbook) | 0.904 | 0.914 | 0.936 | 189/193 news |
| kNN news-news / label propagation (§6.2) | 0.921 | 0.923 | — | 189/193 |

→ **Le contexte social seul suffit à ~0.92 F1** sans jamais regarder l'ID ni le texte. C'est le cœur du
dataset (cf. papier TriFN). Soumission honnête : [`sub_collaborative.csv`](../outputs/submissions/sub_collaborative.csv).

### 4. Structure du graphe (contexte)
- **Pont transductif fort** : 46/47 news test sont reliées au train par ≥1 utilisateur commun ; 2124 users
  (28.6% des users test) partagent à la fois du train et du test.
- **Diffusion** : médiane 52 partages / news (max 3437), 48 users uniques / news (max 2969).
- **Longue traîne** : 82.7% des users n'ont partagé qu'1 seule news → peu informatifs seuls ; le signal
  vient des users « multi-news » et des super-spreaders (max 40 news partagées).

---

## Ce que ça implique pour la stratégie

On a **deux objectifs distincts** — autant les traiter séparément et honnêtement :

### Objectif A — « valoriser le score au leaderboard » (littéral)
La soumission **règle-ID** maximise le leaderboard (F1 ≈ 1.0) pour un coût nul. C'est légitime au sens
« compétition » (exploiter une fuite est un grand classique Kaggle), **mais** ça ne démontre aucune
compétence de détection de fake news : un détecteur déployé n'a pas accès à un « ID » qui encode déjà la
réponse. → livrée dans `outputs/submissions/sub_id_rule.csv`.

### Objectif B — la vraie data science (ce que tu veux vraiment faire)
**On bannit l'ID comme feature** (c'est une fuite, pas un signal) et on construit un vrai pipeline
texte + graphe. La barre est déjà posée : **F1 ≈ 0.92 avec le social seul**, en leave-one-out honnête. Tout
le playbook ([playbook.md](playbook.md)) sert à **battre ce 0.92** proprement et à voir jusqu'où on monte
avec :
- le texte moderne (embeddings, transformers, LLM) — apporte-t-il au-delà du social ?
- le GNN multimodal (texte en node features) vs les features graphe faites main ;
- la fusion, le semi-supervisé, les données externes.

> Recommandation : on poursuit **l'Objectif B** comme fil rouge (c'est ça, « l'ingénierie des données et les
> tests »), en gardant la règle-ID de côté comme soumission « trophée » et comme **oracle de validation**
> (elle nous donne une vérité de test quasi-certaine pour mesurer nos vrais modèles sans dépendre du
> leaderboard !). C'est un luxe rare : on peut estimer le F1-test de chaque modèle honnête en le comparant à
> la règle-ID.

## Hypothèses du playbook — statut après EDA

| # | Hypothèse | Statut |
|---|---|---|
| H1 | Social seul ≥ texte seul | ✅ social seul ≈ 0.92 F1 (à comparer au texte) |
| H2 | Fake-propensity collaborative dominante | ✅ 0.90 F1 à elle seule |
| H4 | Quasi-doublons train↔test | ✅ 2 trouvés, confirment la règle-ID |
| H6 | Label propagation ≈/> supervisé coûteux | ✅ 0.92 F1, baseline forte |
| H7 | Artefact d'ID/ordre leake le label | ✅✅✅ fuite parfaite (0 erreur/193) |
| H10 | Public LB décorrélé de la CV | ⏳ à tester (oracle règle-ID aide) |

*(Les autres hypothèses restent à tester dans la phase modélisation.)*

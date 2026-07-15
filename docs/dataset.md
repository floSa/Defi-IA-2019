# Dataset — état des lieux

Compétition : Défi IA 2019 (TSE / SID, Université Paul Sabatier), détection de fake news.
Dataset original : sous-ensemble de **FakeNewsNet** (Shu et al., 2017 — content + social context).

Brief original conservé tel quel dans [informations_competition_original.txt](informations_competition_original.txt).

## Ce qu'on a vérifié dans le zip

- **Contenu textuel** (`data/raw/news/{training,test}/<news_id>.txt`)
  - 193 articles d'entraînement, 47 de test (240 au total). Anglais, format libre : titre + résumé/teaser + corps.
  - ~830 mots en moyenne par article (échantillon de 20) — articles longs, pas des tweets.
- **Labels** (`data/raw/labels_training.txt`) : `doc,class` — 193 lignes, classes **quasi équilibrées** (96 réelles / 97 fake).
- **Graphe social** (`data/raw/UserUser.txt`) : 574 744 arêtes orientées "user suit user", **23 865 utilisateurs uniques**.
- **Diffusion** (`data/raw/newsUser.txt`) : 32 791 triplets `(news_id, user_id, nb_partages)` — reliant les 240 news aux 23 865 users. C'est un graphe biparti news↔user.
- **Soumission** (`data/raw/random_submission.txt`) : format `doc,class` sur les 47 docs de test.

## Points clés pour la stratégie de modélisation

1. **Très peu de documents labellisés (193)** → un transformer entraîné from scratch ou fine-tuné sans précaution va overfitter. Il faudra CV stratifiée (k-fold, probablement répétée) pour avoir une estimation fiable de la métrique F1, et des méthodes qui exploitent des priors forts (embeddings pré-entraînés gelés, LLM zero/few-shot, régularisation agressive).
2. **Le graphe social est le vrai actif "gros volume"** du dataset (24k nodes / 575k+32k edges) — c'est exactement le type de signal exploité par le papier de référence cité dans le brief (Shu et al., "Tri-Relationship for Fake News Detection", TriFN). Un GNN moderne (GraphSAGE/GAT/graphe hétérogène) sur ce graphe est probablement le levier le plus prometteur pour battre une baseline texte seule.
3. **Métrique = F1** (classe 1 = fake) → attention au seuil de décision, ne pas juste optimiser l'accuracy.
4. Le graphe (surtout UserUser.txt, 6.3 Mo / 575k arêtes) reste petit à l'échelle GNN moderne — un entraînement tient largement dans 7-8 Go de VRAM, donc la contrainte GPU n'est pas la taille du graphe mais la disponibilité d'un GPU tout court pour PyTorch/transformers.

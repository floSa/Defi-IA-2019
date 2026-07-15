# Défi IA 2019 — Fake News Detection (reprise)

Reprise du challenge Kaggle "Défi IA 2019" (TSE / SID, Université Paul Sabatier) : détection de fake news à
partir du contenu des articles **et** du contexte social (graphe de partage), sur un sous-ensemble de
FakeNewsNet (Shu et al., 2017).

Objectif de cette reprise : dépasser la solution originale avec des méthodes actuelles (transformers,
graph neural networks), en gardant un protocole d'évaluation rigoureux vu la petite taille du jeu de données
(193 articles labellisés).

## Où regarder en premier

- [docs/handoff.md](docs/handoff.md) — **à lire en premier** pour reprendre le projet (état, prochaine action).
- [docs/playbook.md](docs/playbook.md) — **le document maître** : toutes les hypothèses et techniques
  envisageables sur ce dataset, feuille de route priorisée pour maximiser le F1 au leaderboard.
- [docs/plan.md](docs/plan.md) — le plan de travail (étapes A→E).
- [docs/eda_findings.md](docs/eda_findings.md) — **résultats de l'EDA** : fuite d'ID (soumission ≈ 1.0),
  signal social seul ≈ 0.92 F1. Change la stratégie — à lire tôt.
- [docs/dataset.md](docs/dataset.md) — ce qu'on sait du dataset après inspection.
- [docs/compute_strategy.md](docs/compute_strategy.md) — où tournent les étapes GPU (C/D). **MàJ : crédit
  Kaggle épuisé → GPU local**, Kaggle/SSH en fallback.
- [docs/experiments_log.md](docs/experiments_log.md) — journal d'expériences (à remplir à chaque run).
- [docs/informations_competition_original.txt](docs/informations_competition_original.txt) — le brief
  original de la compétition, conservé tel quel.

## Structure du repo

```
data/
  original/     zips sources tels que fournis (non versionnés, cf. .gitignore)
  raw/          données décompressées et nettoyées
configs/        configuration des runs (chemins, hyperparamètres)
docs/           documentation du projet (dataset, plan, stratégie de calcul)
notebooks/      exploration ponctuelle (EDA, prototypage)
outputs/
  models/       modèles entraînés (non versionnés)
  submissions/  fichiers de soumission générés
remote/         scripts d'orchestration pour le calcul distant (Kaggle/SSH)
src/defi_ia/    package Python du projet
  data/         chargement / préparation des données brutes
  features/     feature engineering classique (texte + graphe)
  text/         pipeline texte moderne (embeddings, fine-tuning transformer)
  graph/        construction du graphe hétérogène + GNN
  models/       entraînement / inférence des modèles
  eval/         protocole de validation croisée, métriques
  remote/       code exécuté côté Kaggle/PC distant
tests/          tests unitaires
```

## Environnement

Deux profils de dépendances (le calcul GPU tourne à distance, cf. docs/compute_strategy.md) :
- `requirements-local.txt` : étapes A/B, CPU uniquement, tourne sur cette machine.
- `requirements-gpu.txt` : étapes C/D, à installer côté Kaggle/PC distant.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-local.txt
```

## Statut

Architecture, données et documentation en place. Plan validé dans son principe. Prochaine étape : coder le
Palier 0 (protocole d'évaluation en CV répétée), cf. [docs/handoff.md](docs/handoff.md) et
[docs/playbook.md](docs/playbook.md) §15.

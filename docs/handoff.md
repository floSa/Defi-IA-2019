# Handoff — reprise dans une nouvelle conversation / sur un autre PC

Ce fichier permet à une nouvelle session (Claude ou toi) de reprendre le projet en 2 minutes, sans relire
tout l'historique. **À lire en premier.**

## Où on en est (état au dernier commit)

- **Phase actuelle : setup terminé, aucun code de modélisation écrit encore.** Architecture, données et
  documentation en place. Le plan est validé dans son principe ; reste à coder le Palier 0 (protocole d'éval).
- Données inspectées et rangées, dépôt git initialisé, docs complètes rédigées.

## Le dataset en une phrase

Sous-ensemble de **FakeNewsNet** : **240 articles** (193 train / 47 test, classes ~équilibrées), + graphe
social **UserUser** (follow, 575k arêtes, 23 865 users) + **newsUser** (diffusion, 33k triplets). Métrique =
**F1 sur la classe fake**. Détails chiffrés : [dataset.md](dataset.md).

## Les 3 choses à savoir avant de coder

1. **193 exemples labellisés → tout se juge en CV répétée (mean ± std), jamais sur un seul split ni le public
   LB** (test de 47 docs = bruit). Voir [playbook.md](playbook.md) §0–1.
2. **Cadre transductif + 2 vues (texte + graphe)** : le signal collaboratif (newsUser) et la label
   propagation sont les candidats n°1 au meilleur ratio impact/effort. Playbook §5–6.
3. **Piège n°1 : la fuite de label** sur les features collaboratives → recalcul par fold obligatoire.
   Playbook §17.

## Documents de référence (ordre de lecture)

1. [playbook.md](playbook.md) — **le document maître** : toutes les hypothèses et techniques, feuille de
   route priorisée (§15), hypothèses falsifiables (§16).
2. [plan.md](plan.md) — déroulé A→E.
3. [dataset.md](dataset.md) — chiffres et faits vérifiés.
4. [compute_strategy.md](compute_strategy.md) — où tourne le GPU (voir mise à jour ci-dessous).
5. [experiments_log.md](experiments_log.md) — journal à remplir à chaque run.

## Compute : changement récent

**Le crédit Kaggle est épuisé.** Les étapes GPU (C/D) tourneront désormais **en local sur un PC avec GPU**
(le PC perso RTX 4060 Ti 8 Go, ou un autre PC). Conséquence pratique : plus besoin d'orchestration distante
Kaggle → exécution directe. Installer alors `requirements-gpu.txt` sur ce PC. Le fallback Kaggle décrit dans
compute_strategy.md n'est plus l'option par défaut. Voir ce doc pour le détail.

## Prochaine action concrète (Palier 0)

Coder d'abord, dans cet ordre :
1. `src/defi_ia/data/` : loaders (news, labels, newsUser, UserUser) → DataFrames propres.
2. `src/defi_ia/eval/` : Repeated Stratified K-Fold + calcul F1 + sauvegarde OOF + réglage de seuil.
3. Script d'EDA (notebook) : vérifs de [playbook.md](playbook.md) §2 (fuites, doublons, ordre IDs, overlap
   users train/test) → certaines peuvent donner des points gratuits.

Puis Palier 1 (baselines fortes + signal collaboratif), cf. playbook §15.

## Environnement

- CPU (étapes A/B) : `pip install -r requirements-local.txt`.
- GPU (étapes C/D) : `pip install -r requirements-gpu.txt` sur le PC à GPU.
- Rien n'est installé sur la machine de dev initiale (pas de pandas/sklearn/torch) — à faire dans un venv.

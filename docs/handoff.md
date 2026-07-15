# Handoff — reprise dans une nouvelle conversation / sur un autre PC

Ce fichier permet à une nouvelle session (Claude ou toi) de reprendre le projet en 2 minutes, sans relire
tout l'historique. **À lire en premier.**

## Où on en est (état au dernier commit)

- **Phase actuelle : EDA fait, découvertes majeures, 2 soumissions générées.** Architecture, données, docs
  en place. Reste à coder le pipeline de modélisation « honnête » (Palier 0 → 1).
- **⚠️ À lire absolument : [eda_findings.md](eda_findings.md).** Résumé :
  - **Fuite d'ID** : `id ≤ 120 → real`, `id ≥ 121 → fake`, vrai 193/193 sur le train. Donne une soumission
    quasi-parfaite (`outputs/submissions/sub_id_rule.csv`, F1 ≈ 1.0). C'est un artefact, pas du ML.
  - **Signal social seul ≈ 0.92 F1** (leave-one-out) sans ID ni texte → la vraie baseline à battre
    (`outputs/submissions/sub_collaborative.csv`).
  - Les deux se confirment mutuellement (accord 44/47) + 2 quasi-doublons test↔train.
- **Décision de cap** : l'ID est **banni comme feature** (fuite) ; on fait la vraie data science pour battre
  0.92 F1 proprement. La règle-ID sert d'**oracle de validation** (≈ vérité de test) pour mesurer nos modèles
  sans dépendre du leaderboard.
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

- ⚠️ Sur la machine de dev initiale, `python3 -m venv` est **cassé** (paquet `python3-venv`/`ensurepip`
  absent). Contournement utilisé : `python3 -m pip install --user --break-system-packages <libs>`.
  Déjà installé : pandas, numpy, scikit-learn, scipy, networkx, pyyaml. Pour un venv propre :
  `sudo apt install python3-venv`.
- CPU (étapes A/B) : `requirements-local.txt`.
- GPU (étapes C/D) : `requirements-gpu.txt` sur le PC à GPU (RTX 4060 Ti **16 Go** VRAM). Données externes
  **autorisées** (corpus légitimes, jamais la solution/labels du concours) — prévu dans un second temps.
- EDA reproductible sans aucune dépendance : `python3 notebooks/01_eda_free_points.py`.

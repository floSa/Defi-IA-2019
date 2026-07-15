# Stratégie de calcul distant (étapes C/D : transformer + GNN)

> **MISE À JOUR (crédit Kaggle épuisé).** Les étapes GPU tournent désormais **en local sur un PC avec GPU**
> (PC perso RTX 4060 Ti 8 Go, ou autre). Plus d'orchestration Kaggle : exécution directe, `requirements-gpu.txt`
> installé sur ce PC. Kaggle et le PC-via-SSH ci-dessous restent documentés comme **fallbacks** si besoin d'un
> GPU plus gros ou de calcul déporté. Le reste de ce document décrit l'analyse initiale des options.

Contexte : cette machine de dev n'a pas de GPU. Le PC perso a une **RTX 4060 Ti (8 Go VRAM), 64 Go RAM,
CPU récent (9600X)**. Question posée : peut-on piloter un GPU distant (Colab, PC perso) depuis cet environnement ?

Vérifié depuis cet environnement : accès réseau sortant OK (curl fonctionne), client `ssh` présent,
`kaggle`/`tailscale` absents mais installables. Aucun MCP Colab n'est connecté — seuls des MCP Google
Drive/Calendar sont disponibles (bons pour transférer des fichiers, pas pour déclencher l'exécution de code).

## Ce qui est faisable maintenant, sans étape manuelle récurrente

**Kaggle Notebooks via l'API `kaggle` (recommandé en premier)**
- GPU gratuit (T4 x2 ou P100), quota ~30h/semaine, session max 9h — largement suffisant pour 240 documents
  + un graphe de 24k nœuds.
- 100% scriptable depuis le Bash tool : `kaggle kernels push` (envoie le notebook/script), puis
  `kaggle kernels status` / `kaggle kernels output` pour récupérer les résultats. Pas de clic manuel.
- Setup : un compte Kaggle + un token API (`kaggle.json`, jamais commité — déjà exclu par `.gitignore`).
- **C'est l'option retenue par défaut pour les étapes C/D**, car elle ne dépend d'aucune machine tierce
  qui doit rester allumée/joignable.

**GPU cloud loué (RunPod / Vast.ai / Lambda Labs) — fallback si le quota Kaggle est dépassé**
- Entièrement automatisable par SSH une fois l'instance louée (quelques centimes/heure).
- Utile si on veut un GPU plus gros que celui du PC perso, ou en secours si Kaggle est indisponible.

## Ce qui est faisable mais demande un setup ponctuel de ton côté

**PC perso (RTX 4060 Ti) via SSH/Tailscale**
- Techniquement : une fois un tunnel réseau établi (Tailscale/ZeroTier gèrent le NAT traversal), je peux
  lancer des commandes directement dessus via `ssh` depuis le Bash tool — training complet, pas de quota,
  itération plus rapide que Kaggle.
- Ce qu'il faut faire une fois, de ton côté : installer Tailscale (ou équivalent) sur le PC perso, activer un
  serveur SSH (OpenSSH Server si Windows), ajouter ma clé publique en autorisée.
- Limite à connaître : cet environnement de dev est probablement éphémère (sandbox par session) — la
  config réseau/clé pourrait ne pas persister d'une session à l'autre. Si on part sur cette option, on
  gardera le script de setup dans `remote/` pour pouvoir la refaire en 30 secondes à chaque nouvelle session.
- Intérêt principal : utile si Kaggle s'avère trop limité en pratique (peu probable ici vu la taille du
  dataset) ou si tu veux itérer plus librement/plus vite sans compter les heures.

## Ce qui N'est PAS faisable (à écarter)

**Google Colab en exécution 100% autonome/headless**
- Il n'existe pas d'API publique pour déclencher l'exécution d'un notebook Colab à distance sans action
  humaine (contrairement à Kaggle). Même avec Colab Pro+ (« exécution en arrière-plan »), il faut au moins
  un clic initial pour démarrer le run.
- Ce qui reste possible en semi-manuel si on veut quand même du Colab : je pousse le notebook/script sur
  Google Drive via le MCP Drive (`create_file`), tu ouvres Colab et fais "Exécuter tout", puis je relis les
  résultats via `download_file_content`. Ça marche mais casse la boucle d'itération automatique — à réserver
  à un run ponctuel et long si jamais Kaggle ne suffit pas.

## Décision retenue

1. Étapes A/B (classique, CPU) : en local, comme prévu.
2. Étapes C/D (transformer + GNN, GPU) : **Kaggle Notebooks piloté via l'API `kaggle`**, orchestré depuis ce
   repo (scripts dans `remote/kaggle/`). Fallback PC perso (SSH/Tailscale) si besoin de plus de liberté
   d'itération ; Colab uniquement en secours ponctuel semi-manuel.

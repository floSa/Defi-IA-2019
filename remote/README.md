# remote/

Scripts d'orchestration pour les étapes C/D (GPU), pilotés depuis cette machine sans GPU.
Voir [docs/compute_strategy.md](../docs/compute_strategy.md) pour le choix de Kaggle Notebooks en option
par défaut.

À ajouter une fois le plan validé :
- `kaggle/` : notebook(s) Kaggle + script de push/poll/pull via l'API `kaggle` (`kernels push` /
  `kernels status` / `kernels output`).
- `ssh_home_pc/` : script de setup Tailscale/SSH + sync de code/résultats vers le PC perso (RTX 4060 Ti),
  en option si Kaggle ne suffit pas.

# Journal d'expériences

Une ligne par run. **Le score de référence est la CV (mean ± std), pas le public LB** (cf. playbook §13).
Sauvegarder les OOF de chaque modèle dans `outputs/models/<run_id>_oof.npy` pour pouvoir blender a posteriori.

Convention `run_id` : `<palier>-<court-nom>-<seed>` (ex. `P1-tfidf-lr-42`).

| run_id | date | features | modèle | hyperparams clés | CV F1 (mean±std) | public LB | OOF sauvé | notes |
|---|---|---|---|---|---|---|---|---|
| _(exemple)_ | | TF-IDF word+char | LogReg L2 | C=1.0 | — | — | ☐ | à remplir |

## Suivi CV ↔ LB (test H10)

À remplir dès qu'on a ≥3 soumissions, pour voir si le public LB est corrélé à la CV ou juste du bruit.

| run_id | CV F1 | public LB | écart |
|---|---|---|---|

## Décisions & apprentissages

- _(à documenter : ce qui marche, ce qui ne marche pas, hypothèses (in)validées du playbook §16)_

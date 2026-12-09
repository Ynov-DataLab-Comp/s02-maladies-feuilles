# S02 · Maladies des feuilles de plantes

Datalab Comp. · YLabs Ynov · Projet Hugging Face n°02

Classer une photo de feuille : saine ou malade (et quelle maladie). Parfait pour découvrir la vision.

| Tâche ML | Durée | Difficulté | Modèle de base | Métrique |
|---|---|---|---|---|
| Vision (classification d'images) | 8 h (2 demi-journées) | Facile | `google/vit-base-patch16-224` | Accuracy, matrice de confusion |

## Liens du projet (à compléter)
| | Lien |
|---|---|
| Modèle | https://huggingface.co/datalab-comp-ynov/s02-maladies-feuilles-groupeA |
| Dataset | https://huggingface.co/datasets/AI-Lab-Makerere/beans |
| Space | https://huggingface.co/spaces/datalab-comp-ynov/s02-maladies-feuilles-groupeA-demo |

## Démarrer
1. Sur GitHub : **Use this template** > owner `Ynov-DataLab-Comp` > nom `s02-maladies-feuilles-<groupe>`
2. Cloner le repo, puis dans le dossier : `powershell -ExecutionPolicy Bypass -File .\setup.ps1`
3. `code .` > ouvrir un notebook > **Select Kernel** > **Colab** > **New Colab Server** > **GPU T4**
4. Remplir la cellule de config (`HF_ORG`, `GROUPE`) en haut de chaque notebook
5. Dupliquer le "Modèle de projet" dans Notion et y coller le lien de ce repo

## Organisation
```
notebooks/    01_exploration · 02_training · 03_evaluation
app/          Space Gradio (app.py, requirements.txt, README du Space)
docs/         cahier des charges, analyse, REX, mémoire, figures/
test_images/  5 photos hors dataset (lues par 03 via GitHub raw)
```

## Avancement
### Demi-journée 1
- [ ] Cahier des charges validé
- [ ] Exploration (01)
- [ ] Data augmentation
- [ ] Premier fine-tuning (02)

### Demi-journée 2
- [ ] Matrice de confusion commentée (03)
- [ ] 5 photos hors dataset testées
- [ ] Model card complétée
- [ ] Space publié
- [ ] REX + mémoire

## Règles Git du groupe
- 1 issue par tâche, 1 branche par tâche (`feat/...`), PR relue par un autre membre avant merge
- 1 notebook = 1 personne à la fois (un `.ipynb` modifié à deux = conflit JSON)
- Les sorties des notebooks sont nettoyées au commit (nbstripout, installé par `setup.ps1`)
- Poids des modèles et gros fichiers de données : sur le Hub, jamais sur Git
- Le runtime Colab ne voit pas les fichiers du PC : passer par le Hub ou par GitHub

## Livrables
1. Cahier des charges validé par le directeur de labo (`docs/cahier_des_charges.md`)
2. Analyse du sujet (`docs/analyse.md`)
3. Réalisation : dataset, notebooks reproductibles, modèle publié sur le Hub avec sa model card
4. REX (`docs/rex.md`)
5. Mémoire technique, 5 à 10 pages (`docs/memoire_technique.md`)

Rendu : fin de la 2e demi-journée. Renseigner les liens du dataset, du modèle et du Space dans la fiche projet Notion.

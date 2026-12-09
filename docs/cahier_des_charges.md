# Cahier des charges · S02 Maladies des feuilles de plantes

- **Groupe** :
- **Membres** :
- **Validé par le directeur de labo le** :

## Contexte
Une coopérative agricole veut aider les producteurs à repérer tôt les maladies des cultures à partir d'une simple photo.

## Objectif
Fine-tuner un modèle de vision qui classe une feuille en saine ou dans l'une des maladies du dataset.

## Périmètre
| Dans le périmètre | Hors périmètre |
|---|---|
| Classification d'images, démo Gradio avec upload de photo | Détection de la zone malade, autres espèces de plantes |

## Données
Dataset `AI-Lab-Makerere/beans` (Hub, MIT) : 1 034 train / 133 validation / 128 test, 3 classes (angular_leaf_spot, bean_rust, healthy), feuilles de haricot uniquement.

## Solution technique
| | |
|---|---|
| Modèle de base | `google/vit-base-patch16-224` |
| Techniques | Trainer |
| Métrique | Accuracy, matrice de confusion |
| Démo | Space Gradio |

## Critères de réussite
- [ ] Accuracy ≥ 90 % sur le jeu de test
- [ ] Matrice de confusion commentée
- [ ] Test sur 5 photos hors dataset

## Découpage
| Demi-journée | Contenu |
|---|---|
| 1 | Analyse du sujet et validation du cahier des charges, exploration des images, data augmentation, premier fine-tuning |
| 2 | Évaluation, test sur photos réelles, model card, publication et Space, REX et mémoire technique |

## Points d'attention
- Montrer les limites quand la photo est prise dans d'autres conditions (lumière, fond).

## Répartition des rôles
| Membre | Rôle principal | Notebook / fichier |
|---|---|---|
| | | |
| | | |
| | | |

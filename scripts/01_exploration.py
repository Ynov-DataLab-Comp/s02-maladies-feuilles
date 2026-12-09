# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "datasets",
#     "matplotlib",
#     "pandas",
#     "pillow",
# ]
# ///
#
# =====================================================================================
#  S02 · Maladies des feuilles · SCRIPT 01 : EXPLORATION DES IMAGES
#  Niveau d'aide : MOYEN (on explique quoi et pourquoi, on donne les fonctions à utiliser,
#                  mais c'est à toi d'écrire le code)
# =====================================================================================
#
#  OBJECTIF : savoir ce qu'il y a dans le dataset : combien d'images, quelles classes,
#  à quoi ressemblent les photos (fond, lumière, cadrage). Ça servira à expliquer
#  les limites du modèle plus tard.
#
#  OÙ LE LANCER : en LOCAL     .\local.ps1 -Script scripts\01_exploration.py
#
#  RAPPEL : fais les blocs dans l'ordre, remplace les "None", relance après chaque bloc.
#
#  DOC UTILE :
#   - Le dataset : https://huggingface.co/datasets/AI-Lab-Makerere/beans
#   - Datasets d'images : https://huggingface.co/docs/datasets/image_load
#   - Cours HF, vision : https://huggingface.co/learn/computer-vision-course/unit0/welcome/welcome
# =====================================================================================

import os


def verifier(condition, message_si_pas_bon, message_si_bon):
    if not condition:
        raise SystemExit(f"\n❌ PAS ENCORE BON : {message_si_pas_bon}\n")
    print(f"✅ {message_si_bon}")


DATASET_ID = "AI-Lab-Makerere/beans"


# =====================================================================================
# BLOC 1 · Charger le dataset et lire les noms des classes
# =====================================================================================
# QUOI : charger le dataset avec load_dataset (bibliothèque datasets).
#        La colonne des classes s'appelle "labels" (avec un s). Renomme-la en "label",
#        c'est le nom que le Trainer attend dans le script 02.
# POURQUOI : les classes sont stockées comme des nombres (0, 1, 2). Les vrais noms sont
#        dans les "features" du dataset : ds["train"].features["label"].names
#
# FONCTIONS : load_dataset(...), ds.rename_column(ancien, nouveau)

ds = None      # TODO
LABELS = None  # TODO : la liste des noms de classes

verifier(ds is not None and "label" in ds["train"].column_names,
         'Bloc 1 : charge le dataset dans ds et renomme "labels" en "label".',
         "Bloc 1 : dataset chargé")
verifier(LABELS is not None and len(LABELS) == 3,
         "Bloc 1 : récupère la liste des 3 noms de classes dans LABELS.",
         f"Bloc 1 : classes = {LABELS}")
print(ds)


# =====================================================================================
# BLOC 2 · Répartition des classes dans chaque split
# =====================================================================================
# QUOI : un tableau avec, pour train / validation / test, le nombre d'images par classe.
# POURQUOI : si une maladie est rare, le modèle la reconnaîtra mal ; il faut le savoir.
#
# FONCTIONS : pd.Series(ds[split]["label"]).value_counts()
#             pd.DataFrame({...}) pour mettre les 3 splits côte à côte

repartition = None  # TODO

verifier(repartition is not None, "Bloc 2 : calcule le tableau repartition.", "Bloc 2 : répartition calculée")
print(repartition)


# =====================================================================================
# BLOC 3 · Grille d'images : 4 exemples par classe
# =====================================================================================
# QUOI : une figure de 3 lignes (une par classe) x 4 colonnes, enregistrée dans
#        docs/figures/apercu_classes.png (elle ira dans le mémoire).
# POURQUOI : regarder les photos montre les conditions de prise de vue (terrain en Ouganda,
#        fonds variés, lumière naturelle). Le modèle risque d'échouer sur des photos très différentes.
#
# FONCTIONS : plt.subplots(3, 4) renvoie (fig, axes) ; axes[ligne, colonne].imshow(image)
#             ds["train"][i]["image"] est une image PIL ; ax.axis("off") ; ax.set_title(...)
#             plt.savefig(chemin)
# ASTUCE : pour trouver les indices des images de la classe c :
#             [i for i, l in enumerate(ds["train"]["label"]) if l == c][:4]

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIGURE = "docs/figures/apercu_classes.png"
# TODO


verifier(os.path.exists(FIGURE), f"Bloc 3 : enregistre la grille dans {FIGURE}.", f"Bloc 3 : grille enregistrée ({FIGURE})")

print("\n🎉 Exploration terminée. Ouvre la grille, et note dans docs/analyse.md :")
print("   équilibre des classes, conditions de prise de vue, risques sur des photos réelles.")

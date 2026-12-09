# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "accelerate",
#     "datasets",
#     "huggingface_hub",
#     "matplotlib",
#     "numpy",
#     "pillow",
#     "requests",
#     "scikit-learn",
#     "torch",
#     "transformers",
# ]
# ///
#
# =====================================================================================
#  S02 · Maladies des feuilles · SCRIPT 03 : ÉVALUATION + PHOTOS RÉELLES
#  Niveau d'aide : MOYEN
# =====================================================================================
#
#  OBJECTIF (critères du sujet) : accuracy ≥ 90 % sur le test, matrice de confusion
#  commentée, et test sur 5 photos HORS dataset pour montrer les limites du modèle.
#
#  AVANT : mets 5 photos dans test_images/ (noms ci-dessous), commit + git push
#          (le job les lit sur GitHub, il ne voit pas ton PC).
#  OÙ LE LANCER : .\job.ps1 -Script scripts\03_evaluation.py -Flavor t4-small
#  Puis tâche VS Code "Récupérer les figures d'évaluation".
#
#  DOC UTILE :
#   - pipeline image-classification : https://huggingface.co/docs/transformers/main_classes/pipelines
#   - Matrice de confusion : https://scikit-learn.org/stable/modules/generated/sklearn.metrics.ConfusionMatrixDisplay.html
# =====================================================================================

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def verifier(condition, message_si_pas_bon, message_si_bon):
    if not condition:
        raise SystemExit(f"\n❌ PAS ENCORE BON : {message_si_pas_bon}\n")
    print(f"✅ {message_si_bon}")


def publier(fichier):
    """(DONNÉ) Envoie un fichier dans le dossier eval/ de la repo du modèle."""
    from huggingface_hub import upload_file
    upload_file(path_or_fileobj=fichier, path_in_repo=f"eval/{fichier}", repo_id=MODEL_ID)
    print(f"   → envoyé : https://huggingface.co/{MODEL_ID}/blob/main/eval/{fichier}")


HF_ORG = os.environ.get("HF_ORG", "ynov")
GROUPE = os.environ.get("GROUPE", "groupeA")
MODEL_ID = f"{HF_ORG}/datalab-s02-maladies-feuilles-{GROUPE}"
DATASET_ID = "AI-Lab-Makerere/beans"
GITHUB_REPO = os.environ.get("GITHUB_REPO", "Ynov-DataLab-Comp/s02-maladies-feuilles")  # ton repo GitHub (public)
PHOTOS = {  # fichier dans test_images/  :  condition testée
    "01_fond_blanc.jpg": "fond blanc",
    "02_faible_lumiere.jpg": "faible lumière",
    "03_flou.jpg": "flou / de loin",
    "04_terrain.jpg": "photo terrain réelle",
    "05_autre_plante.jpg": "autre espèce (hors périmètre)",
}

from datasets import load_dataset
test = load_dataset(DATASET_ID, split="test").rename_column("labels", "label")
LABELS = test.features["label"].names
vrais = np.array(test["label"])


# =====================================================================================
# BLOC 1 · Prédictions sur le test
# =====================================================================================
# QUOI : un pipeline("image-classification", model=MODEL_ID, device=...) puis une prédiction
#        par image. Le pipeline renvoie, pour chaque image, une liste triée de
#        {"label": nom, "score": proba} : la 1re = la classe prédite.
# ASTUCE : passer une liste d'images + batch_size=32 est bien plus rapide qu'une boucle.
#          Convertis chaque image en RGB : img.convert("RGB")
# RÉSULTAT ATTENDU : predictions = np.array d'indices de classes (LABELS.index(nom))

clf = None          # TODO
predictions = None  # TODO

verifier(predictions is not None and len(predictions) == len(test),
         "Bloc 1 : crée clf et le tableau predictions.", "Bloc 1 : prédictions faites")


# =====================================================================================
# BLOC 2 · Chiffres + matrice de confusion
# =====================================================================================
# QUOI : classification_report (scikit-learn) et ConfusionMatrixDisplay.from_predictions,
#        figure enregistrée dans "matrice_confusion.png" puis publier("matrice_confusion.png").
# À COMMENTER ensuite dans le mémoire : entre quelles classes le modèle se trompe-t-il ?
#        (souvent les 2 maladies entre elles, rarement avec "healthy")

# TODO


verifier(os.path.exists("matrice_confusion.png"), "Bloc 2 : enregistre matrice_confusion.png.", "Bloc 2 : matrice enregistrée")


# =====================================================================================
# BLOC 3 · Les images mal classées
# =====================================================================================
# QUOI : une figure avec jusqu'à 6 images du test où vrai != prédit, avec en titre
#        "vrai : X / prédit : Y". Fichier "erreurs.png", puis publier.
# ASTUCE : indices des erreurs = np.where(vrais != predictions)[0]

# TODO


verifier(os.path.exists("erreurs.png"), "Bloc 3 : enregistre erreurs.png.", "Bloc 3 : erreurs enregistrées")


# =====================================================================================
# BLOC 4 · Les 5 photos hors dataset
# =====================================================================================
# POURQUOI : le dataset ne contient que des feuilles de haricot photographiées au champ.
#            On teste ce qui se passe ailleurs. Point clé pour le mémoire : le modèle n'a
#            PAS de classe "inconnu", il répondra toujours une des 3 classes, même pour
#            une autre plante, parfois avec une confiance élevée.
# QUOI : pour chaque photo, la télécharger depuis GitHub, la faire prédire par clf,
#        l'afficher avec "condition + classe prédite + score". Fichier "photos_reelles.png".
# FONCTIONS : URL = f"https://raw.githubusercontent.com/{GITHUB_REPO}/main/test_images/{fichier}"
#             requests.get(URL).content puis Image.open(io.BytesIO(...)).convert("RGB")
#             (si status_code != 200, la photo n'est pas sur GitHub : affiche-le au lieu de planter)

import io
import requests
from PIL import Image

# TODO


verifier(os.path.exists("photos_reelles.png"), "Bloc 4 : enregistre photos_reelles.png.", "Bloc 4 : photos réelles testées")
print("\n🎉 Évaluation terminée : récupère les figures (tâche VS Code) et commente-les dans le mémoire.")

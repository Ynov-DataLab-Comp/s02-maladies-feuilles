# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "accelerate",
#     "datasets",
#     "huggingface_hub",
#     "matplotlib",
#     "numpy",
#     "pandas",
#     "pillow",
#     "protobuf",
#     "requests",
#     "scikit-learn",
#     "sentencepiece",
#     "torch",
#     "transformers",
# ]
# ///

# S02 · Maladies des feuilles de plantes · Évaluation, figures, analyse d'erreurs
# Lancer sur GPU Hugging Face : tâche VS Code "HF Job : lancer un script"
#   ou  .\job.ps1 -Script scripts\03_evaluation.py -Flavor t4-small

import os
import matplotlib
matplotlib.use("Agg")   # pas d'écran : les figures sont enregistrées en fichiers
import pandas as pd
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30); pd.set_option("display.max_colwidth", 80)

# 03 · Évaluation
# Matrice de confusion, F1 par classe, erreurs, et test sur des photos hors dataset.

# Config du groupe : lue dans projet.env (passée par job.ps1 / local.ps1)
HF_ORG = os.environ.get("HF_ORG", "ynov")   # défini dans projet.env
GROUPE = os.environ.get("GROUPE", "groupeA")       # défini dans projet.env
MODEL_ID = f"{HF_ORG}/datalab-s02-maladies-feuilles-{GROUPE}"
DATASET_ID = "AI-Lab-Makerere/beans"
CHECKPOINT = "google/vit-base-patch16-224"
GITHUB_REPO = f"Ynov-DataLab-Comp/s02-maladies-feuilles-{GROUPE}"   # repo du groupe (public) pour lire test_images/

# Création des repos dans le resource group Ynov du labo (sinon le Hub refuse l'écriture)
from huggingface_hub import create_repo
RESOURCE_GROUP_ID = os.environ.get("RESOURCE_GROUP_ID") or None
def creer_repo(repo_id, repo_type="model"):
    create_repo(repo_id, repo_type=repo_type, exist_ok=True, resource_group_id=RESOURCE_GROUP_ID)
creer_repo(MODEL_ID)

from datasets import load_dataset
ds = load_dataset(DATASET_ID)
if "labels" != "label":
    ds = ds.rename_column("labels", "label")
LABELS = ds["train"].features["label"].names
print(ds); print(LABELS)

from huggingface_hub import upload_file
def publier_figure(path):
    """Envoie une figure / un CSV dans le repo du modèle (dossier eval/) pour la récupérer et la mettre dans docs/figures/."""
    upload_file(path_or_fileobj=path, path_in_repo=f"eval/{path}", repo_id=MODEL_ID)
    print("→", f"https://huggingface.co/{MODEL_ID}/blob/main/eval/{path}")

import torch, numpy as np, pandas as pd, matplotlib.pyplot as plt
from transformers import pipeline
from sklearn.metrics import classification_report, ConfusionMatrixDisplay, accuracy_score, f1_score
dev = 0 if torch.cuda.is_available() else -1

def evaluer(model_id):
    clf = pipeline("image-classification", model=model_id, device=dev)
    l2i = {l: i for i, l in enumerate(LABELS)}
    preds = clf([x["image"].convert("RGB") for x in ds["test"]], batch_size=32)
    return clf, np.array([l2i[p[0]["label"]] for p in preds])

clf, y_pred = evaluer(MODEL_ID)
y_true = np.array(ds["test"]["label"])
print("Accuracy :", round(accuracy_score(y_true, y_pred), 3), "| F1 macro :", round(f1_score(y_true, y_pred, average="macro"), 3))
print(classification_report(y_true, y_pred, target_names=LABELS, digits=3))
ConfusionMatrixDisplay.from_predictions(y_true, y_pred, display_labels=LABELS, xticks_rotation=30)
plt.tight_layout(); plt.savefig("confusion_matrix.png", dpi=120); publier_figure("confusion_matrix.png")

# Images mal classées

errs = np.where(y_true != y_pred)[0]
print(len(errs), "erreurs")
fig, axes = plt.subplots(1, max(1, min(6, len(errs))), figsize=(18, 3.5), squeeze=False)
for ax, k in zip(axes[0], errs[:6]):
    ax.imshow(ds["test"][int(k)]["image"]); ax.axis("off")
    ax.set_title(f"vrai: {LABELS[y_true[k]]}\nprédit: {LABELS[y_pred[k]]}", fontsize=9)
plt.tight_layout(); plt.savefig("erreurs.png", dpi=110); publier_figure("erreurs.png")

# Photos hors dataset
# Mettre les photos dans `test_images/` du repo GitHub (public), les commiter, puis lancer cette cellule.

from PIL import Image
import requests, io
RAW = f"https://raw.githubusercontent.com/{GITHUB_REPO}/main/test_images"
PHOTOS = {
"01_fond_blanc.jpg": "fond blanc",
"02_faible_lumiere.jpg": "faible lumière",
"03_flou.jpg": "flou / de loin",
"04_terrain.jpg": "photo terrain réelle",
"05_autre_plante.jpg": "autre espèce (hors périmètre)",
}
fig, axes = plt.subplots(1, len(PHOTOS), figsize=(18, 4))
for ax, (f, cond) in zip(axes, PHOTOS.items()):
    rep = requests.get(f"{RAW}/{f}")
    if rep.status_code != 200:
        ax.set_title(f"{f} introuvable", fontsize=8); ax.axis("off"); continue
    img = Image.open(io.BytesIO(rep.content)).convert("RGB")
    top = clf(img)[0]
    ax.imshow(img); ax.axis("off"); ax.set_title(f"{cond}\n{top['label']} ({top['score']:.0%})", fontsize=9)
plt.tight_layout(); plt.savefig("photos_reelles.png", dpi=110); publier_figure("photos_reelles.png")

# Commentaire (→ mémoire)
# - Confusions principales :
# - Comportement hors conditions du dataset :
# - Le modèle n'a pas de classe "inconnu" : il répond toujours une des classes, même hors périmètre.

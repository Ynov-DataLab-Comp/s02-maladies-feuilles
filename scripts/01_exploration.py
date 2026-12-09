# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "datasets",
#     "matplotlib",
#     "pandas",
# ]
# ///

# S02 · Maladies des feuilles de plantes · Exploration des données
# Lancer en LOCAL (lit les fichiers du repo) : tâche VS Code "Local : lancer un script"
#   ou  .\local.ps1 -Script scripts\01_exploration.py

import os
import matplotlib
matplotlib.use("Agg")   # pas d'écran : les figures sont enregistrées en fichiers
import pandas as pd
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30); pd.set_option("display.max_colwidth", 80)

# 01 · Exploration des images
# Répartition des classes, aperçu des images, conditions de prise de vue.

# Config du groupe : lue dans projet.env (passée par job.ps1 / local.ps1)
HF_ORG = os.environ.get("HF_ORG", "datalab-comp-ynov")   # défini dans projet.env
GROUPE = os.environ.get("GROUPE", "groupeA")       # défini dans projet.env
MODEL_ID = f"{HF_ORG}/s02-maladies-feuilles-{GROUPE}"
DATASET_ID = "AI-Lab-Makerere/beans"
CHECKPOINT = "google/vit-base-patch16-224"
GITHUB_REPO = f"Ynov-DataLab-Comp/s02-maladies-feuilles-{GROUPE}"   # repo du groupe (public) pour lire test_images/

from datasets import load_dataset
ds = load_dataset(DATASET_ID)
if "labels" != "label":
    ds = ds.rename_column("labels", "label")
LABELS = ds["train"].features["label"].names
print(ds); print(LABELS)

# Répartition des classes

import pandas as pd
pd.DataFrame({k: pd.Series(ds[k]["label"]).map(dict(enumerate(LABELS))).value_counts() for k in ds})

# Aperçu : 4 images par classe

import matplotlib.pyplot as plt
fig, axes = plt.subplots(len(LABELS), 4, figsize=(12, 2.6 * len(LABELS)))
labels_train = ds["train"]["label"]
for c, name in enumerate(LABELS):
    idx = [k for k, l in enumerate(labels_train) if l == c][:4]
    for j, k in enumerate(idx):
        axes[c, j].imshow(ds["train"][k]["image"]); axes[c, j].axis("off")
    axes[c, 0].set_title(name, loc="left")
plt.tight_layout(); plt.savefig("docs/figures/apercu_classes.png", dpi=110)

# Observations (→ `docs/analyse.md`)
# - Équilibre des classes :
# - Fonds / lumière / cadrage :
# - Ce qui risque de poser problème sur des photos réelles :

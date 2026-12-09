# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "accelerate",
#     "datasets",
#     "huggingface_hub",
#     "numpy",
#     "pillow",
#     "scikit-learn",
#     "torch",
#     "torchvision",
#     "transformers",
# ]
# ///
#
# =====================================================================================
#  S02 · Maladies des feuilles · SCRIPT 02 : FINE-TUNING D'UN MODÈLE DE VISION (ViT)
#  Niveau d'aide : MOYEN
# =====================================================================================
#
#  OBJECTIF : fine-tuner ViT (Vision Transformer, pré-entraîné sur ImageNet) pour
#  reconnaître 3 classes de feuilles de haricot. Objectif du sujet : accuracy ≥ 90 % sur le test.
#
#  OÙ LE LANCER :
#   1. Test rapide en local (quelques images, 1 epoch, rien n'est publié) :
#        .\local.ps1 -Script scripts\02_training.py -Rapide
#   2. Puis git push et GPU Hugging Face :
#        .\job.ps1 -Script scripts\02_training.py -Flavor t4-small
#
#  DOC UTILE :
#   - Tuto officiel, le plus proche de ce sujet :
#     https://huggingface.co/docs/transformers/tasks/image_classification
#   - Le modèle : https://huggingface.co/google/vit-base-patch16-224
#   - Transformations d'images (torchvision) : https://pytorch.org/vision/stable/transforms.html
# =====================================================================================

import os


def verifier(condition, message_si_pas_bon, message_si_bon):
    if not condition:
        raise SystemExit(f"\n❌ PAS ENCORE BON : {message_si_pas_bon}\n")
    print(f"✅ {message_si_bon}")


HF_ORG = os.environ.get("HF_ORG", "ynov")
GROUPE = os.environ.get("GROUPE", "groupeA")
RESOURCE_GROUP_ID = os.environ.get("RESOURCE_GROUP_ID") or None
MODEL_ID = f"{HF_ORG}/datalab-s02-maladies-feuilles-{GROUPE}"
DATASET_ID = "AI-Lab-Makerere/beans"
CHECKPOINT = "google/vit-base-patch16-224"
TEST_RAPIDE = os.environ.get("TEST_RAPIDE") == "1"
if TEST_RAPIDE:
    print("⚡ MODE TEST RAPIDE : petit échantillon, 1 epoch, rien n'est publié")


# =====================================================================================
# BLOC 1 · Charger le dataset (comme dans le script 01)
# =====================================================================================
# QUOI : ds avec une colonne "label", et LABELS = noms des classes.
# Le mode test rapide est DÉJÀ géré juste après (on garde 32 images par split).

ds = None      # TODO
LABELS = None  # TODO

verifier(ds is not None and LABELS is not None, "Bloc 1 : charge ds et LABELS (voir script 01).", "Bloc 1 : dataset chargé")
if TEST_RAPIDE:
    for split in ds:
        ds[split] = ds[split].select(range(32))


# =====================================================================================
# BLOC 2 · Préparer les images (data augmentation)
# =====================================================================================
# QUOI : transformer chaque image en tenseur de la taille et du format attendus par ViT.
# POURQUOI :
#   - ViT attend des images 224x224, normalisées avec SA moyenne / SON écart-type.
#     Ces valeurs sont dans le "image processor" du modèle :
#       proc = AutoImageProcessor.from_pretrained(CHECKPOINT)
#       proc.size["height"], proc.image_mean, proc.image_std
#   - DATA AUGMENTATION sur le train seulement : on déforme un peu les images au hasard
#     (recadrage, miroir, luminosité). Le modèle voit des variantes à chaque epoch :
#     il apprend la maladie, pas la photo. ColorJitter = robustesse à la lumière
#     (point d'attention du sujet).
#   - Validation / test : PAS d'augmentation (on veut juger sur les vraies images).
#
# FONCTIONS (torchvision.transforms) :
#   train : Compose([RandomResizedCrop(taille), RandomHorizontalFlip(), ColorJitter(0.3, 0.3, 0.3),
#                    ToTensor(), Normalize(moyenne, ecart_type)])
#   eval  : Compose([Resize(taille), CenterCrop(taille), ToTensor(), Normalize(moyenne, ecart_type)])
#
# La fonction appliquer() ci-dessous est DONNÉE : elle applique une transformation à un
# paquet d'images et range le résultat dans la colonne "pixel_values" (nom attendu par ViT).

from transformers import AutoImageProcessor
from torchvision.transforms import (Compose, RandomResizedCrop, RandomHorizontalFlip, ColorJitter,
                                    Resize, CenterCrop, ToTensor, Normalize)

proc = None              # TODO
transfo_train = None     # TODO
transfo_eval = None      # TODO


def appliquer(transfo):
    def f(batch):
        batch["pixel_values"] = [transfo(img.convert("RGB")) for img in batch["image"]]
        return batch
    return f


verifier(proc is not None and transfo_train is not None and transfo_eval is not None,
         "Bloc 2 : crée proc, transfo_train et transfo_eval.", "Bloc 2 : transformations prêtes")
# set_transform applique la transformation "à la volée", au moment où le Trainer lit les images
ds["train"].set_transform(appliquer(transfo_train))
ds["validation"].set_transform(appliquer(transfo_eval))
ds["test"].set_transform(appliquer(transfo_eval))
print("Taille d'une image transformée :", tuple(ds["train"][0]["pixel_values"].shape), "(attendu : (3, 224, 224))")


# =====================================================================================
# BLOC 3 · Assembler les batchs + métriques (DONNÉ, à lire)
# =====================================================================================
# collate() empile les images d'un batch en un seul tenseur, et les labels en un autre.
import torch
import numpy as np
from sklearn.metrics import accuracy_score, f1_score


def collate(exemples):
    return {"pixel_values": torch.stack([e["pixel_values"] for e in exemples]),
            "labels": torch.tensor([e["label"] for e in exemples])}


def calculer_metriques(p):
    pred = np.argmax(p.predictions, axis=1)
    return {"accuracy": accuracy_score(p.label_ids, pred), "f1_macro": f1_score(p.label_ids, pred, average="macro")}


# =====================================================================================
# BLOC 4 · Charger le modèle
# =====================================================================================
# QUOI : AutoModelForImageClassification à partir de CHECKPOINT, avec 3 classes.
# POURQUOI : ce ViT a été entraîné sur ImageNet (1000 classes). On remplace sa tête
#            par une tête à 3 classes : il faut ignore_mismatched_sizes=True, sinon
#            erreur "size mismatch" (la tête n'a plus la même taille).
#            Pense aussi à id2label / label2id (dictionnaires numéro <-> nom de classe).

from transformers import AutoModelForImageClassification

model = None  # TODO

verifier(model is not None and model.config.num_labels == 3,
         "Bloc 4 : charge le modèle avec num_labels=3 et ignore_mismatched_sizes=True.", "Bloc 4 : modèle chargé")


# =====================================================================================
# BLOC 5 · Réglages + entraînement
# =====================================================================================
# QUOI : TrainingArguments puis Trainer, puis trainer.train().
# RÉGLAGES CONSEILLÉS (même logique que S01, à toi de les écrire) :
#   epochs 4 (1 en test rapide), learning_rate 5e-5, batch 32, eval et save à chaque epoch,
#   garder le meilleur modèle selon "f1_macro", fp16 si GPU, publier sur MODEL_ID (sauf test rapide)
# ⚠️ PIÈGE CLASSIQUE : ajoute remove_unused_columns=False. Sinon le Trainer supprime la
#    colonne "image" (inconnue du modèle) AVANT la transformation, et tout plante.
# Le Trainer reçoit : data_collator=collate, compute_metrics=calculer_metriques, processing_class=proc
#
# La création de la repo dans le resource group Ynov est DONNÉE (sinon publication refusée) :
if not TEST_RAPIDE:
    from huggingface_hub import create_repo
    create_repo(MODEL_ID, exist_ok=True, resource_group_id=RESOURCE_GROUP_ID)

from transformers import TrainingArguments, Trainer

trainer = None  # TODO : args = TrainingArguments(...), trainer = Trainer(...), trainer.train()

verifier(trainer is not None and trainer.state.global_step > 0,
         "Bloc 5 : crée le Trainer et lance trainer.train().", "Bloc 5 : entraînement terminé")


# =====================================================================================
# BLOC 6 · Note sur le test + publication
# =====================================================================================
# QUOI : trainer.evaluate sur ds["test"] (metric_key_prefix="test"), afficher l'accuracy,
#        puis trainer.push_to_hub(...) si pas en test rapide.

resultats = None  # TODO

verifier(resultats is not None and "test_accuracy" in resultats,
         'Bloc 6 : évalue sur ds["test"] avec metric_key_prefix="test".', "Bloc 6 : évaluation faite")
print(f"Accuracy test : {resultats['test_accuracy']:.1%} (objectif ≥ 90 %)")

# TODO : publication


if not TEST_RAPIDE:
    print(f"🎉 Modèle en ligne : https://huggingface.co/{MODEL_ID} (complète la model card !)")

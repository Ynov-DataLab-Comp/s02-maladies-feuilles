import gradio as gr
from pathlib import Path
from transformers import pipeline

MODEL_ID = "datalab-comp-ynov/s02-maladies-feuilles-groupeA"  # à adapter
clf = pipeline("image-classification", model=MODEL_ID)

def predict(img):
    return {r["label"]: r["score"] for r in clf(img)}

exemples = [[str(p)] for p in sorted(Path("examples").glob("*.jpg"))]

gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="Photo"),
    outputs=gr.Label(num_top_classes=3, label="Prédiction"),
    title="Maladies des feuilles de plantes",
    description="Classer une photo de feuille : saine ou malade (et quelle maladie). Parfait pour découvrir la vision.",
    examples=exemples or None,
).launch()

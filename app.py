import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from tensorflow import keras

ROOT = Path(__file__).parent
MODEL_PATH = ROOT / "models" / "neu_defect_cnn.keras"
CLASSES_PATH = ROOT / "models" / "class_names.json"
SAMPLES_DIR = ROOT / "samples"
IMG_SIZE = (200, 200)

st.set_page_config(page_title="Steel Defect Detector", page_icon="🔍", layout="centered")


@st.cache_resource
def load_model_and_classes():
    model = keras.models.load_model(MODEL_PATH)
    classes = json.loads(CLASSES_PATH.read_text())
    return model, classes


def preprocess(img: Image.Image) -> np.ndarray:
    """Same steps as training: grayscale, 200x200, shape (1, 200, 200, 1).
    No /255 here - the model has a Rescaling layer inside."""
    img = img.convert("L").resize(IMG_SIZE)
    arr = np.asarray(img, dtype="float32")
    return arr[None, ..., None]


def predict(model, classes, img):
    probs = model.predict(preprocess(img), verbose=0)[0]
    return pd.Series(probs, index=classes).sort_values(ascending=False)


st.title("Steel Surface Defect Detector")
st.write(
    "A CNN trained on the **NEU-DET** dataset classifies hot-rolled steel strip "
    "surface defects into 6 types. Upload an image or pick a sample."
)

model, classes = load_model_and_classes()

source = st.radio("Image source", ["Sample image", "Upload my own"], horizontal=True)

image = None
if source == "Sample image":
    samples = sorted(p.name for p in SAMPLES_DIR.glob("*.jpg"))
    choice = st.selectbox("Choose a sample", samples)
    if choice:
        image = Image.open(SAMPLES_DIR / choice)
else:
    up = st.file_uploader("Upload a grayscale steel surface image", type=["jpg", "jpeg", "png", "bmp"])
    if up:
        image = Image.open(up)

if image is not None:
    col1, col2 = st.columns(2)
    with col1:
        st.image(image, caption="Input image", use_container_width=True)
    with col2:
        probs = predict(model, classes, image)
        top, conf = probs.index[0], probs.iloc[0]
        st.metric("Predicted defect", top.replace("_", " ").title(), f"{conf:.1%} confidence")
        if conf < 0.6:
            st.warning("Low confidence - this image may differ from the training data.")
        st.bar_chart(probs)

with st.expander("About this model"):
    st.markdown(
        "- Dataset: NEU-DET (1,800 images, 6 balanced classes, 200x200 grayscale)\n"
        "- Model: small CNN with augmentation and batch norm (Keras)\n"
        "- Works best on images that look like the training data; it is not a general photo classifier."
    )
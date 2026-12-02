import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image

print("look here--------------------------------------")
print(tf.__version__)
print("look here--------------------------------------")
CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]  # must match training order
IMG_SIZE = (224, 224)  # must match training size

@st.cache_resource
def load_model():
    return tf.keras.models.load_model("waste_model.keras")

model = load_model()

st.title("Waste Sorting Classifier")
st.write("Upload or capture a photo of a waste item.")

source = st.radio("Input", ["Upload", "Camera"], horizontal=True)
file = st.file_uploader("Image", type=["jpg", "jpeg", "png"]) if source == "Upload" else st.camera_input("Take a photo")

if file:
    img = Image.open(file).convert("RGB")
    st.image(img, use_container_width=True)
    x = np.expand_dims(np.array(img.resize(IMG_SIZE), dtype="float32"), 0)
    # x = tf.keras.applications.mobilenet_v2.preprocess_input(x)  # uncomment ONLY if the model doesn't include it
    probs = model.predict(x)[0]
    top = int(np.argmax(probs))
    st.subheader(f"Prediction: {CLASSES[top]} ({probs[top]*100:.1f}%)")
    st.bar_chart({c: float(p) for c, p in zip(CLASSES, probs)})
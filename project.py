import io
import base64
import streamlit as st
import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model

# ---------- Settings (must match your training notebook) ----------
MODEL_PATH = "model.h5"
LABELS = ['glioma', 'meningioma', 'notumor', 'pituitary']
IMAGE_SIZE = 150
NORMALIZE = True  # set to False if you did NOT divide by 255 during training

DISPLAY_NAMES = {
    'glioma': 'Glioma',
    'meningioma': 'Meningioma',
    'notumor': 'No Tumor',
    'pituitary': 'Pituitary Tumor',
}

st.set_page_config(page_title="Brain Tumor MRI Classification", page_icon="🧠", layout="wide")


@st.cache_resource
def get_model():
    return load_model(MODEL_PATH)


model = get_model()


def preprocess(img: Image.Image) -> np.ndarray:
    img = img.convert("RGB")
    img = img.resize((IMAGE_SIZE, IMAGE_SIZE))
    arr = np.array(img, dtype="float32")
    if NORMALIZE:
        arr = arr / 255.0
    return np.expand_dims(arr, axis=0)


# ---------- UI ----------
st.title("🧠 Brain Tumor MRI Classification")
st.write("Upload a brain MRI image and get the prediction instantly.")

uploaded = st.file_uploader("Choose an MRI image", type=["jpg", "jpeg", "png"])

if uploaded is not None:
    image_bytes = uploaded.getvalue()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    with st.spinner("Analyzing..."):
        preds = model.predict(preprocess(image))[0]

    idx = int(np.argmax(preds))
    label = LABELS[idx]
    confidence = float(preds[idx]) * 100

    col_img, col_res = st.columns(2)

    with col_img:
        st.subheader("Uploaded Image")
        mime = uploaded.type or "image/jpeg"
        b64 = base64.b64encode(image_bytes).decode()
        st.markdown(
            f'<img src="data:{mime};base64,{b64}" style="width:100%; border-radius:8px;">',
            unsafe_allow_html=True,
        )

    with col_res:
        st.subheader("Prediction Result")
        if label == "notumor":
            st.success(f"✅ {DISPLAY_NAMES[label]}")
        else:
            st.error(f"⚠️ {DISPLAY_NAMES[label]}")
        st.metric("Confidence", f"{confidence:.2f}%")

        st.markdown("**Class probabilities**")
        for name, p in zip(LABELS, preds):
            st.write(f"{DISPLAY_NAMES[name]}: {p * 100:.2f}%")
            st.progress(float(p))

    st.caption("This result is for educational purposes only and is not a medical diagnosis.")
import streamlit as st
import numpy as np
from PIL import Image
from preprocessing import preprocess_image
from model_loader import load_model

st.set_page_config(
    page_title="Chest X-Ray Classifier",
    page_icon="🩻"
)

st.title("Chest X-Ray Classifier")
st.write("Upload a chest X-ray to classify it using VGG16.")

st.warning(
    "Educational demo only. Not for medical diagnosis."
)


@st.cache_resource
def get_model():
    return load_model()


uploaded = st.file_uploader(
    "Upload an X-ray image",
    type=["jpg", "jpeg", "png"]
)

if uploaded is not None:
    try:
        image = Image.open(uploaded)
        st.image(image, caption="Uploaded X-ray")

        if st.button("Predict"):
            with st.spinner("Analyzing image..."):
                model = get_model()
                batch = np.expand_dims(
                    preprocess_image(image), axis=0
                )
                score = float(
                    model.predict(batch, verbose=0)[0][0]
                )

            label = "PNEUMONIA" if score >= 0.5 else "NORMAL"
            st.subheader(f"Prediction: {label}")
            st.write(f"Pneumonia score: {score:.2%}")
            st.write(f"Normal score: {1 - score:.2%}")
            st.progress(score)

    except Exception as exc:
        st.error(f"Could not process image: {exc}")

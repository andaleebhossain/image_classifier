import streamlit as st
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input, decode_predictions
from PIL import Image
import numpy as np

model = MobileNetV2(weights="./models/mobilenet_v2.h5")

def preprocess_image(image):
    image = image.convert("RGB")
    image = image.resize((224, 224))
    img = np.array(image)
    img = preprocess_input(img)
    img = np.expand_dims(img, axis=0)
    return img

def classify_image(image):
    processed = preprocess_image(image)
    preds = model.predict(processed)
    return decode_predictions(preds, top=3)[0]

def main():
    st.set_page_config(page_title="Image Classifier", page_icon="🌇", layout="centered")
    st.title("Image Classifier")
    st.write("Upload an image")

    uploaded_file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])
    if uploaded_file:
        st.image(uploaded_file, caption="Uploaded Image", use_container_width=True)
        if st.button("Classify Image"):
            with st.spinner("Analyzing..."):
                image = Image.open(uploaded_file)
                predictions = classify_image(image)
                st.subheader("Predictions")
                for _, label, score in predictions:
                    st.write(f"**{label}**: {score:.2%}")

if __name__ == "__main__":
    main()
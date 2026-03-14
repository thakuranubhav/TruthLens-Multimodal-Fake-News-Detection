import streamlit as st
import torch
from PIL import Image

from model import FakeNewsClassifier
from feature_extractor import extract_features


device = "cuda" if torch.cuda.is_available() else "cpu"


model = FakeNewsClassifier().to(device)

model.load_state_dict(
    torch.load("classifier.pt",map_location=device)
)

model.eval()


st.title("TruthLens: Multimodal Fake News Detection")

st.write(
"""
Upload a news image and enter the headline to detect
whether the news is **Fake or Real**.
"""
)


text_input = st.text_area(
    "Enter News Headline"
)


uploaded_file = st.file_uploader(
    "Upload News Image",
    type=["jpg","png","jpeg"]
)


if st.button("Detect Fake News"):

    if uploaded_file is None or text_input == "":

        st.warning("Please provide both text and image")

    else:

        image = Image.open(uploaded_file).convert("RGB")

        st.image(image,caption="Uploaded Image",width="stretch")

        features = extract_features(text_input,image)

        with torch.no_grad():

            output = model(features)

        probs = torch.softmax(output,dim=1)

        prediction = torch.argmax(probs,dim=1).item()

        confidence = probs[0][prediction].item()


        if prediction == 1:

            st.error(
                f"Prediction: Fake News (Confidence: {confidence:.2f})"
            )

        else:

            st.success(
                f"Prediction: Real News (Confidence: {confidence:.2f})"
            )
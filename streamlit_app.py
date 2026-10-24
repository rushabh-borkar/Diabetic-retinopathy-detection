
import requests
import streamlit as st
from PIL import Image
from io import BytesIO

API_URL = "http://127.0.0.1:8000/predict"

st.set_page_config(
    page_title="Retinopathy Detection",
    page_icon="👁️",
    layout="centered",
)

st.title("Diabetic Retinopathy Detection")
st.write(
    "Upload a retinal fundus image to obtain a prediction "
    "from the trained five-class ResNet-18 model."
)

st.warning(
    "Educational prototype only. This model is not a diagnostic "
    "tool and must not be used to make medical decisions."
)

uploaded_file = st.file_uploader(
    "Choose a retinal image",
    type=["jpg", "jpeg", "png", "webp"],
)

if uploaded_file is not None:
    image_bytes = uploaded_file.getvalue()
    image = Image.open(BytesIO(image_bytes)).convert("RGB")

    st.image(image, caption="Uploaded retinal image", width="stretch")

    if st.button("Analyze image", type="primary"):
        try:
            with st.spinner("Running model inference..."):
                response = requests.post(
                    API_URL,
                    files={
                        "file": (
                            uploaded_file.name,
                            image_bytes,
                            uploaded_file.type or "image/png",
                        )
                    },
                    timeout=120,
                )

            response.raise_for_status()
            result = response.json()

            st.subheader("Prediction")
            st.write(f"**Predicted grade:** {result['predicted_grade']}")
            st.metric(
                "Model confidence",
                f"{result['confidence']:.1%}",
            )

            st.subheader("Class probabilities")

            probabilities = result["probabilities"]
            st.bar_chart(probabilities)

            with st.expander("View numerical probabilities"):
                for grade, probability in probabilities.items():
                    st.write(f"**{grade}:** {probability:.2%}")

        except requests.exceptions.ConnectionError:
            st.error(
                "Cannot connect to FastAPI. Start the API on port 8000 first."
            )
        except requests.exceptions.RequestException as error:
            st.error(f"API request failed: {error}")

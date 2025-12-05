import streamlit as st
import requests
import pandas as pd

# Page Config
st.set_page_config(
    page_title="Breast Cancer Diagnosis AI",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for premium look
st.markdown(
    """
<style>
    .main {
        background-color: #f8f9fa;
    }
    .stButton>button {
        width: 100%;
        background-color: #ff4b4b;
        color: white;
        border-radius: 5px;
        height: 50px;
        font-size: 18px;
        font-weight: 600;
    }
    .stButton>button:hover {
        background-color: #ff2b2b;
    }
    .css-1d391kg {
        padding-top: 1rem;
    }
    h1 {
        color: #2c3e50;
        font-family: 'Helvetica Neue', sans-serif;
    }
    h2, h3 {
        color: #34495e;
    }
</style>
""",
    unsafe_allow_html=True,
)

# Title and Header
st.title("🩺 Breast Cancer Diagnosis Assistant")
st.markdown("### Powered by K-Nearest Neighbors (KNN) Machine Learning")
st.markdown("---")

# Sidebar
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/3004/3004458.png", width=100)
    st.header("About")
    st.info(
        "This application uses a Machine Learning model to predict "
        "whether a breast mass is benign or malignant based on digitized image features."
    )
    st.markdown("---")
    st.write("**Model:** KNN (Optimized)")
    st.write("**Accuracy:** ~97%")

    st.markdown("### Configuration")
    api_url = st.text_input("API URL", value="http://127.0.0.1:8000/predict")

# Input Form
st.header("Patient Data Input")

with st.form("prediction_form"):
    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("Mean Features")
        radius_mean = st.number_input("Radius (Mean)", value=14.0, format="%.4f")
        texture_mean = st.number_input("Texture (Mean)", value=19.0, format="%.4f")
        perimeter_mean = st.number_input("Perimeter (Mean)", value=90.0, format="%.4f")
        area_mean = st.number_input("Area (Mean)", value=650.0, format="%.4f")
        smoothness_mean = st.number_input("Smoothness (Mean)", value=0.1, format="%.4f")
        compactness_mean = st.number_input(
            "Compactness (Mean)", value=0.1, format="%.4f"
        )
        concavity_mean = st.number_input("Concavity (Mean)", value=0.09, format="%.4f")
        concave_points_mean = st.number_input(
            "Concave Points (Mean)", value=0.05, format="%.4f"
        )
        symmetry_mean = st.number_input("Symmetry (Mean)", value=0.18, format="%.4f")
        fractal_dimension_mean = st.number_input(
            "Fractal Dimension (Mean)", value=0.06, format="%.4f"
        )

    with col2:
        st.subheader("Standard Error (SE)")
        radius_se = st.number_input("Radius (SE)", value=0.4, format="%.4f")
        texture_se = st.number_input("Texture (SE)", value=1.2, format="%.4f")
        perimeter_se = st.number_input("Perimeter (SE)", value=2.8, format="%.4f")
        area_se = st.number_input("Area (SE)", value=40.0, format="%.4f")
        smoothness_se = st.number_input("Smoothness (SE)", value=0.007, format="%.4f")
        compactness_se = st.number_input("Compactness (SE)", value=0.025, format="%.4f")
        concavity_se = st.number_input("Concavity (SE)", value=0.03, format="%.4f")
        concave_points_se = st.number_input(
            "Concave Points (SE)", value=0.01, format="%.4f"
        )
        symmetry_se = st.number_input("Symmetry (SE)", value=0.02, format="%.4f")
        fractal_dimension_se = st.number_input(
            "Fractal Dimension (SE)", value=0.003, format="%.4f"
        )

    with col3:
        st.subheader("Worst Features")
        radius_worst = st.number_input("Radius (Worst)", value=16.0, format="%.4f")
        texture_worst = st.number_input("Texture (Worst)", value=25.0, format="%.4f")
        perimeter_worst = st.number_input(
            "Perimeter (Worst)", value=107.0, format="%.4f"
        )
        area_worst = st.number_input("Area (Worst)", value=880.0, format="%.4f")
        smoothness_worst = st.number_input(
            "Smoothness (Worst)", value=0.13, format="%.4f"
        )
        compactness_worst = st.number_input(
            "Compactness (Worst)", value=0.25, format="%.4f"
        )
        concavity_worst = st.number_input(
            "Concavity (Worst)", value=0.27, format="%.4f"
        )
        concave_points_worst = st.number_input(
            "Concave Points (Worst)", value=0.1, format="%.4f"
        )
        symmetry_worst = st.number_input("Symmetry (Worst)", value=0.29, format="%.4f")
        fractal_dimension_worst = st.number_input(
            "Fractal Dimension (Worst)", value=0.08, format="%.4f"
        )

    submit_button = st.form_submit_button("Generate Prediction")

# Prediction Logic
if submit_button:
    payload = {
        "radius_mean": radius_mean,
        "texture_mean": texture_mean,
        "perimeter_mean": perimeter_mean,
        "area_mean": area_mean,
        "smoothness_mean": smoothness_mean,
        "compactness_mean": compactness_mean,
        "concavity_mean": concavity_mean,
        "concave_points_mean": concave_points_mean,
        "symmetry_mean": symmetry_mean,
        "fractal_dimension_mean": fractal_dimension_mean,
        "radius_se": radius_se,
        "texture_se": texture_se,
        "perimeter_se": perimeter_se,
        "area_se": area_se,
        "smoothness_se": smoothness_se,
        "compactness_se": compactness_se,
        "concavity_se": concavity_se,
        "concave_points_se": concave_points_se,
        "symmetry_se": symmetry_se,
        "fractal_dimension_se": fractal_dimension_se,
        "radius_worst": radius_worst,
        "texture_worst": texture_worst,
        "perimeter_worst": perimeter_worst,
        "area_worst": area_worst,
        "smoothness_worst": smoothness_worst,
        "compactness_worst": compactness_worst,
        "concavity_worst": concavity_worst,
        "concave_points_worst": concave_points_worst,
        "symmetry_worst": symmetry_worst,
        "fractal_dimension_worst": fractal_dimension_worst,
    }

    try:
        with st.spinner("Analyzing data..."):
            response = requests.post(api_url, json=payload)

        if response.status_code == 200:
            result = response.json()
            label = result.get("label", "Unknown")

            if label == "Malignant":
                st.error("### ⚠️ Analysis Result: MALIGNANT")
                st.write("The model has detected patterns consistent with malignancy.")
                st.warning(
                    "**Recommendation:** Please consult a medical professional immediately for further diagnostic testing."
                )
            else:
                st.success("### ✅ Analysis Result: BENIGN")
                st.write("The model indicates the mass is likely benign.")
                st.info(
                    "**Recommendation:** Regular check-ups are always recommended to monitor health."
                )
        else:
            st.error(f"Error from API (Status {response.status_code}): {response.text}")

    except requests.exceptions.ConnectionError:
        st.error("❌ Could not connect to the Backend API.")
        st.markdown("Ensure the API is running: `uvicorn src.backend:app --reload`")
    except Exception as e:
        st.error(f"An unexpected error occurred: {e}")

import streamlit as st
import pandas as pd
import joblib

# Load model
model = joblib.load("breast_cancer_model.pkl")

st.title("🔬 Breast Cancer Prediction (Logistic Regression)")

st.write("Enter some features and check if the tumor is predicted **Benign** or **Malignant**.")

# Example features (3 features for demo simplicity)
mean_radius = st.number_input("Mean Radius", min_value=0.0, max_value=50.0, value=14.0)
mean_texture = st.number_input("Mean Texture", min_value=0.0, max_value=50.0, value=19.0)
mean_smoothness = st.number_input("Mean Smoothness", min_value=0.0, max_value=1.0, value=0.1)

# Put values into DataFrame (columns must match training data)
input_data = pd.DataFrame([[mean_radius, mean_texture, mean_smoothness]],
                          columns=["mean radius", "mean texture", "mean smoothness"])

if st.button("Predict"):
    prediction = model.predict(input_data)[0]
    result = "❌ Malignant" if prediction == 0 else "✅ Benign"
    st.subheader(f"Prediction: {result}")

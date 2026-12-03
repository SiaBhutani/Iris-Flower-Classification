import streamlit as st
import pickle
import numpy as np

# Load trained model
with open('model.pkl', 'rb') as file:
    model = pickle.load(file)

# Page configuration
st.set_page_config(
    page_title="Iris Flower Classification",
    page_icon="🌸",
    layout="centered"
)

# Title
st.title("🌸 Iris Flower Classification")
st.write("Predict the species of an Iris flower using Machine Learning.")

st.divider()

# User Inputs
st.subheader("Enter Flower Measurements")

sepal_length = st.number_input(
    "Sepal Length (cm)", 0.0, 10.0, 5.1
)

sepal_width = st.number_input(
    "Sepal Width (cm)", 0.0, 10.0, 3.5
)

petal_length = st.number_input(
    "Petal Length (cm)", 0.0, 10.0, 1.4
)

petal_width = st.number_input(
    "Petal Width (cm)", 0.0, 10.0, 0.2
)

# Prediction
if st.button("Predict Flower Species"):

    input_data = np.array([[
        sepal_length,
        sepal_width,
        petal_length,
        petal_width
    ]])

    prediction = model.predict(input_data)

    species = [
        "Setosa",
        "Versicolor",
        "Virginica"
    ]

    st.success(
        f"Predicted Flower Species: {species[prediction[0]]}"
    )

    probabilities = model.predict_proba(input_data)[0]

    st.subheader("Prediction Probabilities")

    for name, probability in zip(species, probabilities):
        st.write(f"{name}: {probability * 100:.2f}%")
        st.progress(float(probability))

st.divider()

st.caption("Developed using Python, Scikit-learn and Streamlit")
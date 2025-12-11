import streamlit as st
import joblib
import numpy as np

# Load model + target names
model = joblib.load("iris_model.joblib")
target_names = joblib.load("target_names.joblib")

# --- Page Config ---
st.set_page_config(
    page_title="Iris Flower Classifier 🌸",
    page_icon="🌺",
    layout="centered"
)

# --- Background Image CSS ---
page_bg = """
<style>
[data-testid="stAppViewContainer"] {
    background-image: url("https://images.unsplash.com/photo-1759434188733-03ff6f0d8cc5?q=80&w=1170&auto=format&fit=crop&ixlib=rb-4.1.0&ixid=M3wxMjA3fDB8MHxwaG90by1wYWdlfHx8fGVufDB8fHx8fA%3D%3D");
    background-size: cover;
    background-repeat: no-repeat;
    background-attachment: fixed;
}
[data-testid="stHeader"] {
    background: rgba(0,0,0,0);
}
[data-testid="stSidebar"] {
    background: rgba(255,255,255,0.8);
}
</style>
"""
st.markdown(page_bg, unsafe_allow_html=True)

# --- Title ---
st.title("🌸 Iris Flower Classifier")
st.write("✨ Predict the species of an Iris flower from its features.")

# --- Input Form ---
st.subheader("📏 Enter flower measurements:")

col1, col2 = st.columns(2)
with col1:
    sepal_length = st.number_input("🌿 Sepal length (cm)", 0.0, 10.0, 5.1)
    petal_length = st.number_input("🌼 Petal length (cm)", 0.0, 10.0, 1.4)
with col2:
    sepal_width = st.number_input("🌿 Sepal width (cm)", 0.0, 10.0, 3.5)
    petal_width = st.number_input("🌼 Petal width (cm)", 0.0, 10.0, 0.2)

# --- Prediction ---
if st.button("🔮 Predict"):
    features = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
    prediction = model.predict(features)[0]
    flower = target_names[prediction]

    st.success(f"🌺 Predicted species: **{flower}**")

    if flower.lower() == "setosa":
        st.balloons()
    elif flower.lower() == "versicolor":
        st.snow()

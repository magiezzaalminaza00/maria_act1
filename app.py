import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import os

st.set_page_config(page_title="ML Models Dashboard", layout="wide")
st.title("Interactive ML Dashboard")

try:
    salary_model = pickle.load(open("salary_model.pkl", "rb"))
except FileNotFoundError:
    salary_model = None
    st.warning("salary_model.pkl not found. Salary predictions will be disabled.")

try:
    income_model = pickle.load(open("income_model.pkl", "rb"))
except FileNotFoundError:
    income_model = None
    st.warning("income_model.pkl not found. Income predictions will be disabled.")

try:
    ad_data = pd.read_pickle("advertising-dataset.pkl")
except FileNotFoundError:
    ad_data = None
    st.warning("advertising-dataset.pkl not found. Advertising analysis will be disabled.")

option = st.sidebar.selectbox(
    "Choose Model / Analysis",
    ("Salary Prediction", "Income Prediction", "Advertising Analysis")
)

if option == "Salary Prediction":
    st.header("Salary Prediction Model")
    if salary_model:
        years_exp = st.number_input("Years of Experience", min_value=0.0, max_value=50.0, value=5.0)
        if st.button("Predict Salary"):
            pred = salary_model.predict([[years_exp]])[0]
            pred = round(pred)
            st.success(f"Predicted Salary: ₱{pred:,}")
    else:
        st.error("Salary model is missing. Please upload salary_model.pkl.")

elif option == "Income Prediction":
    st.header("Income Prediction Model")
    if income_model:
        age = st.number_input("Age", min_value=18, max_value=100, value=30)
        experience = st.number_input("Years of Experience", min_value=0, max_value=50, value=5)
        if st.button("Predict Income"):
            pred = income_model.predict([[age, experience]])[0]
            pred = round(pred)
            st.success(f"Predicted Income: ₱{pred:,}")
    else:
        st.error("Income model is missing. Please upload income_model.pkl.")

elif option == "Advertising Analysis":
    st.header("Advertising Dataset Correlation Heatmap")
    if ad_data is not None:
        if st.button("Show Correlation Heatmap"):
            plt.figure(figsize=(8,5))
            sns.heatmap(ad_data.corr(), annot=True, cmap="coolwarm", fmt=".2f")
            plt.title("Advertising Correlation Heatmap")
            st.pyplot(plt)
        
        if st.button("Show Advertising Data Table (Pesos)"):
            ad_display = ad_data.copy()
            for col in ad_display.select_dtypes(include="number").columns:
                ad_display[col] = ad_display[col].round().apply(lambda x: f"₱{x:,.0f}")
            st.dataframe(ad_display)
    else:
        st.error("Advertising dataset is missing. Please upload advertising-dataset.pkl.")

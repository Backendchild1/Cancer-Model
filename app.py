import streamlit as st
import pandas as pd
import joblib

# Load model
model = joblib.load("breast_cancer_model.pkl")  

st.set_page_config(page_title="Breast Cancer Risk Prediction", layout="centered")

st.title(" Breast Cancer Risk Prediction")
st.write("Fill in the details below to predict risk")

# Numerical inputs
numerical_cols = ['Age', 'BMI', 'Menarche_Age', 'Age_First_Pregnancy', 'Menopause_Age',
                  'OCP_Duration_Years', 'HRT_Duration_Years']

# Categorical inputs
categorical_cols = ['Sex',  'Family_History_1st_Degree', 'Family_History_2nd_Degree',
                    'Relative_Under_50', 'BRCA_Mutation', 'Prior_Breast_Cancer', 'Breast_Biopsy',
                    'Chest_Radiation', 'Given_Birth', 'Breastfeeding', 'Menopause', 'OCP_Use',
                    'HRT_Use', 'Tobacco_Use', 'Alcohol_Use', 'Physical_Activity',
                    'Radiation_Exposure', 'Mammogram_Done', 'Abnormal_Mammogram']

st.subheader(" Numerical Information")

numerical_inputs = {}
for col in numerical_cols:
    numerical_inputs[col] = st.number_input(col, min_value=0.0, step=0.1)

st.subheader(" Categorical Information")

categorical_inputs = {}
for col in categorical_cols:
    categorical_inputs[col] = st.selectbox(col, ["Yes", "No"] if col not in ["Sex","Physical_Activity"] else (
        ["Male", "Female"] if col == "Sex" else
    
        ["Low", "Moderate", "High"]
    ))

# Convert to a single row DataFrame
input_data = {**numerical_inputs, **categorical_inputs}
input_df = pd.DataFrame([input_data])

# Predict button
if st.button("Predict Risk"):
    prediction = model.predict(input_df)[0]

    st.success(f"Predicted Risk Level: **{prediction}**")

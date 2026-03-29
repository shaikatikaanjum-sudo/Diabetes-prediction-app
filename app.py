import streamlit as st
import pandas as pd
import numpy as np
import shap
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingClassifier

# ==============================
# LOAD DATA
# ==============================
df = pd.read_csv('diabetes_data_upload.csv')

df = df.replace({
    'Male': 1, 'Female': 0,
    'Yes': 1, 'No': 0,
    'Positive': 1, 'Negative': 0
})

X = df.drop('class', axis=1)
y = df['class']

# ==============================
# TRAIN MODEL
# ==============================
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

model = GradientBoostingClassifier()
model.fit(X_scaled, y)

# ==============================
# STREAMLIT UI
# ==============================
st.title("🩺 Diabetes Prediction App")

st.sidebar.header("Enter Patient Details")

user_input = {}

for col in X.columns:
    if df[col].nunique() <= 2:
        user_input[col] = st.sidebar.selectbox(col, [0, 1])
    else:
        user_input[col] = st.sidebar.number_input(
            col,
            float(df[col].min()),
            float(df[col].max()),
            float(df[col].mean())
        )

# ==============================
# PREDICTION
# ==============================
if st.button("Predict"):
    input_df = pd.DataFrame([user_input])
    input_scaled = scaler.transform(input_df)

    prediction = model.predict(input_scaled)[0]

    if prediction == 1:
        st.error("🚨 Diabetes Positive")
    else:
        st.success("✅ Diabetes Negative")

# ==============================
# SHAP EXPLAINABILITY
# ==============================
st.subheader("🔍 Feature Importance (SHAP)")

explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_scaled)

shap.summary_plot(shap_values, X_scaled, feature_names=X.columns, show=False)
st.pyplot(plt)
plt.clf()

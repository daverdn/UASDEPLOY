import streamlit as st
import joblib
import numpy as np

# Memuat model Random Forest yang telah disimpan menggunakan joblib
model_rf = joblib.load('random_forest_model_compressed.pkl')

# Judul aplikasi
st.title('Random Forest Diabetes Prediction')

# Form input pengguna
gender = st.selectbox('Gender', [0, 1])  # 0 untuk Male, 1 untuk Female
age = st.number_input('Age', min_value=18, max_value=100, value=30)
hypertension = st.selectbox('Hypertension', [0, 1])
heart_disease = st.selectbox('Heart Disease', [0, 1])
smoking_history = st.selectbox('Smoking History', [0, 1, 2])  # 0 = Never, 1 = Former, 2 = Current
bmi = st.number_input('BMI', min_value=10.0, max_value=60.0, value=25.0)
HbA1c_level = st.number_input('HbA1c Level', min_value=4.0, max_value=10.0, value=5.5)
blood_glucose_level = st.number_input('Blood Glucose Level', min_value=70.0, max_value=300.0, value=120.0)

# Button untuk prediksi
if st.button('Predict'):
    # Menggabungkan fitur-fitur menjadi array
    features = np.array([gender, age, hypertension, heart_disease, smoking_history, bmi, HbA1c_level, blood_glucose_level]).reshape(1, -1)
    
    # Prediksi menggunakan model Random Forest
    prediction = model_rf.predict(features)
    
    # Menampilkan hasil prediksi
    if prediction[0] == 1:
        st.success('The person is at high risk of diabetes.')
    else:
        st.success('The person is at low risk of diabetes.')

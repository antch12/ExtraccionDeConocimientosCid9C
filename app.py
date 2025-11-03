import streamlit as st
import joblib
import numpy as np

modelo = joblib.load("modelo_Salario.pkl")

st.set_page_config(page_title="Predicción de Salario", layout="centered")

st.title("Predicción de Salario")
st.write("Esta aplicación predice el salario estimado según los **años de experiencia laboral** usando un modelo de regresión lineal.")

with st.form("formulario_salario"):
    anios_experiencia = st.number_input("Años de experiencia:", min_value=0.0, step=0.5, format="%.1f")
    submit = st.form_submit_button("Predecir salario")

if submit:
    entrada = np.array([[anios_experiencia]])
    prediccion = modelo.predict(entrada)
    salario = prediccion[0]

    st.success(f"El salario estimado es: **${salario:,.2f}**")

st.markdown("---")
st.caption("Desarrollado con usando Streamlit y un modelo de regresión lineal.")

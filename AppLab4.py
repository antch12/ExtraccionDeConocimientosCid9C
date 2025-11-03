import streamlit as st
import joblib
import numpy as np

# === CARGA DE MODELO Y SCALER ===
modelo = joblib.load("modelo_regresion_logistica.pkl")
scaler = joblib.load("scaler.pkl")

# === CONFIGURACIÓN DE PÁGINA ===
st.set_page_config(page_title="Sistema de Recomendación de Clientes", layout="centered")

st.title("Sistema de Recomendación de Clientes")
st.write("Esta aplicación analiza clientes según su **edad** y **salario estimado**, "
         "usando un modelo de **Regresión Logística** para predecir la probabilidad de compra "
         "y ofrecer una **recomendación de acción**.")

# === FORMULARIO DE ENTRADA ===
with st.form("formulario_cliente"):
    nombre = st.text_input("Nombre del cliente:")
    edad = st.number_input("Edad del cliente:", min_value=18, max_value=100, step=1)
    salario = st.number_input("Salario estimado ($):", min_value=0.0, step=1000.0, format="%.2f")
    submit = st.form_submit_button("Analizar cliente")

# === LÓGICA DE PREDICCIÓN ===
if submit:
    # Escalar datos
    entrada = np.array([[edad, salario]])
    entrada_escalada = scaler.transform(entrada)

    # Predicción y probabilidades
    prediccion = modelo.predict(entrada_escalada)[0]
    probabilidades = modelo.predict_proba(entrada_escalada)[0]
    prob_compra = probabilidades[1]
    confianza = max(probabilidades)

    # Determinar recomendación
    umbral_confianza = 0.6
    if prediccion == 1 and confianza >= umbral_confianza:
        recomendacion = "CLIENTE PROMETEDOR - Invertir en marketing"
        accion = "Contactar con ofertas personalizadas"
        color = "success"
    elif prediccion == 1 and confianza < umbral_confianza:
        recomendacion = "CLIENTE POTENCIAL - Monitorear"
        accion = "✉️ Enviar comunicaciones generales"
        color = "warning"
    else:
        recomendacion = "CLIENTE ESTÁNDAR - Mantener contacto básico"
        accion = "Incluir en mailing list general"
        color = "info"

    # Mostrar resultados
    st.markdown("---")
    st.subheader(f"Resultado del Análisis para {nombre or 'Cliente'}")
    st.write(f"**Edad:** {edad} años")
    st.write(f"**Salario estimado:** ${salario:,.2f}")
    st.write(f"**Probabilidad de compra:** {prob_compra:.1%}")
    st.write(f"**Confianza del modelo:** {confianza:.1%}")

     
    if color == "success":
        st.success(recomendacion)
    elif color == "warning":
        st.warning(recomendacion) 
    else:
        st.info(recomendacion)

    st.markdown(f"**Acción recomendada:** {accion}")

# === PIE DE PÁGINA ===
st.markdown("---")
st.caption("Desarrollado con Streamlit y un modelo de Regresión Logística.")

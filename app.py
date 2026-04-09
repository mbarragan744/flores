import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import requests
from io import BytesIO
import matplotlib.pyplot as plt

# ==============================
# Configuración inicial
# ==============================
st.set_page_config(page_title="Clasificador de Flores", layout="centered")

# ==============================
# Cargar modelo
# ==============================
@st.cache_resource
def load_model():
    try:
        model = tf.keras.models.load_model("flores.keras")
        return model
    except Exception as e:
        st.error(f"Error al cargar el modelo: {e}")
        return None

model = load_model()

# Clases
class_names = ['Margaritas', 'Diente de Leon', 'Rosas', 'Girasoles', 'Tulipanes']

# ==============================
# Función de preprocesamiento
# ==============================
def preprocess_image(image):
    try:
        image = image.resize((180, 180))
        image = np.array(image)
        image = np.expand_dims(image, axis=0)
        return image
    except Exception as e:
        st.error(f"Error en el preprocesamiento: {e}")
        return None

# ==============================
# Función de predicción
# ==============================
def predict(image):
    processed = preprocess_image(image)
    if processed is None:
        return None

    predictions = model.predict(processed)
    probs = tf.nn.softmax(predictions[0]).numpy()

    return probs

# ==============================
# Función para gráfico
# ==============================
def plot_probabilities(probs):
    fig, ax = plt.subplots()
    ax.bar(class_names, probs)
    ax.set_ylabel("Probabilidad")
    ax.set_title("Probabilidades por clase")
    plt.xticks(rotation=45)
    st.pyplot(fig)

# ==============================
# Interfaz
# ==============================
st.title("🌸 Clasificador de Flores con IA")
st.write("Esta aplicación utiliza inteligencia artificial para identificar diferentes tipos de flores a partir de imágenes.")

# Opciones de carga
option = st.radio("Selecciona una opción para cargar la imagen:",
                  ("Subir imagen", "URL", "Cámara"))

image = None

# Subir archivo
if option == "Subir imagen":
    uploaded_file = st.file_uploader("Sube una imagen", type=["jpg", "jpeg", "png"])
    if uploaded_file is not None:
        try:
            image = Image.open(uploaded_file).convert("RGB")
        except:
            st.error("Archivo inválido")

# URL
elif option == "URL":
    url = st.text_input("Ingresa la URL de la imagen")
    if url:
        try:
            response = requests.get(url)
            image = Image.open(BytesIO(response.content)).convert("RGB")
        except:
            st.error("No se pudo cargar la imagen desde la URL")

# Cámara
elif option == "Cámara":
    camera_image = st.camera_input("Toma una foto")
    if camera_image is not None:
        try:
            image = Image.open(camera_image).convert("RGB")
        except:
            st.error("Error al capturar la imagen")

# ==============================
# Procesamiento y resultados
# ==============================
if image is not None:
    st.image(image, caption="Imagen cargada", use_column_width=True)

    if model is not None:
        with st.spinner("Analizando la imagen..."):
            probs = predict(image)

        if probs is not None:
            predicted_index = np.argmax(probs)
            predicted_class = class_names[predicted_index]
            confidence = probs[predicted_index] * 100

            st.success(f"🌼 Predicción: {predicted_class}")
            st.info(f"Confianza: {confidence:.2f}%")

            # Gráfico
            plot_probabilities(probs)

# ==============================
# Footer
# ==============================
st.markdown("---")
st.markdown("**Desarrollado por Alfredo Díaz**")
st.markdown("UNAB © Derechos Reservados")

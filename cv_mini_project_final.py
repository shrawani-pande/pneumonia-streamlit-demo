import streamlit as st
from PIL import Image
import numpy as np
import tensorflow as tf

@st.cache_resource
def load_model_vgg():
    return tf.keras.models.load_model('/Users/shrawani/Downloads/VGG16_best_model.keras')

@st.cache_resource
def load_model_alexnet():
    return tf.keras.models.load_model('/Users/shrawani/Downloads/AlexNet_best_model.keras')

vgg_model = load_model_vgg()
alexnet_model = load_model_alexnet()

def preprocess_image(image):
    image = image.resize((224,224)).convert('RGB')
    img_array = np.array(image)
    img_array = tf.keras.applications.vgg16.preprocess_input(img_array)
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

st.title("Chest X-ray Pneumonia Classification")
uploaded_file = st.file_uploader("Upload a Chest X-ray image...", type=["png", "jpg", "jpeg"])
model_choice = st.radio("Select Model", ('VGG16', 'AlexNet'))

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption='Uploaded Image', use_column_width=True)
    if st.button('Predict'):
        processed_image = preprocess_image(image)
        if model_choice == 'VGG16':
            prediction = vgg_model.predict(processed_image)[0][0]
        else:
            prediction = alexnet_model.predict(processed_image)[0][0]
        label = 'Pneumonia' if prediction > 0.5 else 'Normal'
        st.write(f"Prediction: **{label}** (Confidence: {prediction:.2f})")

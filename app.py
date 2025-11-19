import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import cv2

loaded_model = tf.keras.models.load_model('ANN.keras')

class_names = ['T-shirt/top','Trouser','Pullover','Dress','Coat','Sandal','Shirt','Sneaker','Bag','Ankle boot']

st.header('Fashion MNIST End To End')

file = st.file_uploader('Upload Picture :',type = ['jpg','png','webp'])

if file is not None:

    img = Image.open(file)
    img_array = np.array(img)
    gray = cv2.cvtColor(img_array,cv2.COLOR_RGB2GRAY)
    resized_gray = cv2.resize(gray,(28,28))
    resized_gray_scale = resized_gray/255
    sample = np.expand_dims(resized_gray_scale,axis = 0)

    if st.button('Predict'):
        pred = loaded_model.predict(sample)
        class_ = class_names[np.argmax(pred)]

        st.image(img)
        st.subheader(f"Prediction: **{class_}**")
        st.success(f"Confidence: {np.max(pred)*100:.2f}%")


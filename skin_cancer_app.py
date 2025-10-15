import streamlit as st
import numpy as np
import cv2
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from tensorflow.keras import backend as K

# Define FixedDropout to handle the custom layer in your saved model.
class FixedDropout(tf.keras.layers.Dropout):
    def __init__(self, rate, **kwargs):
        super().__init__(rate, **kwargs)
    def call(self, inputs, training=False):
        return super().call(inputs, training=True)

# Load the trained EfficientNet model with custom_objects.
@st.cache_resource()
def load_skin_cancer_model():
    try:
        model = load_model(
            "efficientnet_skin_cancer.h5",
            compile=False,
            custom_objects={"FixedDropout": FixedDropout}
        )
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

model = load_skin_cancer_model()

# Define class labels.
# Update these based on your model's training (here we assume 7 classes from the HAM10000 dataset).
class_labels = [
    "Actinic Keratoses", "Basal Cell Carcinoma", "Benign Keratosis",
    "Dermatofibroma", "Melanocytic Nevi", "Vascular Lesions", "Melanoma"
]
# For binary classification, you might use: ['Benign', 'Malignant']

# Function to preprocess the uploaded image.
def preprocess_image(img, target_size=(224, 224)):
    try:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, target_size)
        img = img / 255.0  # Normalize
        img = np.expand_dims(img, axis=0)
        return img
    except Exception as e:
        st.error(f"Error in preprocessing image: {e}")
        return None

# Integrated Gradients function.
def integrated_gradients(model, img_array, target_class, m_steps=50, baseline=None):
    if baseline is None:
        baseline = np.zeros(img_array.shape).astype(np.float32)
    # Generate scaled inputs.
    interpolated_inputs = [
        baseline + (float(i) / m_steps) * (img_array - baseline) for i in range(m_steps + 1)
    ]
    interpolated_inputs = np.concatenate(interpolated_inputs, axis=0)
    interpolated_inputs = tf.convert_to_tensor(interpolated_inputs, dtype=tf.float32)
    
    with tf.GradientTape() as tape:
        tape.watch(interpolated_inputs)
        preds = model(interpolated_inputs)
        target_preds = preds[:, target_class]
    grads = tape.gradient(target_preds, interpolated_inputs)
    avg_grads = tf.reduce_mean(grads, axis=0)
    integrated_grads = (img_array - baseline) * avg_grads
    # Sum across color channels to produce a 2D map.
    saliency = tf.reduce_sum(tf.abs(integrated_grads), axis=-1)
    saliency = saliency[0].numpy()
    saliency = np.maximum(saliency, 0)
    if np.max(saliency) > 0:
        saliency /= np.max(saliency)
    return saliency

# Streamlit UI.
st.title("🩺 Skin Cancer Detection App")
st.write("Upload an image to check if it's a lesion or cancerous.")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None and model is not None:
    try:
        # Read and decode the uploaded image.
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        img = cv2.imdecode(file_bytes, 1)
        
        if img is None:
            st.error("Error: Unable to read the uploaded image. Please try another file.")
            st.stop()
        
        st.image(img, caption="Uploaded Image", use_column_width=True)
        
        # Preprocess the image.
        img_array = preprocess_image(img)
        if img_array is None:
            st.error("Error in image preprocessing. Please try another image.")
            st.stop()
        
        # Make prediction.
        predictions = model.predict(img_array)
        if predictions.shape[0] < 1:
            st.error("Error: Model returned no predictions.")
            st.stop()
        predictions = predictions[0]
        if len(predictions) != len(class_labels):
            st.error(f"Unexpected model output shape: {predictions.shape}. Expected {len(class_labels)} classes.")
        else:
            predicted_class = np.argmax(predictions)
            confidence = predictions[predicted_class] * 100
            st.success(f"Prediction: **{class_labels[predicted_class]}** ({confidence:.2f}% confidence)")
            
            # Generate Integrated Gradients saliency map.
            saliency = integrated_gradients(model, img_array, target_class=predicted_class, m_steps=50)
            if saliency is not None:
                saliency = cv2.resize(saliency, (img.shape[1], img.shape[0]))
                saliency = np.uint8(255 * saliency)
                saliency = cv2.applyColorMap(saliency, cv2.COLORMAP_JET)
                
                # Superimpose the saliency map on the original image.
                superimposed_img = cv2.addWeighted(img, 0.6, saliency, 0.4, 0)
                st.image(superimposed_img, caption="Integrated Gradients Saliency Map", use_column_width=True)
                st.info("The saliency map highlights the most important areas in the image for classification.")
    except Exception as e:
        st.error(f"Error processing the image: {e}")
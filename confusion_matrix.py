import os
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.metrics import confusion_matrix
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import pandas as pd

# Load the trained model
from tensorflow.keras.layers import Dropout
custom_objects = {"FixedDropout": Dropout}
model = tf.keras.models.load_model("efficientnet_skin_cancer.h5", custom_objects=custom_objects)

# Load dataset metadata
df = pd.read_csv("dataset/HAM10000_metadata.csv")

# Ensure the image path column exists
if 'image_id' not in df.columns:
    raise ValueError("Column 'image_id' not found in metadata CSV. Check your file.")

# Define function to generate full image paths
def get_image_path(image_id):
    path1 = f"dataset/HAM10000_images_part_1/{image_id}.jpg"
    path2 = f"dataset/HAM10000_images_part_2/{image_id}.jpg"
    return path1 if os.path.exists(path1) else path2 if os.path.exists(path2) else None

df['image_path'] = df['image_id'].apply(get_image_path)

# Drop rows where image_path is None
df = df.dropna(subset=['image_path'])

# Define constants
IMG_SIZE = 224  # EfficientNet input size
BATCH_SIZE = 32

# Image data generator
datagen = ImageDataGenerator(rescale=1./255)

# Generate validation data
val_generator = datagen.flow_from_dataframe(
    dataframe=df,  
    x_col='image_path',  # Ensure this column exists
    y_col='dx',          # Ensure this matches your class label column
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False
)

# Get predictions
y_pred = model.predict(val_generator)
y_pred_classes = np.argmax(y_pred, axis=1)
y_true = val_generator.classes

# Compute confusion matrix
cm = confusion_matrix(y_true, y_pred_classes)

# Plot confusion matrix
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=val_generator.class_indices.keys(),
            yticklabels=val_generator.class_indices.keys())
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Confusion Matrix')
plt.savefig("confusion_matrix.png")  # Save the confusion matrix plot
plt

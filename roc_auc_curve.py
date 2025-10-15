import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os

# Load metadata
df = pd.read_csv("dataset/HAM10000_metadata.csv")

# Define function to find image path
def get_image_path(image_id):
    path1 = os.path.join("Hdataset/HAM10000_images_part_1", f"{image_id}.jpg")
    path2 = os.path.join("dataset/HAM10000_images_part_2", f"{image_id}.jpg")
    return path1 if os.path.exists(path1) else path2 if os.path.exists(path2) else None

# Map image paths
df["image_path"] = df["image_id"].apply(get_image_path)
df = df.dropna(subset=["image_path"])  # Remove rows with missing images

# Define data generator
data_gen = ImageDataGenerator(rescale=1./255)
batch_size = 32
img_size = (224, 224)

val_generator = data_gen.flow_from_dataframe(
    df,
    x_col="image_path",
    y_col="dx",
    target_size=img_size,
    batch_size=batch_size,
    class_mode="categorical",
    shuffle=False
)

# Load model with custom object handling
custom_objects = {"FixedDropout": tf.keras.layers.Dropout}
model = tf.keras.models.load_model("efficientnet_skin_cancer.h5", compile=False, custom_objects=custom_objects)

# Make predictions
y_true = val_generator.classes
y_pred = model.predict(val_generator)
y_true_one_hot = label_binarize(y_true, classes=np.arange(len(val_generator.class_indices)))

# Compute ROC curve and AUC for each class
fpr, tpr, roc_auc = {}, {}, {}
for i in range(len(val_generator.class_indices)):
    fpr[i], tpr[i], _ = roc_curve(y_true_one_hot[:, i], y_pred[:, i])
    roc_auc[i] = auc(fpr[i], tpr[i])

# Plot ROC curves
plt.figure(figsize=(8, 6))
for i in range(len(val_generator.class_indices)):
    plt.plot(fpr[i], tpr[i], label=f"Class {i} (AUC = {roc_auc[i]:.2f})")
plt.plot([0, 1], [0, 1], linestyle='--', color='gray')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC-AUC Curve")
plt.legend()
plt.show()

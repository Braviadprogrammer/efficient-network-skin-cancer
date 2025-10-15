import numpy as np
import pandas as pd
import tensorflow as tf
import os
from sklearn.metrics import classification_report
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.layers import Dropout

# Define FixedDropout if it's custom
class FixedDropout(Dropout):
    def __init__(self, *args, **kwargs):
        super(FixedDropout, self).__init__(*args, **kwargs)

# Load the trained model with custom objects
custom_objects = {"FixedDropout": FixedDropout}
model_path = "efficientnet_skin_cancer.h5"

if not os.path.exists(model_path):
    raise FileNotFoundError(f"Model file '{model_path}' not found!")

model = tf.keras.models.load_model(model_path, custom_objects=custom_objects, compile=False)

# Load dataset metadata
df = pd.read_csv("dataset/HAM10000_metadata.csv")

# Define constants
IMG_SIZE = 224  # EfficientNet input size
BATCH_SIZE = 32

# Create the full image path column
image_folder_1 = "dataset/HAM10000_images_part_1"
image_folder_2 = "dataset/HAM10000_images_part_2"

df["image_path"] = df["image_id"].apply(
    lambda x: os.path.join(image_folder_1, x + ".jpg") if os.path.exists(os.path.join(image_folder_1, x + ".jpg"))
    else os.path.join(image_folder_2, x + ".jpg")
)

# Remove rows with missing images
df = df[df["image_path"].apply(os.path.exists)]

# Image data generator
datagen = ImageDataGenerator(rescale=1./255)
val_generator = datagen.flow_from_dataframe(
    df, x_col='image_path', y_col='dx',
    target_size=(IMG_SIZE, IMG_SIZE), batch_size=BATCH_SIZE,
    class_mode='categorical', shuffle=False, validate_filenames=True
)

# Get predictions
y_pred = np.argmax(model.predict(val_generator), axis=1)
y_true = val_generator.classes

# Generate classification report
report = classification_report(y_true, y_pred, target_names=val_generator.class_indices.keys())
print(report)

# Save report to file
with open("classification_report.txt", "w") as f:
    f.write(report)

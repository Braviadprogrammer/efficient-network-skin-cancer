import os
import numpy as np
import pandas as pd
import tensorflow as tf
import efficientnet.tfkeras as efn
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# Define constants
IMG_SIZE = 224  # EfficientNet input size
BATCH_SIZE = 32
EPOCHS = 10

# Load dataset metadata
df = pd.read_csv("dataset/HAM10000_metadata.csv")

# Encode labels
label_encoder = LabelEncoder()
df['label'] = label_encoder.fit_transform(df['dx']).astype(str)
num_classes = len(label_encoder.classes_)

# Combine image paths from two folders
def get_image_path(image_id):
    if os.path.exists(f"dataset/HAM10000_images_part_1/{image_id}.jpg"):
        return f"dataset/HAM10000_images_part_1/{image_id}.jpg"
    else:
        return f"dataset/HAM10000_images_part_2/{image_id}.jpg"

df['image_path'] = df['image_id'].apply(get_image_path)

# Image data generator
train_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
    horizontal_flip=True,
    rotation_range=20
)

# Load images and split dataset
train_generator = train_datagen.flow_from_dataframe(
    df,
    x_col='image_path',
    y_col='label',
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training'
)
val_generator = train_datagen.flow_from_dataframe(
    df,
    x_col='image_path',
    y_col='label',
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation'
)

# Build EfficientNet model
base_model = efn.EfficientNetB0(weights='imagenet', include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))
base_model.trainable = False  # Freeze base model

model = tf.keras.Sequential([
    base_model,
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dropout(0.5),
    tf.keras.layers.Dense(num_classes, activation='softmax')
])

# Compile model
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# Train model
history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=EPOCHS,
)

# Save model
model.save("efficientnet_skin_cancer.h5")

# Plot training results
plt.plot(history.history['accuracy'], label='train accuracy')
plt.plot(history.history['val_accuracy'], label='val accuracy')
plt.legend()
plt.show()
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

# Load the trained model with custom objects
from tensorflow.keras.layers import Dropout
custom_objects = {"FixedDropout": Dropout}
model = tf.keras.models.load_model("efficientnet_skin_cancer.h5", custom_objects=custom_objects)

# Load training history
history = np.load("training_history.npy", allow_pickle=True).item()

def plot_training_history(history):
    plt.figure(figsize=(12, 5))
    
    # Plot accuracy
    plt.subplot(1, 2, 1)
    plt.plot(history['accuracy'], label='Train Accuracy')
    plt.plot(history['val_accuracy'], label='Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.title('Training & Validation Accuracy')
    
    # Plot loss
    plt.subplot(1, 2, 2)
    plt.plot(history['loss'], label='Train Loss')
    plt.plot(history['val_loss'], label='Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.title('Training & Validation Loss')
    
    plt.savefig("training_plot.png")  # Save plot as image
    plt.show()

# Plot the training history
plot_training_history(history)
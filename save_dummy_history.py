import numpy as np

# Replace with actual values if you have them
dummy_history = {
    "accuracy": [0.75, 0.82, 0.85],  
    "val_accuracy": [0.70, 0.78, 0.80],
    "loss": [0.5, 0.4, 0.3],
    "val_loss": [0.55, 0.45, 0.35]
}

# Save history as a NumPy file
np.save("training_history.npy", dummy_history)

print("Dummy training history saved successfully as 'training_history.npy'.")

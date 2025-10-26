# src/utils.py
from pathlib import Path
import torch
import pickle
import logging
import matplotlib.pyplot as plt
import cv2
import numpy as np

def save_model(model: torch.nn.Module, target_path: str):
    """Saves a PyTorch model state_dict to a target directory."""
    target_path = Path(target_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        torch.save(obj=model.state_dict(), f=target_path)
        logging.info(f"Model saved to {target_path}")
    except Exception as e:
        logging.error(f"Error saving model to {target_path}: {e}")

def save_report(report_dict, target_path):
    """Saves a Python dictionary (e.g., training results) to a pickle file."""
    target_path = Path(target_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(target_path, 'wb') as f:
            pickle.dump(report_dict, f)
        logging.info(f"Report saved to {target_path}")
    except Exception as e:
        logging.error(f"Error saving report to {target_path}: {e}")

# --- UPDATED PLOTTING FUNCTION ---
def plot_and_save_loss_curves(results, save_path):
    """
    Plots the training and validation loss curves and saves the figure.
    """
    try:
        epochs = range(len(results["train_loss"]))

        plt.figure(figsize=(8, 6))

        # Plot Loss
        plt.plot(epochs, results["train_loss"], label="Train Loss")
        plt.plot(epochs, results["test_loss"], label="Validation Loss")
        plt.title("Training and Validation Loss Curves")
        plt.xlabel("Epochs")
        plt.ylabel("Loss")
        plt.legend()
        plt.grid(True)
        
        plt.tight_layout()
        plt.savefig(save_path)
        plt.close() # Close the plot to free up memory
        logging.info(f"Training loss curves plot saved to: {save_path}")

    except Exception as e:
        logging.error(f"Could not create training loss curves plot: {e}")


def visualize_predictions(image_tensor, predictions, targets, class_names, save_path, score_threshold=0.5):
    """
    Draws ground truth and predicted bounding boxes on an image and saves it.
    """
    # 1. Denormalize and convert image tensor to an OpenCV-compatible format
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img = image_tensor.cpu().numpy().transpose((1, 2, 0))
    img = std * img + mean
    img = np.clip(img, 0, 1)
    img = (img * 255).astype(np.uint8)
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR) # Convert to BGR for OpenCV

    # 2. Draw Ground Truth boxes (in GREEN)
    for box, label_idx in zip(targets['boxes'], targets['labels']):
        xmin, ymin, xmax, ymax = map(int, box)
        label_name = class_names[label_idx]
        cv2.rectangle(img, (xmin, ymin), (xmax, ymax), (0, 255, 0), 2) # Green
        cv2.putText(img, f"GT: {label_name}", (xmin, ymin - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    # 3. Draw Predicted boxes (in RED)
    for box, label_idx, score in zip(predictions['boxes'], predictions['labels'], predictions['scores']):
        if score > score_threshold:
            xmin, ymin, xmax, ymax = map(int, box)
            label_name = class_names[label_idx]
            text = f"Pred: {label_name} ({score:.2f})"
            cv2.rectangle(img, (xmin, ymin), (xmax, ymax), (0, 0, 255), 2) # Red
            cv2.putText(img, text, (xmin, ymin - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

    # 4. Save the image
    cv2.imwrite(str(save_path), img)
# ----------------------------------------
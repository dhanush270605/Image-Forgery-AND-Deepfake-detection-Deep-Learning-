import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import os
from src.config import GRAPHS_DIR, CLASS_NAMES
from src.logger import logger

def plot_confusion_matrix(y_true, y_pred, classes=CLASS_NAMES):
    """Generates and saves the Confusion Matrix Heatmap."""
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=classes, yticklabels=classes)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    
    output_path = os.path.join(GRAPHS_DIR, "confusion_matrix.png")
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info(f"Confusion Matrix successfully drafted at {output_path}")

def display_classification_report(y_true, y_pred, classes=CLASS_NAMES):
    """Prints precision, recall, and f1-score"""
    report = classification_report(y_true, y_pred, target_names=classes)
    print("\n" + "="*50)
    print("🔹 CLASSIFICATION EVALUATION REPORT 🔹")
    print("="*50)
    print(report)
    print("="*50 + "\n")

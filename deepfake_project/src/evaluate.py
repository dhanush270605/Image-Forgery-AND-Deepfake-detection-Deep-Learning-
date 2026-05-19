import tensorflow as tf
import numpy as np
from src.data_loader import load_data
from src.config import FINAL_MODEL_PATH
from src.metrics import plot_confusion_matrix, display_classification_report
from src.logger import logger

def evaluate_model():
    """Pulls the validation set to measure raw model performance."""
    logger.info("Starting model evaluation...")
    
    # We only need the validation dataset to assess generalizability
    _, val_dataset = load_data()
    
    logger.info(f"Loading cached structural model from {FINAL_MODEL_PATH}...")
    try:
        model = tf.keras.models.load_model(FINAL_MODEL_PATH)
    except FileNotFoundError:
        logger.error("Model file not found. Ensure you run `--train` first.")
        return
        
    loss, accuracy = model.evaluate(val_dataset)
    logger.info(f"Raw Evaluation metrics -> Loss: {loss:.4f} | Accuracy: {accuracy*100:.2f}%")
    
    logger.info("Harvesting predictions for deep metric graphing...")
    y_true = []
    y_pred = []
    
    for x_batch, y_batch in val_dataset:
        preds = model.predict(x_batch, verbose=0)
        y_true.extend(np.argmax(y_batch.numpy(), axis=-1))
        y_pred.extend(np.argmax(preds, axis=-1))
        
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    plot_confusion_matrix(y_true, y_pred)
    display_classification_report(y_true, y_pred)
    
if __name__ == "__main__":
    evaluate_model()

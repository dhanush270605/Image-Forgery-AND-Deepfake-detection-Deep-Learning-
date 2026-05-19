import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
from src.config import FINAL_MODEL_PATH, MODEL_CHECKPOINT_PATH, IMG_WIDTH, IMG_HEIGHT, CLASS_NAMES
from src.logger import logger

# Using a global cache so we don't load the model redundantly per image
_model_cache = None

def load_inference_model():
    global _model_cache
    if _model_cache is None:
        path = MODEL_CHECKPOINT_PATH if os.path.exists(MODEL_CHECKPOINT_PATH) else FINAL_MODEL_PATH
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing weights. Please train the model first -> {path}")
        _model_cache = tf.keras.models.load_model(path)
    return _model_cache

def predict_single_image(img_path):
    """
    Ingests an absolute filepath, transforms the image array symmetrically 
    to the training set, and returns the strictly formatted Label prediction.
    """
    if not os.path.exists(img_path):
        logger.error(f"Image not found at path: {img_path}")
        return "Error: Image Not Found"

    model = load_inference_model()
    
    # Keras generic image scaling
    img = image.load_img(img_path, target_size=(IMG_HEIGHT, IMG_WIDTH))
    img_array = image.img_to_array(img)
    # Expand dimensions to fit Batch shape logic (1, 128, 128, 3)
    img_array_expanded = np.expand_dims(img_array, axis=0)
    
    predictions = model.predict(img_array_expanded, verbose=0)
    
    # Get the index of the highest Softmax probability
    predicted_index = np.argmax(predictions[0])
    confidence = predictions[0][predicted_index] * 100
    
    return CLASS_NAMES[predicted_index], confidence

import os
import tensorflow as tf
from tensorflow.keras import layers

def get_data_augmentation():
    """
    Returns a Keras Sequential Model populated with augmentation techniques.
    Essential for artificially expanding small datasets to prevent overfitting.
    """
    data_augmentation = tf.keras.Sequential([
        layers.RandomFlip("horizontal_and_vertical"),
        layers.RandomRotation(0.2),
        layers.RandomZoom(0.2),
        layers.RandomTranslation(0.1, 0.1)
    ], name="data_augmentation_pipeline")
    return data_augmentation

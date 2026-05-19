import tensorflow as tf
from tensorflow.keras import layers, models
from src.config import IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS, NUM_CLASSES
from src.augmentation import get_data_augmentation

def build_cnn_model(learning_rate=0.001):
    """
    Builds a Sequential Convolutional Neural Network.
    Employs BatchNormalization & Dropout explicitly to safeguard 
    against extreme overfitting on small dataset patches.
    """
    inputs = tf.keras.Input(shape=(IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS))
    
    # Incorporate logic augmentation natively inside Model computational graph
    x = get_data_augmentation()(inputs)
    
    # Rescaling layer (normalize 0-255 inputs to 0.0-1.0 float ranges securely)
    x = layers.Rescaling(1./255)(x)

    # 1st Convolutional Block
    x = layers.Conv2D(32, (3, 3), padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D(pool_size=(2, 2))(x)
    
    # 2nd Convolutional Block
    x = layers.Conv2D(64, (3, 3), padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D(pool_size=(2, 2))(x)

    # 3rd Convolutional Block
    x = layers.Conv2D(128, (3, 3), padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D(pool_size=(2, 2))(x)

    # Flatten and Dense Branches
    x = layers.Flatten()(x)
    
    x = layers.Dense(128)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Dropout(0.5)(x) # 50% Heavy Dropout for severe anti-overfitting constraint
    
    # Output layer (3 Neurons representing Real, Forgery, Deepfake) uses Softmax
    outputs = layers.Dense(NUM_CLASSES, activation='softmax')(x)
    
    model = models.Model(inputs=inputs, outputs=outputs, name="Image_Forgery_CNN")
    
    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(optimizer=optimizer,
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    
    return model

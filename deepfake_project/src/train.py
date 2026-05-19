import tensorflow as tf
from src.data_loader import load_data
from src.model import build_cnn_model
from src.config import EPOCHS, MODEL_CHECKPOINT_PATH, FINAL_MODEL_PATH
from src.logger import logger
from src.visualization import plot_training_history

def train_model():
    """Main execution function to instigate Neural Network Compilation & Flowing."""
    logger.info("Initializing neural network training lifecycle...")
    
    # 1. Fetch datasets
    train_dataset, val_dataset = load_data()
    
    # 2. Re-instantiate Model
    model = build_cnn_model(learning_rate=0.001)
    
    # 3. Formulate Training Callbacks
    callbacks = [
        # Checkpoints ensure we don't save an overfitted model if the val_loss degrades
        tf.keras.callbacks.ModelCheckpoint(
            filepath=MODEL_CHECKPOINT_PATH,
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=1
        ),
        # Prevents wasted computation
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=5,
            restore_best_weights=True,
            verbose=1
        ),
        # Helps converging if oscillating
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.2,
            patience=3,
            min_lr=1e-6,
            verbose=1
        )
    ]
    
    logger.info(f"Initiating training for {EPOCHS} epochs...")
    
    # 4. Fire fit
    history = model.fit(
        train_dataset,
        validation_data=val_dataset,
        epochs=EPOCHS,
        callbacks=callbacks
    )
    
    logger.info("Training concluded successfully.")
    
    # Save the final structural weights explicitly
    model.save(FINAL_MODEL_PATH)
    logger.info(f"Final epoch model persisted at {FINAL_MODEL_PATH}")
    
    # 5. Extract visualization graphs
    plot_training_history(history)
    
    return model, history

if __name__ == "__main__":
    train_model()

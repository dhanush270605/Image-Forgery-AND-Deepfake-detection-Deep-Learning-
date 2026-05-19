import os
import shutil
import tensorflow as tf
from src.config import DATASET_DIR, UNIFIED_DATASET_DIR, IMG_HEIGHT, IMG_WIDTH, BATCH_SIZE
from src.logger import logger

def _prepare_unified_dataset():
    """
    Keras `image_dataset_from_directory` expects the folder structure to perfectly match the classes.
    Our classes: '0_real', '1_forgery', '2_deepfake'
    
    This helper merges Forgery/real and Deepfake/real into '0_real'.
    Moves Forgery/fake to '1_forgery'.
    Moves Deepfake/fake to '2_deepfake'.
    """
    if os.path.exists(UNIFIED_DATASET_DIR) and len(os.listdir(UNIFIED_DATASET_DIR)) == 3:
        # Already prepared natively
        return

    logger.info("Restructuring Dataset for Neural Network Multi-Class Ingestion...")
    os.makedirs(UNIFIED_DATASET_DIR, exist_ok=True)
    
    # Class mapping dict
    class_dirs = {
        "0_real": [os.path.join(DATASET_DIR, "forgery", "real"), os.path.join(DATASET_DIR, "deepfake", "real")],
        "1_forgery": [os.path.join(DATASET_DIR, "forgery", "fake")],
        "2_deepfake": [os.path.join(DATASET_DIR, "deepfake", "fake")]
    }
    
    for cls_name, src_folders in class_dirs.items():
        dest_folder = os.path.join(UNIFIED_DATASET_DIR, cls_name)
        os.makedirs(dest_folder, exist_ok=True)
        count = 0
        for src in src_folders:
            if not os.path.exists(src): continue
            for img_file in os.listdir(src):
                if not img_file.lower().endswith(('.png', '.jpg', '.jpeg')): continue
                src_path = os.path.join(src, img_file)
                # Ensure unique names from different real sources
                unique_name = f"{os.path.basename(os.path.dirname(os.path.dirname(src)))}_{img_file}"
                dst_path = os.path.join(dest_folder, unique_name)
                
                # Copy file instead of move to avoid ruining original structure
                if not os.path.exists(dst_path):
                    shutil.copy2(src_path, dst_path)
                count += 1
        logger.info(f"Class '{cls_name}' populated with {count} images.")

def load_data():
    """Builds the Train and Validation tf.data.Dataset objects."""
    _prepare_unified_dataset()
    
    logger.info("Loading training and validation datasets...")
    train_ds = tf.keras.utils.image_dataset_from_directory(
        UNIFIED_DATASET_DIR,
        validation_split=0.2,
        subset="training",
        seed=123,
        image_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        label_mode='categorical'
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        UNIFIED_DATASET_DIR,
        validation_split=0.2,
        subset="validation",
        seed=123,
        image_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        label_mode='categorical'
    )
    
    # Pre-fetch cache optimization
    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)
    
    return train_ds, val_ds

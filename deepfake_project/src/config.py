import os

# Base Directory Configurations
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
UNIFIED_DATASET_DIR = os.path.join(BASE_DIR, "dataset_unified")

MODELS_DIR = os.path.join(BASE_DIR, "models")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")
GRAPHS_DIR = os.path.join(OUTPUTS_DIR, "graphs")
DEMO_RESULTS_DIR = os.path.join(OUTPUTS_DIR, "demo_results")
DEMO_INPUTS_DIR = os.path.join(BASE_DIR, "demo", "sample_inputs")

# Model Training Settings
IMG_HEIGHT = 128
IMG_WIDTH = 128
IMG_CHANNELS = 3
BATCH_SIZE = 16
EPOCHS = 15

# Class designations (Standardized)
CLASS_NAMES = ["Real Image", "Forgery Detected", "Deepfake Detected"]
NUM_CLASSES = len(CLASS_NAMES)

# Filepaths
MODEL_CHECKPOINT_PATH = os.path.join(MODELS_DIR, "best_model.h5")
FINAL_MODEL_PATH = os.path.join(MODELS_DIR, "cnn_model.h5")

def ensure_dirs():
    """Ensure all required output directories exist."""
    dirs_to_make = [MODELS_DIR, OUTPUTS_DIR, GRAPHS_DIR, DEMO_RESULTS_DIR, DEMO_INPUTS_DIR, UNIFIED_DATASET_DIR]
    for d in dirs_to_make:
        os.makedirs(d, exist_ok=True)
        
ensure_dirs()

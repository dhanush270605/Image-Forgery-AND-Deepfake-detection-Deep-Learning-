import os
import sys
import shutil

# Enable Python to traverse upwards to deeply nested src modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.predict import predict_single_image
from src.config import DEMO_INPUTS_DIR, DEMO_RESULTS_DIR, DATASET_DIR
from src.logger import logger

def _populate_demo_images():
    """Fetches generic sample images cleanly if missing"""
    if not os.path.exists(DEMO_INPUTS_DIR) or len(os.listdir(DEMO_INPUTS_DIR)) == 0:
        os.makedirs(DEMO_INPUTS_DIR, exist_ok=True)
        try:
            # Grab real source
            src_real = os.path.join(DATASET_DIR, "forgery", "real", "real_01.jpg")
            shutil.copy2(src_real, os.path.join(DEMO_INPUTS_DIR, "real_sample.jpg"))
            
            src_forgery = os.path.join(DATASET_DIR, "forgery", "fake", "fake_01.jpg")
            shutil.copy2(src_forgery, os.path.join(DEMO_INPUTS_DIR, "forgery_sample.jpg"))
            
            src_df = os.path.join(DATASET_DIR, "deepfake", "fake", "fake_02.jpg")
            shutil.copy2(src_df, os.path.join(DEMO_INPUTS_DIR, "deepfake_sample.jpg"))
        except Exception as e:
            logger.warning("Could not auto-populate demo test images.")

def run_demo():
    """
    Constructs the requested aesthetic presentation iterating through sample inputs 
    and outputting clear verdicts for Viva demonstration.
    """
    logger.info("Initializing Final Project Demonstration Pipeline...")
    _populate_demo_images()
    
    if not os.path.exists(DEMO_INPUTS_DIR) or len(os.listdir(DEMO_INPUTS_DIR)) == 0:
        logger.error("No sample images found! Create sample_inputs/ and add images.")
        return

    output_lines = []
    output_lines.append("=========================================")
    output_lines.append("🔍 DEEPFAKE DETECTOR FINAL DEMO SYSTEM 🔍")
    output_lines.append("=========================================")
    
    print("\n" + output_lines[1])
    print(output_lines[2])
    
    # Scan demo directory
    for img_file in os.listdir(DEMO_INPUTS_DIR):
        if not img_file.lower().endswith(('.png', '.jpg', '.jpeg')): continue
        
        img_path = os.path.join(DEMO_INPUTS_DIR, img_file)
        
        label, conf = predict_single_image(img_path)
        
        line = f"Image: {img_file} \t\t→ {label} (Conf: {(conf):.1f}%)"
        print(line)
        output_lines.append(line)
        
    output_lines.append("=========================================\n")
    print(output_lines[-1])
    
    # Save the output formally
    os.makedirs(DEMO_RESULTS_DIR, exist_ok=True)
    res_path = os.path.join(DEMO_RESULTS_DIR, "results.txt")
    with open(res_path, 'w', encoding='utf-8') as f:
        f.write("\n".join(output_lines))
        
    logger.info(f"Demo formally concluded and registered at -> {res_path}")

if __name__ == "__main__":
    run_demo()

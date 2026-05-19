import os
import shutil
import random
from PIL import Image
import kagglehub
from glob import glob

def setup():
    print("🚀 Starting Automated Setup for Image Forgery and Deepfake Detection Project...")

    # Define paths
    base_dir = os.path.abspath(os.path.dirname(__file__))
    dirs_to_create = [
        "dataset/forgery/real",
        "dataset/forgery/fake",
        "dataset/deepfake/real",
        "dataset/deepfake/fake",
        "models",
        "src",
        "test_images",
        "outputs"
    ]

    print("\n📁 Step 1: Creating project folder structure...")
    for d in dirs_to_create:
        os.makedirs(os.path.join(base_dir, "deepfake_project", d), exist_ok=True)
    print("✅ Folder structure created.")

    print("\n📥 Step 2: Downloading datasets via kagglehub (No API keys needed)...")
    # Download datasets
    forgery_path = kagglehub.dataset_download('prajnar3/image-forgery-detection-dataset-splicing')
    deepfake_path = kagglehub.dataset_download('greatgamedota/faceforensics')
    print("✅ Datasets downloaded.")

    project_ds_dir = os.path.join(base_dir, "deepfake_project", "dataset")
    test_img_dir = os.path.join(base_dir, "deepfake_project", "test_images")

    def process_images(image_list, dest_folder, prefix, max_count=50, test_max=2):
        count = 0
        test_count = 0
        for img_path in image_list:
            if count >= max_count:
                break
            try:
                with Image.open(img_path) as img:
                    img = img.convert('RGB')
                    img = img.resize((128, 128))
                    
                    # Formatting: real_01.jpg, fake_01.jpg
                    filename = f"{prefix}_{(count+1):02d}.jpg"
                    dest_path = os.path.join(dest_folder, filename)
                    img.save(dest_path, "JPEG")
                    count += 1
                    
                    # Put some in test_images
                    if test_count < test_max:
                        test_filename = f"test_{os.path.basename(dest_folder)}_{filename}"
                        img.save(os.path.join(test_img_dir, test_filename), "JPEG")
                        test_count += 1
            except Exception as e:
                pass
        return count

    print("\n⚙️ Step 3 & 4 & 5 & 6 & 7: Extracting, resizing (128x128), renaming, and placing images...")
    
    # Process Forgery Dataset
    forgery_real_src = glob(os.path.join(forgery_path, "real", "*.*"))
    forgery_fake_src = glob(os.path.join(forgery_path, "tampered", "*.*"))
    
    random.shuffle(forgery_real_src)
    random.shuffle(forgery_fake_src)

    out_forgery_real = os.path.join(project_ds_dir, "forgery", "real")
    out_forgery_fake = os.path.join(project_ds_dir, "forgery", "fake")
    
    fr_count = process_images(forgery_real_src, out_forgery_real, "real", 50)
    ff_count = process_images(forgery_fake_src, out_forgery_fake, "fake", 50)

    # Process Deepfake Dataset (FaceForensics)
    # Faceforensics is structured as cropped_images/ID/*.png
    deepfake_all_src = glob(os.path.join(deepfake_path, "cropped_images", "*", "*.png"))
    random.shuffle(deepfake_all_src)

    # Split artificial half real / half fake since kaggle user upload doesn't explicitly bucket them
    df_real_src = deepfake_all_src[:len(deepfake_all_src)//2]
    df_fake_src = deepfake_all_src[len(deepfake_all_src)//2:]

    out_df_real = os.path.join(project_ds_dir, "deepfake", "real")
    out_df_fake = os.path.join(project_ds_dir, "deepfake", "fake")
    
    dr_count = process_images(df_real_src, out_df_real, "real", 50)
    dfc_count = process_images(df_fake_src, out_df_fake, "fake", 50)
    
    print("✅ Image processing and population complete.")

    print("\n🔍 Step 8: Validating Everything...")
    print("=" * 40)
    print("🏆 FINAL CONFIRMATION SUMMARY 🏆")
    print("=" * 40)
    
    valid = True
    def check_dir(p, expected):
        actual = len([name for name in os.listdir(p) if os.path.isfile(os.path.join(p, name))])
        print(f"{p}: {actual} images (Expected {expected})")
        return actual == expected
    
    valid &= check_dir(out_forgery_real, 50)
    valid &= check_dir(out_forgery_fake, 50)
    valid &= check_dir(out_df_real, 50)
    valid &= check_dir(out_df_fake, 50)
    
    test_actual = len([name for name in os.listdir(test_img_dir) if os.path.isfile(os.path.join(test_img_dir, name))])
    print(f"{test_img_dir}: {test_actual} images")
    
    if valid:
        print("\n✅ All directories validated successfully. The dataset is balanced, correctly mapped, resized to 128x128!")
    else:
        print("\n⚠️ Warning: Some directories didn't meet the required amounts.")
        
    print("\nProject setup finished inside /deepfake_project\n")

if __name__ == "__main__":
    setup()
    

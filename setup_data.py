# setup_dataset_final.py

import os
import zipfile
import shutil
from tqdm import tqdm

def setup_dataset():
    project_root = os.getcwd()
    source_dir = os.path.join(project_root, "Startathon")
    
    # Define destination paths
    train_img_dest = os.path.join(project_root, "data", "train", "images")
    train_mask_dest = os.path.join(project_root, "data", "train", "masks")
    test_img_dest = os.path.join(project_root, "data", "test", "images")
    
    # Create directories
    for d in [train_img_dest, train_mask_dest, test_img_dest]:
        os.makedirs(d, exist_ok=True)

    # 1. Handle Training Data
    train_zip = os.path.join(source_dir, "Offroad_Segmentation_Training_Dataset.zip")
    if os.path.exists(train_zip):
        print(f"📦 Scanning {os.path.basename(train_zip)}...")
        with zipfile.ZipFile(train_zip, 'r') as z:
            all_files = z.namelist()
            
            # Find the exact folder names
            img_src_dir = next((f for f in all_files if "Color_Images" in f and f.endswith("/")), None)
            mask_src_dir = next((f for f in all_files if ("Label" in f or "Mask" in f) and f.endswith("/") and "Color" not in f), None)
            
            print(f"   Found Image Folder: {img_src_dir}")
            print(f"   Found Mask Folder:  {mask_src_dir}")
            
            if not img_src_dir or not mask_src_dir:
                print("❌ Could not auto-detect folders! extracting manually might be needed.")
                return

            # Extract Images
            print("   Extracting Images...")
            for file in tqdm([f for f in all_files if f.startswith(img_src_dir) and f.lower().endswith(('.png', '.jpg'))]):
                filename = os.path.basename(file)
                if filename:
                    target = os.path.join(train_img_dest, filename)
                    with open(target, "wb") as f_out:
                        f_out.write(z.read(file))

            # Extract Masks
            print("   Extracting Masks...")
            for file in tqdm([f for f in all_files if f.startswith(mask_src_dir) and f.lower().endswith(('.png', '.jpg'))]):
                filename = os.path.basename(file)
                if filename:
                    target = os.path.join(train_mask_dest, filename)
                    with open(target, "wb") as f_out:
                        f_out.write(z.read(file))
    else:
        print(f"❌ Zip not found: {train_zip}")

    # 2. Handle Test Data
    test_zip = os.path.join(source_dir, "Offroad_Segmentation_testImages.zip")
    if os.path.exists(test_zip):
        print(f"\n📦 Extracting Test Data...")
        with zipfile.ZipFile(test_zip, 'r') as z:
            for file in tqdm([f for f in z.namelist() if f.lower().endswith(('.png', '.jpg'))]):
                filename = os.path.basename(file)
                if filename:
                    target = os.path.join(test_img_dest, filename)
                    with open(target, "wb") as f_out:
                        f_out.write(z.read(file))
    else:
        print(f"⚠️ Test zip not found: {test_zip}")

    print("\n✅ Dataset setup finished!")
    print(f"   Images in data/train/images: {len(os.listdir(train_img_dest))}")
    print(f"   Masks in data/train/masks:   {len(os.listdir(train_mask_dest))}")

if __name__ == "__main__":
    setup_dataset()
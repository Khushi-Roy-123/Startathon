# extract_data.py

import zipfile
import os
import shutil
from tqdm import tqdm

def extract_dataset():
    # Paths
    project_root = os.getcwd()
    zip_path = os.path.join(project_root, "Startathon", "Offroad_Segmentation_Training_Dataset.zip")
    
    # Destination
    train_img_dest = os.path.join(project_root, "data", "train", "images")
    train_mask_dest = os.path.join(project_root, "data", "train", "masks")
    
    if not os.path.exists(zip_path):
        print(f"❌ Zip file not found: {zip_path}")
        return

    print(f"📦 Scanning {os.path.basename(zip_path)}...")
    
    with zipfile.ZipFile(zip_path, 'r') as z:
        all_files = z.namelist()
        
        # 1. FIND THE FOLDERS
        # Look for folder ending in "Color_Images/"
        img_folder = next((f for f in all_files if "Color_Images" in f and f.endswith("/")), None)
        
        # Look for folder ending in "Label_Images/" or similar
        mask_folder = next((f for f in all_files if ("Label" in f or "Mask" in f) and f.endswith("/") and "Color" not in f), None)
        
        print(f"\n🔎 FOUND FOLDERS:")
        print(f"   Images: {img_folder}")
        print(f"   Masks:  {mask_folder}")
        
        if not img_folder or not mask_folder:
            print("❌ Could not automatically detect folders.")
            print("   Listing all directories in zip to help debug:")
            dirs = set(os.path.dirname(f) for f in all_files)
            for d in sorted(dirs):
                print(f"    - {d}")
            return

        # 2. EXTRACT IMAGES
        print(f"\n🔄 Extracting Images to data/train/images/...")
        count = 0
        for file in tqdm(all_files):
            if file.startswith(img_folder) and not file.endswith("/"):
                filename = os.path.basename(file)
                if filename:
                    with open(os.path.join(train_img_dest, filename), "wb") as f:
                        f.write(z.read(file))
                    count += 1
        print(f"   ✅ Extracted {count} images.")

        # 3. EXTRACT MASKS
        print(f"\n🔄 Extracting Masks to data/train/masks/...")
        count = 0
        for file in tqdm(all_files):
            if file.startswith(mask_folder) and not file.endswith("/"):
                filename = os.path.basename(file)
                if filename:
                    with open(os.path.join(train_mask_dest, filename), "wb") as f:
                        f.write(z.read(file))
                    count += 1
        print(f"   ✅ Extracted {count} masks.")

if __name__ == "__main__":
    extract_dataset()
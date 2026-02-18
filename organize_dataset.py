# organize_dataset.py

import os
import shutil
from tqdm import tqdm

def move_files(src_dir, dest_dir):
    """Move all files from src to dest."""
    if not os.path.exists(src_dir):
        print(f"❌ Source not found: {src_dir}")
        return

    os.makedirs(dest_dir, exist_ok=True)
    
    files = [f for f in os.listdir(src_dir) if os.path.isfile(os.path.join(src_dir, f))]
    print(f"🔄 Moving {len(files)} files from {os.path.basename(src_dir)}...")
    
    for f in tqdm(files):
        shutil.move(os.path.join(src_dir, f), os.path.join(dest_dir, f))

def organize():
    base = os.getcwd()
    
    # --- 1. Define Source Paths (Based on your output) ---
    
    # Training
    train_src_img = os.path.join(base, "Startathon", "Offroad_Segmentation_Training_Dataset", "Offroad_Segmentation_Training_Dataset", "train", "Color_Images")
    train_src_mask = os.path.join(base, "Startathon", "Offroad_Segmentation_Training_Dataset", "Offroad_Segmentation_Training_Dataset", "train", "Segmentation")
    
    # Validation
    val_src_img = os.path.join(base, "Startathon", "Offroad_Segmentation_Training_Dataset", "Offroad_Segmentation_Training_Dataset", "val", "Color_Images")
    val_src_mask = os.path.join(base, "Startathon", "Offroad_Segmentation_Training_Dataset", "Offroad_Segmentation_Training_Dataset", "val", "Segmentation")
    
    # Test
    test_src_img = os.path.join(base, "Startathon", "Offroad_Segmentation_testImages", "Offroad_Segmentation_testImages", "Color_Images")
    
    # --- 2. Define Destination Paths ---
    train_dest_img = os.path.join(base, "data", "train", "images")
    train_dest_mask = os.path.join(base, "data", "train", "masks")
    
    val_dest_img = os.path.join(base, "data", "val", "images")
    val_dest_mask = os.path.join(base, "data", "val", "masks")
    
    test_dest_img = os.path.join(base, "data", "test", "images")

    # --- 3. Execute Moves ---
    print("🚀 Starting Organization...")
    
    move_files(train_src_img, train_dest_img)
    move_files(train_src_mask, train_dest_mask)
    
    move_files(val_src_img, val_dest_img)
    move_files(val_src_mask, val_dest_mask)
    
    move_files(test_src_img, test_dest_img)
    
    print("\n✅ Organization Complete!")
    print(f"Check: {base}\\data\\train\\images")

if __name__ == "__main__":
    organize()
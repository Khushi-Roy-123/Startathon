# class_mapper.py

import os
import cv2
import numpy as np
from tqdm import tqdm

def find_unique_values():
    mask_dir = "data/train/masks"
    files = sorted(os.listdir(mask_dir))
    
    unique_values = set()
    
    print(f"🔍 Scanning {len(files)} masks for unique class IDs...")
    
    for f in tqdm(files):
        if not f.endswith('.png'): continue
        
        path = os.path.join(mask_dir, f)
        # Load as ANYDEPTH to keep 16-bit values
        mask = cv2.imread(path, cv2.IMREAD_ANYDEPTH)
        
        if mask is None:
            print(f"❌ Failed to read: {f}")
            continue
            
        uniques = np.unique(mask)
        unique_values.update(uniques)
        
    print("\n✅ COMPLETE!")
    print("Found these unique pixel values:")
    sorted_vals = sorted(list(unique_values))
    print(sorted_vals)
    
    # Generate config dictionary automatically
    print("\n📋 Paste this into config.yaml:")
    print("class_map:")
    for idx, val in enumerate(sorted_vals):
        print(f"  {val}: {idx}  # Class {idx}")

if __name__ == "__main__":
    find_unique_values()
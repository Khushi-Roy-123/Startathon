# inspect_dataset.py

import os
import sys
import cv2
import numpy as np
from collections import Counter


def inspect_dataset(dataset_path):
    print("=" * 60)
    print("DATASET INSPECTION REPORT")
    print("=" * 60)

    # ---- 1. Full folder structure ----
    print("\n📁 FULL FOLDER STRUCTURE:")
    print("-" * 40)
    for root, dirs, files in os.walk(dataset_path):
        level = root.replace(dataset_path, "").count(os.sep)
        indent = "  " * level
        folder_name = os.path.basename(root)
        print(f"{indent}📁 {folder_name}/ ({len(files)} files)")
        for f in sorted(files)[:5]:
            print(f"{indent}  📄 {f}")
        if len(files) > 5:
            print(f"{indent}  ... and {len(files) - 5} more")

    # ---- 2. Count all files ----
    print("\n\n📊 FILE COUNT SUMMARY:")
    print("-" * 40)
    image_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.tiff')
    all_files = []
    for root, dirs, files in os.walk(dataset_path):
        for f in files:
            all_files.append(os.path.join(root, f))

    image_files = [f for f in all_files if f.lower().endswith(image_extensions)]
    other_files = [f for f in all_files if not f.lower().endswith(image_extensions)]

    print(f"  Total files: {len(all_files)}")
    print(f"  Image files: {len(image_files)}")
    print(f"  Other files: {len(other_files)}")

    if other_files:
        print(f"\n  Non-image files:")
        for f in other_files:
            print(f"    {os.path.relpath(f, dataset_path)}")

    # ---- 3. Inspect first 5 image files ----
    print("\n\n🖼️  SAMPLE IMAGE PROPERTIES:")
    print("-" * 40)
    sample_images = [f for f in image_files 
                     if not any(k in f.lower() 
                     for k in ['mask','label','seg','gt','anno'])]

    for img_path in sample_images[:5]:
        img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
        if img is not None:
            print(f"  File : {os.path.relpath(img_path, dataset_path)}")
            print(f"  Shape: {img.shape}")
            print(f"  Dtype: {img.dtype}")
            print(f"  Range: {img.min()} - {img.max()}")
            print()

    # ---- 4. Inspect mask files ----
    print("\n\n🎭 SAMPLE MASK PROPERTIES (CRITICAL):")
    print("-" * 40)
    mask_files = [f for f in image_files 
                  if any(k in f.lower() 
                  for k in ['mask','label','seg','gt','anno'])]

    if not mask_files:
        print("  ⚠️  No masks found by keyword.")
        print("  Trying ALL image files as potential masks...")
        mask_files = image_files

    for mask_path in mask_files[:5]:
        mask = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
        if mask is not None:
            print(f"  File : {os.path.relpath(mask_path, dataset_path)}")
            print(f"  Shape: {mask.shape}")
            print(f"  Dtype: {mask.dtype}")
            print(f"  Range: {mask.min()} - {mask.max()}")

            if mask.ndim == 2:
                unique_vals = np.unique(mask)
                print(f"  Type : SINGLE CHANNEL (class indices)")
                print(f"  Unique values: {unique_vals}")

            elif mask.ndim == 3:
                # Convert to RGB
                if mask.shape[2] == 4:
                    mask = mask[:, :, :3]
                mask_rgb = cv2.cvtColor(mask, cv2.COLOR_BGR2RGB)
                reshaped = mask_rgb.reshape(-1, 3)
                unique_colors = np.unique(reshaped, axis=0)
                print(f"  Type : RGB COLORED MASK")
                print(f"  Unique colors ({len(unique_colors)} total):")
                for color in unique_colors:
                    print(f"    RGB({color[0]:3d}, {color[1]:3d}, {color[2]:3d})")
            print()

    # ---- 5. Sample filenames to detect naming pattern ----
    print("\n\n🔤 FILENAME PATTERNS:")
    print("-" * 40)
    for f in sorted(image_files)[:10]:
        print(f"  {os.path.relpath(f, dataset_path)}")

    print("\n" + "=" * 60)
    print("INSPECTION COMPLETE - Paste output above to chat!")
    print("=" * 60)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python inspect_dataset.py <path_to_dataset>")
        sys.exit(1)

    path = sys.argv[1]
    if not os.path.exists(path):
        print(f"❌ Path not found: {path}")
        sys.exit(1)

    inspect_dataset(path)
import zipfile
import os

# Adjust this path if needed
zip_path = r"Startathon\Offroad_Segmentation_Training_Dataset.zip"

if not os.path.exists(zip_path):
    print(f"❌ Could not find: {zip_path}")
    print("Make sure you are running this from 'desert-segmentation' folder")
else:
    print(f"📂 Scanning: {zip_path} ...")
    with zipfile.ZipFile(zip_path, 'r') as z:
        print(f"   Total files: {len(z.namelist())}")
        print("\n👇 First 20 files in the zip:")
        for name in z.namelist()[:20]:
            print(f"   - {name}")
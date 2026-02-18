# src/predict.py

import torch
import os
import cv2
import numpy as np
from tqdm import tqdm
from dataset import load_config, get_transforms
from model import build_model
import albumentations as A
from albumentations.pytorch import ToTensorV2

def predict():
    config = load_config()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🔮 Inference on {device}")
    
    # Load Model
    model = build_model(config).to(device)
    weights_path = "outputs/weights/best_model.pth"
    
    if not os.path.exists(weights_path):
        print("❌ No weights found! Train the model first.")
        return
        
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.eval()
    
    # Setup Paths
    test_dir = os.path.join(config['dataset']['root_dir'], "test", "images")
    output_dir = "outputs/predictions"
    vis_dir = "outputs/visualizations"
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(vis_dir, exist_ok=True)
    
    images = sorted([f for f in os.listdir(test_dir) if f.lower().endswith(('.png', '.jpg'))])
    print(f"📂 Found {len(images)} test images")
    
    # Prepare colors for visualization
    class_colors = config['class_colors']
    # Create a color palette array (10 classes x 3 colors)
    palette = np.zeros((10, 3), dtype=np.uint8)
    for cls_idx, color in class_colors.items():
        palette[cls_idx] = color
        
    # Transform (Resize + Normalize only)
    transform = get_transforms(config, is_train=False)
    
    print("🚀 Starting Batch Prediction...")
    
    with torch.no_grad():
        for img_name in tqdm(images):
            img_path = os.path.join(test_dir, img_name)
            
            # Read Image
            image = cv2.imread(img_path)
            original_h, original_w = image.shape[:2]
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Preprocess
            augmented = transform(image=image_rgb, mask=np.zeros((original_h, original_w)))
            input_tensor = augmented['image'].unsqueeze(0).to(device)
            
            # Predict
            output = model(input_tensor)
            pred_mask = torch.argmax(output, dim=1).squeeze().cpu().numpy().astype(np.uint8)
            
            # Resize mask back to original image size
            # (The model output is 512x512, but input might be 540x960)
            pred_mask_resized = cv2.resize(pred_mask, (original_w, original_h), interpolation=cv2.INTER_NEAREST)
            
            # 1. Save Indexed Mask (0-9) - For Submission
            cv2.imwrite(os.path.join(output_dir, img_name), pred_mask_resized)
            
            # 2. Save Colored Visualization
            color_mask = palette[pred_mask_resized]
            color_mask_bgr = cv2.cvtColor(color_mask, cv2.COLOR_RGB2BGR)
            
            # Overlay
            overlay = cv2.addWeighted(image, 0.6, color_mask_bgr, 0.4, 0)
            cv2.imwrite(os.path.join(vis_dir, f"vis_{img_name}"), overlay)

    print(f"\n✅ Predictions saved to {output_dir}")
    print(f"🎨 Visualizations saved to {vis_dir}")

if __name__ == "__main__":
    predict()
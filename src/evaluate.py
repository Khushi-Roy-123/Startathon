# src/evaluate.py

import torch
import sys
import numpy as np
import os
import json
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from dataset import load_config, create_dataloaders
from model import build_model
from utils import IoUMeter

def evaluate():
    config = load_config()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"📊 Evaluating on {device}")
    
    # Load Model
    model = build_model(config).to(device)
    weights_path = "outputs/weights/best_model.pth"
    
    if not os.path.exists(weights_path):
        print("❌ No weights found! Train the model first.")
        return

    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.eval()
    
    # Load Data
    _, val_loader = create_dataloaders(config)
    
    iou_meter = IoUMeter(config['dataset']['num_classes'])
    
    # Confusion Matrix
    num_classes = config['dataset']['num_classes']
    confusion_matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    
    print("🔍 Running Evaluation loop...")
    with torch.no_grad():
        for imgs, masks, _ in tqdm(val_loader):
            imgs = imgs.to(device)
            masks = masks.to(device)
            
            outputs = model(imgs)
            preds = torch.argmax(outputs, dim=1)
            
            iou_meter.update(preds, masks)
            
            # Update Confusion Matrix
            preds_np = preds.cpu().numpy().flatten()
            masks_np = masks.cpu().numpy().flatten()
            
            # Fast confusion matrix update
            hist = np.bincount(
                num_classes * masks_np + preds_np,
                minlength=num_classes ** 2
            ).reshape(num_classes, num_classes)
            confusion_matrix += hist

    iou_per_class, miou = iou_meter.get_iou()
    
    # --- REPORTING ---
    print("\n" + "="*40)
    print(f"🏆 Mean IoU: {miou:.4f}")
    print("="*40)
    
    results = {
        "mean_iou": float(miou),
        "class_iou": {}
    }
    
    class_names = config['class_names']
    
    print(f"{'Class ID':<10} {'Class Name':<20} {'IoU':<10}")
    print("-" * 40)
    for i, iou in enumerate(iou_per_class):
        name = class_names.get(i, f"Class {i}")
        results["class_iou"][name] = float(iou)
        print(f"{i:<10} {name:<20} {iou:.4f}")
        
    # Save Results
    os.makedirs("outputs/logs", exist_ok=True)
    with open("outputs/logs/eval_results.json", "w") as f:
        json.dump(results, f, indent=4)
        
    # Plot Confusion Matrix
    plt.figure(figsize=(10, 8))
    # Normalize
    row_sums = confusion_matrix.sum(axis=1, keepdims=True)
    norm_conf_mx = confusion_matrix / (row_sums + 1e-6)
    
    sns.heatmap(norm_conf_mx, annot=False, cmap='Blues', 
                xticklabels=[class_names[i] for i in range(num_classes)],
                yticklabels=[class_names[i] for i in range(num_classes)])
    plt.title(f"Confusion Matrix (mIoU: {miou:.3f})")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig("outputs/logs/confusion_matrix.png")
    print("\n✅ Results saved to outputs/logs/")

if __name__ == "__main__":
    evaluate()
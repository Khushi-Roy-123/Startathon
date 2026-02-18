# src/train.py

import torch
import sys
import os
from tqdm import tqdm
from dataset import load_config, create_dataloaders
from model import build_model, CombinedLoss
from utils import IoUMeter

def main():
    config = load_config()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🚀 Training on {device}")
    
    os.makedirs("outputs/weights", exist_ok=True)
    
    train_loader, val_loader = create_dataloaders(config)
    model = build_model(config).to(device)
    
    criterion = CombinedLoss().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['training']['learning_rate'])
    scaler = torch.cuda.amp.GradScaler()
    
    best_miou = 0.0
    
    for epoch in range(config['training']['epochs']):
        print(f"\nEpoch {epoch+1}/{config['training']['epochs']}")
        
        # Train
        model.train()
        train_loss = 0
        pbar = tqdm(train_loader, desc="Training")
        
        for imgs, masks, _ in pbar:
            imgs, masks = imgs.to(device), masks.to(device)
            
            optimizer.zero_grad()
            with torch.cuda.amp.autocast():
                outputs = model(imgs)
                loss = criterion(outputs, masks)
                
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            train_loss += loss.item()
            pbar.set_postfix(loss=loss.item())
            
        # Validate
        model.eval()
        iou_meter = IoUMeter(config['dataset']['num_classes'])
        val_loss = 0
        
        with torch.no_grad():
            for imgs, masks, _ in tqdm(val_loader, desc="Validating"):
                imgs, masks = imgs.to(device), masks.to(device)
                outputs = model(imgs)
                val_loss += criterion(outputs, masks).item()
                
                preds = torch.argmax(outputs, dim=1)
                iou_meter.update(preds, masks)
        
        iou_per_class, miou = iou_meter.get_iou()
        print(f"📉 Train Loss: {train_loss/len(train_loader):.4f} | Val Loss: {val_loss/len(val_loader):.4f}")
        print(f"🏆 mIoU: {miou:.4f}")
        
        # Save best
        if miou > best_miou:
            best_miou = miou
            torch.save(model.state_dict(), "outputs/weights/best_model.pth")
            print("✅ Model Saved!")

if __name__ == "__main__":
    main()
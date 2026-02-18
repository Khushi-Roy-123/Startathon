# src/dataset.py

import os
import cv2
import yaml
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2

def load_config(config_path="configs/config.yaml"):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

class DesertDataset(Dataset):
    def __init__(self, image_dir, mask_dir, config, transform=None):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.config = config
        self.transform = transform
        
        # Load mapping from config
        self.mapping = {int(k): int(v) for k, v in config['mapping'].items()}
        
        self.images = sorted([f for f in os.listdir(image_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
        
        # Create a lookup table for fast mapping
        self.lookup_table = np.zeros(10001, dtype=np.uint8)
        for src_val, target_idx in self.mapping.items():
            self.lookup_table[src_val] = target_idx

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_name = self.images[idx]
        img_path = os.path.join(self.image_dir, img_name)
        
        # Load Image
        image = cv2.imread(img_path)
        if image is None:
             # Skip or handle error, but for now raise
             raise FileNotFoundError(f"Image not found: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Load Mask
        mask = None
        if self.mask_dir:
            mask_path = os.path.join(self.mask_dir, img_name)
            if os.path.exists(mask_path):
                # Read as 16-bit
                mask = cv2.imread(mask_path, cv2.IMREAD_ANYDEPTH)
                if mask is not None:
                    mask = np.clip(mask, 0, 10000)
                    mask = self.lookup_table[mask]

        # Handle missing masks (e.g. test set)
        if mask is None:
            mask = np.zeros((image.shape[0], image.shape[1]), dtype=np.int64)

        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask'].long()
            
        return image, mask, img_name

def get_transforms(config, is_train=True):
    height, width = config['augmentation']['random_crop']
    norm_mean = config['augmentation']['normalize']['mean']
    norm_std = config['augmentation']['normalize']['std']
    
    transforms = []
    
    if is_train:
        # FIXED for Albumentations 2.0: 
        # 1. 'scale' must be a tuple (min, max) where max <= 1.0 for RandomResizedCrop
        # 2. 'size' is required
        transforms.append(A.RandomResizedCrop(size=(height, width), scale=(0.5, 1.0)))
        transforms.extend([
            A.HorizontalFlip(p=0.5),
            A.ShiftScaleRotate(shift_limit=0.0625, scale_limit=0.1, rotate_limit=15, p=0.5),
            A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.5),
            A.GaussNoise(p=0.2),
        ])
    else:
        transforms.append(A.Resize(height=height, width=width))
        
    transforms.extend([
        A.Normalize(mean=norm_mean, std=norm_std),
        ToTensorV2()
    ])
    
    return A.Compose(transforms)

def create_dataloaders(config):
    # Paths
    train_dir = os.path.join(config['dataset']['root_dir'], "train")
    val_dir = os.path.join(config['dataset']['root_dir'], "val")
    
    train_ds = DesertDataset(
        image_dir=os.path.join(train_dir, "images"),
        mask_dir=os.path.join(train_dir, "masks"),
        config=config,
        transform=get_transforms(config, is_train=True)
    )
    
    val_ds = DesertDataset(
        image_dir=os.path.join(val_dir, "images"),
        mask_dir=os.path.join(val_dir, "masks"),
        config=config,
        transform=get_transforms(config, is_train=False)
    )
    
    # num_workers=0 is safer on Windows to avoid process crashing
    train_loader = DataLoader(train_ds, batch_size=config['training']['batch_size'], shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=config['training']['batch_size'], shuffle=False, num_workers=0, pin_memory=True)
    
    return train_loader, val_loader
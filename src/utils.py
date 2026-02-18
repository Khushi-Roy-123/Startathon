# src/utils.py

import torch
import numpy as np

class IoUMeter:
    def __init__(self, num_classes):
        self.num_classes = num_classes
        self.intersection = np.zeros(num_classes)
        self.union = np.zeros(num_classes)
        
    def update(self, pred, target):
        pred = pred.cpu().numpy()
        target = target.cpu().numpy()
        
        for cls in range(self.num_classes):
            p = (pred == cls)
            t = (target == cls)
            
            self.intersection[cls] += np.logical_and(p, t).sum()
            self.union[cls] += np.logical_or(p, t).sum()
            
    def get_iou(self):
        iou = self.intersection / (self.union + 1e-6)
        return iou, np.mean(iou)
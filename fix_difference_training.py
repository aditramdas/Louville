"""
Fix the difference head training issues:
1. Add class balancing for 3-class difference prediction
2. Fix confidence head pseudo-label generation  
3. Improve loss function weights
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict

class BalancedCrossEntropyLoss(nn.Module):
    """CrossEntropyLoss with class balancing for difference head."""
    
    def __init__(self, class_weights=None, reduction='none'):
        super().__init__()
        self.class_weights = class_weights
        self.reduction = reduction
        
    def forward(self, input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            input: [B, 3, H, W] - logits for 3 classes {-1, 0, +1} → {0, 1, 2}
            target: [B, H, W] - class indices {0, 1, 2}
        """
        if self.class_weights is not None:
            weights = self.class_weights.to(input.device)
            return F.cross_entropy(input, target, weight=weights, reduction=self.reduction)
        else:
            return F.cross_entropy(input, target, reduction=self.reduction)


class ImprovedMultiHeadLoss(nn.Module):
    """Improved multi-head loss with class balancing and better confidence training."""
    
    def __init__(self, 
                 factor_weight: float = 1.0,
                 difference_weight: float = 2.0,  # Increased weight
                 confidence_weight: float = 0.5,  # Increased weight
                 difference_class_weights: torch.Tensor = None):
        super().__init__()
        
        self.factor_weight = factor_weight
        self.difference_weight = difference_weight
        self.confidence_weight = confidence_weight
        
        # Loss functions
        self.factor_loss = nn.BCEWithLogitsLoss(reduction='none')
        
        # Balanced difference loss
        if difference_class_weights is None:
            # Default weights based on typical distribution: D=-1 (12%), D=0 (42%), D=+1 (46%)
            # Inverse frequency weighting
            difference_class_weights = torch.tensor([1.0/0.12, 1.0/0.42, 1.0/0.46])
            difference_class_weights = difference_class_weights / difference_class_weights.sum() * 3  # Normalize
            
        self.difference_loss = BalancedCrossEntropyLoss(difference_class_weights, reduction='none')
        self.confidence_loss = nn.BCEWithLogitsLoss(reduction='none')
        
    def forward(self, 
                predictions: Dict[str, torch.Tensor], 
                targets: Dict[str, torch.Tensor],
                hole_mask: torch.Tensor,
                train_mask: torch.Tensor,
                stage: str = 'factor') -> Dict[str, torch.Tensor]:
        """Compute multi-head loss with improvements."""
        
        losses = {}
        loss_mask = hole_mask * train_mask  # Only compute loss in masked training region
        
        if stage == 'factor':
            # Stage 1: Only train factor head
            factor_loss = self.factor_loss(predictions['factor'], targets['factor'])
            factor_loss = (factor_loss * loss_mask).sum() / (loss_mask.sum() + 1e-8)
            losses['factor'] = factor_loss * self.factor_weight
            
            # Zero out other losses
            losses['difference'] = torch.tensor(0.0, device=predictions['factor'].device)
            losses['confidence'] = torch.tensor(0.0, device=predictions['factor'].device)
            
        else:  # stage == 'difference'
            # Stage 2: Train all heads with improved difference training
            
            # Factor loss (auxiliary, maintain performance)
            factor_loss = self.factor_loss(predictions['factor'], targets['factor'])
            factor_loss = (factor_loss * loss_mask).sum() / (loss_mask.sum() + 1e-8)
            losses['factor'] = factor_loss * 0.2  # Reduced but not zero
            
            # Improved difference loss with class balancing
            diff_mask = loss_mask  # Train on ALL pixels, not just where D != 0
            if diff_mask.sum() > 0:
                # Convert {-1,0,1} to {0,1,2} for CrossEntropyLoss
                diff_targets_converted = (targets['difference'] + 1).long()
                diff_targets_converted = torch.clamp(diff_targets_converted, 0, 2)
                
                # Apply balanced CrossEntropyLoss
                diff_loss_raw = self.difference_loss(predictions['difference'], diff_targets_converted)
                diff_loss = (diff_loss_raw * diff_mask).sum() / (diff_mask.sum() + 1e-8)
                losses['difference'] = diff_loss * self.difference_weight
            else:
                losses['difference'] = torch.tensor(0.0, device=predictions['difference'].device)
            
            # Improved confidence loss
            if diff_mask.sum() > 0:
                # Better pseudo-label generation
                with torch.no_grad():
                    # Get true difference values
                    true_diff = targets['difference']  # {-1, 0, 1}
                    
                    # Get predicted difference class
                    diff_pred_logits = predictions['difference']
                    diff_pred_class = torch.argmax(diff_pred_logits, dim=1)  # {0, 1, 2}
                    diff_pred_values = diff_pred_class - 1  # {0, 1, 2} → {-1, 0, 1}
                    
                    # Confidence target: 1 if prediction matches truth, 0 otherwise
                    confidence_target = (diff_pred_values == true_diff).float()
                    
                    # Only train confidence where difference is non-zero (more meaningful)
                    nonzero_diff_mask = (true_diff != 0).float()
                    confidence_mask = diff_mask * nonzero_diff_mask
                
                if confidence_mask.sum() > 0:
                    conf_loss = self.confidence_loss(predictions['confidence'], confidence_target)
                    conf_loss = (conf_loss * confidence_mask).sum() / (confidence_mask.sum() + 1e-8)
                    losses['confidence'] = conf_loss * self.confidence_weight
                else:
                    losses['confidence'] = torch.tensor(0.0, device=predictions['confidence'].device)
            else:
                losses['confidence'] = torch.tensor(0.0, device=predictions['confidence'].device)
        
        # Total loss
        losses['total'] = losses['factor'] + losses['difference'] + losses['confidence']
        
        return losses


def create_improved_model_and_loss():
    """Create model with improved loss function."""
    from models import UNetWithHeads
    
    # Create model (architecture is fine)
    model = UNetWithHeads(in_channels=26, base_channels=64, num_downs=3)
    
    # Create improved loss with class balancing
    # Compute class weights based on expected distribution
    # D=-1: 12%, D=0: 42%, D=+1: 46%
    class_freqs = torch.tensor([0.12, 0.42, 0.46])
    class_weights = 1.0 / class_freqs
    class_weights = class_weights / class_weights.sum() * 3  # Normalize to sum to 3
    
    print(f"Difference class weights: {class_weights}")
    print(f"  D=-1 (class 0): {class_weights[0]:.3f}")
    print(f"  D=0  (class 1): {class_weights[1]:.3f}")  
    print(f"  D=+1 (class 2): {class_weights[2]:.3f}")
    
    criterion = ImprovedMultiHeadLoss(
        factor_weight=1.0,
        difference_weight=3.0,      # Higher weight for main task
        confidence_weight=0.8,      # Higher weight for confidence
        difference_class_weights=class_weights
    )
    
    return model, criterion


def analyze_current_difference_distribution():
    """Analyze the actual difference distribution in our data."""
    from ulam_spiral import UlamSpiral
    
    print("Analyzing difference distribution in training data...")
    
    spiral = UlamSpiral(1025)
    difference = spiral.generate_difference(29)
    
    # Get training ring (0-70%)
    train_mask = spiral.get_ring_mask(0.0, 0.7)
    train_diff = difference[train_mask]
    
    unique, counts = np.unique(train_diff, return_counts=True)
    total = len(train_diff)
    
    print(f"\nTraining data difference distribution:")
    for val, count in zip(unique, counts):
        pct = count / total * 100
        print(f"  D={int(val):2d}: {count:7d} pixels ({pct:5.1f}%)")
    
    # Compute class weights
    class_counts = np.zeros(3)
    for val, count in zip(unique, counts):
        class_idx = int(val + 1)  # {-1,0,1} → {0,1,2}
        if 0 <= class_idx <= 2:
            class_counts[class_idx] = count
    
    class_freqs = class_counts / class_counts.sum()
    class_weights = 1.0 / (class_freqs + 1e-8)  # Add small epsilon to avoid division by zero
    class_weights = class_weights / class_weights.sum() * 3
    
    print(f"\nRecommended class weights:")
    for i, (freq, weight) in enumerate(zip(class_freqs, class_weights)):
        diff_val = i - 1  # {0,1,2} → {-1,0,1}
        print(f"  D={diff_val:2d}: freq={freq:.3f}, weight={weight:.3f}")
    
    return torch.tensor(class_weights, dtype=torch.float32)


if __name__ == '__main__':
    print("=== DIFFERENCE HEAD TRAINING FIXES ===")
    
    # Analyze current distribution
    recommended_weights = analyze_current_difference_distribution()
    
    print(f"\n=== CREATING IMPROVED MODEL ===")
    model, criterion = create_improved_model_and_loss()
    
    print(f"\n✅ Improvements implemented:")
    print(f"  1. ✅ Class-balanced CrossEntropyLoss for difference head")
    print(f"  2. ✅ Improved confidence pseudo-label generation")
    print(f"  3. ✅ Better loss weights (difference: 3.0, confidence: 0.8)")
    print(f"  4. ✅ Train difference on ALL pixels, not just non-zero")
    print(f"  5. ✅ Confidence training focused on non-zero differences")
    
    print(f"\n🚀 Ready to retrain Stage 2 with fixes!")
    print(f"   Use: python train_stage2_only.py --epochs 20 --lr-stage2 1e-4")

"""
U-Net and Vision Transformer models for Liouville function prediction.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional
import math


class ConvBlock(nn.Module):
    """Basic convolutional block with BatchNorm and ReLU."""
    
    def __init__(self, in_channels: int, out_channels: int, 
                 kernel_size: int = 3, padding: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size, padding=padding)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        
    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        return x


class DilatedBottleneck(nn.Module):
    """Bottleneck with dilated convolutions for larger receptive field."""
    
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, dilation=1)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=2, dilation=2)
        self.conv3 = nn.Conv2d(channels, channels, 3, padding=4, dilation=4)
        self.conv4 = nn.Conv2d(channels, channels, 3, padding=8, dilation=8)
        self.bn = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)
        
    def forward(self, x):
        residual = x
        x = self.relu(self.bn(self.conv1(x)))
        x = self.relu(self.bn(self.conv2(x)))
        x = self.relu(self.bn(self.conv3(x)))
        x = self.relu(self.bn(self.conv4(x)))
        return x + residual


class UNetWithHeads(nn.Module):
    """U-Net with three prediction heads for Factor, Difference, and Confidence."""
    
    def __init__(self, 
                 in_channels: int = 26,  # 1 image + 1 mask + 6 geometric + 18 modular
                 base_channels: int = 64,
                 num_downs: int = 3):
        super().__init__()
        
        self.in_channels = in_channels
        self.base_channels = base_channels
        
        # Encoder path
        self.encoder_blocks = nn.ModuleList()
        self.pool = nn.MaxPool2d(2)
        
        channels = base_channels
        prev_channels = in_channels
        
        for i in range(num_downs):
            self.encoder_blocks.append(ConvBlock(prev_channels, channels))
            prev_channels = channels
            channels = min(channels * 2, 512)  # Cap at 512 channels
            
        # Bottleneck with dilated convolutions
        self.bottleneck = nn.Sequential(
            ConvBlock(prev_channels, channels),
            DilatedBottleneck(channels),
            DilatedBottleneck(channels)
        )
        
        # Decoder path
        self.decoder_blocks = nn.ModuleList()
        self.up_convs = nn.ModuleList()
        
        for i in range(num_downs):
            self.up_convs.append(
                nn.ConvTranspose2d(channels, prev_channels, 2, stride=2)
            )
            self.decoder_blocks.append(
                ConvBlock(prev_channels * 2, prev_channels)  # *2 for skip connection
            )
            channels = prev_channels
            prev_channels = base_channels * (2 ** (num_downs - i - 2)) if i < num_downs - 1 else base_channels
            prev_channels = max(prev_channels, base_channels)
            
        # Three heads
        self.factor_head = nn.Conv2d(base_channels, 1, 1)
        self.difference_head = nn.Conv2d(base_channels, 3, 1)  
        self.confidence_head = nn.Conv2d(base_channels, 1, 1)
        
        # Initialize weights
        self._initialize_weights()
        
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
                
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (B, C, H, W)
            
        Returns:
            Dictionary with 'factor', 'difference', and 'confidence' logits
        """
        # Encoder
        encoder_features = []
        
        for i, block in enumerate(self.encoder_blocks):
            x = block(x)
            encoder_features.append(x)
            x = self.pool(x)
            
        # Bottleneck
        x = self.bottleneck(x)
        
        # Decoder with skip connections
        for i, (up_conv, decoder_block) in enumerate(zip(self.up_convs, self.decoder_blocks)):
            x = up_conv(x)
            # Get corresponding encoder features
            skip_features = encoder_features[-(i+1)]
            
            # Handle size mismatch for odd-sized inputs
            if x.shape[2] != skip_features.shape[2] or x.shape[3] != skip_features.shape[3]:
                # Pad x to match skip_features size
                diff_h = skip_features.shape[2] - x.shape[2]
                diff_w = skip_features.shape[3] - x.shape[3]
                x = F.pad(x, [diff_w//2, diff_w - diff_w//2, 
                             diff_h//2, diff_h - diff_h//2])
            
            # Concatenate along channel dimension
            x = torch.cat([x, skip_features], dim=1)
            x = decoder_block(x)
            
        # Apply heads
        factor_logits = self.factor_head(x)
        difference_logits = self.difference_head(x)
        confidence_logits = self.confidence_head(x)
        
        return {
            'factor': factor_logits.squeeze(1),
            'difference': difference_logits,
            'confidence': confidence_logits.squeeze(1)
        }


class FocalBCELoss(nn.Module):
    """Focal Binary Cross Entropy Loss for handling class imbalance."""
    
    def __init__(self, gamma: float = 2.0, pos_weight: Optional[float] = None):
        super().__init__()
        self.gamma = gamma
        self.pos_weight = pos_weight
        
    def forward(self, logits: torch.Tensor, targets: torch.Tensor, 
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Compute focal BCE loss.
        
        Args:
            logits: Model predictions (before sigmoid)
            targets: Ground truth (0 or 1)
            mask: Optional mask for selective loss computation
            
        Returns:
            Scalar loss value
        """
        probs = torch.sigmoid(logits)
        
        # Standard BCE loss
        if self.pos_weight is not None:
            ce_loss = F.binary_cross_entropy_with_logits(
                logits, targets, reduction='none', pos_weight=self.pos_weight
            )
        else:
            ce_loss = F.binary_cross_entropy_with_logits(
                logits, targets, reduction='none'
            )
        
        # Focal weight
        p_t = probs * targets + (1 - probs) * (1 - targets)
        focal_weight = (1 - p_t) ** self.gamma
        
        focal_loss = focal_weight * ce_loss
        
        if mask is not None:
            focal_loss = focal_loss * mask
            return focal_loss.sum() / (mask.sum() + 1e-8)
        else:
            return focal_loss.mean()


class MultiHeadLoss(nn.Module):
    """Combined loss for all three heads."""
    
    def __init__(self, 
                 focal_gamma: float = 2.0,
                 factor_weight: float = 1.0,
                 difference_weight: float = 3.0,  # Increased weight
                 confidence_weight: float = 0.8):  # Increased weight
        super().__init__()
        
        self.factor_loss = nn.BCEWithLogitsLoss(reduction='none')
        
        # Class-balanced difference loss based on actual distribution
        # D=-1: 8.6%, D=0: 48.7%, D=+1: 42.7%
        class_freqs = torch.tensor([0.086, 0.487, 0.427])
        class_weights = 1.0 / class_freqs
        class_weights = class_weights / class_weights.sum() * 3  # Normalize
        self.register_buffer('difference_class_weights', class_weights)
        
        self.difference_loss = nn.CrossEntropyLoss(reduction='none')
        self.confidence_loss = nn.BCEWithLogitsLoss(reduction='none')
        
        self.factor_weight = factor_weight
        self.difference_weight = difference_weight
        self.confidence_weight = confidence_weight
        
    def forward(self, 
                predictions: Dict[str, torch.Tensor],
                targets: Dict[str, torch.Tensor],
                hole_mask: torch.Tensor,
                train_mask: torch.Tensor,
                stage: str = 'factor') -> Dict[str, torch.Tensor]:
        """
        Compute combined loss.
        
        Args:
            predictions: Dict with 'factor', 'difference', 'confidence' predictions
            targets: Dict with ground truth values
            hole_mask: Mask indicating holes to inpaint
            train_mask: Mask for training region (ring mask)
            stage: Training stage ('factor' or 'difference')
            
        Returns:
            Dict with individual losses and total loss
        """
        # Combined mask: only compute loss inside hole AND training region
        loss_mask = hole_mask * train_mask
        
        losses = {}
        
        if stage == 'factor':
            # Stage 1: Only train factor head
            factor_loss = self.factor_loss(predictions['factor'], targets['factor'])
            factor_loss = (factor_loss * loss_mask).sum() / (loss_mask.sum() + 1e-8)
            losses['factor'] = factor_loss
            losses['total'] = factor_loss
            
        else:  # stage == 'difference'
            # Stage 2: Train all heads with focus on difference
            
            # Factor loss (auxiliary, reduced weight)
            factor_loss = self.factor_loss(predictions['factor'], targets['factor'])
            factor_loss = (factor_loss * loss_mask).sum() / (loss_mask.sum() + 1e-8)
            losses['factor'] = factor_loss * 0.1  # Reduced weight
            
            # Difference loss (main loss, train on ALL pixels for better balance)
            diff_mask = loss_mask  # Train on all pixels, not just non-zero
            if diff_mask.sum() > 0:
                # Convert {-1,0,1} to {0,1,2} for CrossEntropyLoss
                diff_targets_converted = (targets['difference'] + 1).long()  # {-1,0,1} → {0,1,2}
                
                # Ensure targets are in valid range [0, 2]
                diff_targets_converted = torch.clamp(diff_targets_converted, 0, 2)
                
                # Apply class-balanced CrossEntropyLoss
                diff_loss_raw = F.cross_entropy(
                    predictions['difference'], 
                    diff_targets_converted, 
                    weight=self.difference_class_weights.to(predictions['difference'].device),
                    reduction='none'
                )
                diff_loss = (diff_loss_raw * diff_mask).sum() / (diff_mask.sum() + 1e-8)
                losses['difference'] = diff_loss * self.difference_weight
            else:
                losses['difference'] = torch.tensor(0.0, device=predictions['difference'].device)
            
            # Improved confidence loss (focus on non-zero differences)
            if diff_mask.sum() > 0:
                with torch.no_grad():
                    # Get predicted class from 3-channel output
                    diff_pred_class = torch.argmax(predictions['difference'], dim=1)
                    diff_pred_converted = diff_pred_class - 1  # {0,1,2} → {-1,0,1}
                    
                    # Check if prediction matches target
                    pseudo_correct = (diff_pred_converted == targets['difference']).float()
                    
                    # Focus confidence training on non-zero differences (more meaningful)
                    nonzero_diff_mask = (targets['difference'] != 0).float()
                    confidence_mask = diff_mask * nonzero_diff_mask
                
                if confidence_mask.sum() > 0:
                    conf_loss = self.confidence_loss(predictions['confidence'], pseudo_correct)
                    conf_loss = (conf_loss * confidence_mask).sum() / (confidence_mask.sum() + 1e-8)
                    losses['confidence'] = conf_loss * self.confidence_weight
                else:
                    losses['confidence'] = torch.tensor(0.0, device=predictions['confidence'].device)
            else:
                losses['confidence'] = torch.tensor(0.0, device=predictions['confidence'].device)
            
            # Total loss
            losses['total'] = losses['factor'] + losses['difference'] + losses['confidence']
            
        return losses


def create_model(model_type: str = 'unet',
                 in_channels: int = 26,
                 base_channels: int = 64) -> nn.Module:
    """
    Create model based on type.
    
    Args:
        model_type: 'unet' or 'vit' (Vision Transformer)
        in_channels: Number of input channels
        base_channels: Base number of channels for U-Net
        
    Returns:
        Model instance
    """
    if model_type == 'unet':
        return UNetWithHeads(in_channels, base_channels)
    else:
        raise NotImplementedError(f"Model type {model_type} not implemented yet")
        # TODO: Implement ViT model 
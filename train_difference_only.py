"""
Training script for Difference head only - separate model approach.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from torch.cuda.amp import autocast, GradScaler
import numpy as np
from tqdm import tqdm
import os
import argparse
from typing import Dict, Optional
import json
from datetime import datetime
import gc

from models import create_model
from dataset import create_dataloaders

# Try to import wandb
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False


class DifferenceOnlyTrainer:
    """Trainer for Difference head only."""
    
    def __init__(self, 
                 model: nn.Module,
                 device: torch.device,
                 checkpoint_dir: str = 'checkpoints',
                 log_dir: str = 'logs',
                 use_wandb: bool = False,
                 wandb_project: str = 'liouville-difference-only',
                 wandb_config: Optional[Dict] = None,
                 mixed_precision: bool = True,
                 gradient_accumulation_steps: int = 1):
        
        self.model = model
        self.device = device
        self.checkpoint_dir = checkpoint_dir
        self.log_dir = log_dir
        self.use_wandb = use_wandb and WANDB_AVAILABLE
        self.mixed_precision = mixed_precision
        self.gradient_accumulation_steps = gradient_accumulation_steps
        
        # Create directories
        os.makedirs(checkpoint_dir, exist_ok=True)
        os.makedirs(log_dir, exist_ok=True)
        
        # Tensorboard writer
        self.writer = SummaryWriter(log_dir)
        
        # Initialize wandb if requested
        if self.use_wandb:
            try:
                wandb.init(
                    project=wandb_project,
                    config=wandb_config,
                    name=f"difference_only_run_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                    tags=['liouville', 'difference-only', 'unet', 'optimized']
                )
                # Log model architecture
                wandb.watch(model, log='all', log_freq=100)
                print("✓ W&B logging enabled")
            except Exception as e:
                print(f"⚠️  W&B initialization failed: {e}")
                print("   Continuing without W&B logging...")
                self.use_wandb = False
        
        # Mixed precision scaler
        self.scaler = GradScaler() if mixed_precision else None
        
        # Loss function - only difference loss (3-class CrossEntropy)
        self.criterion = nn.CrossEntropyLoss(reduction='none')
        
        # Class weights for difference (D=-1: 8.6%, D=0: 48.7%, D=+1: 42.7%)
        self.difference_class_weights = torch.tensor([2.18, 0.45, 0.52])  # Inverse frequency weights
        
        # Training state
        self.current_epoch = 0
        self.global_step = 0
        self.best_val_loss = float('inf')
        
        print(f"Difference-Only Trainer settings:")
        print(f"  Mixed Precision: {mixed_precision}")
        print(f"  Gradient Accumulation Steps: {gradient_accumulation_steps}")
        print(f"  Class Weights: D=-1: {self.difference_class_weights[0]:.2f}, D=0: {self.difference_class_weights[1]:.2f}, D=+1: {self.difference_class_weights[2]:.2f}")
        
    def train_epoch(self, 
                   dataloader,
                   optimizer,
                   epoch: int = 0):
        """Train for one epoch with memory optimization."""
        
        self.model.train()
        total_loss = 0
        difference_loss = 0
        difference_accuracy = 0
        num_batches = 0
        
        # Clear cache before starting
        torch.cuda.empty_cache()
        gc.collect()
        
        pbar = tqdm(dataloader, desc=f'Epoch {epoch} [Difference]')
        
        for batch_idx, batch in enumerate(pbar):
            # Move to device
            inputs = batch['inputs'].to(self.device, non_blocking=True)
            difference_targets = batch['targets']['difference'].to(self.device, non_blocking=True)
            hole_mask = batch['hole_mask'].to(self.device, non_blocking=True)
            train_mask = batch['train_mask'].to(self.device, non_blocking=True)
            
            # Convert difference targets from {-1, 0, 1} to {0, 1, 2} for CrossEntropy
            difference_targets_converted = (difference_targets + 1).long()
            
            # Mixed precision forward pass
            if self.mixed_precision:
                with autocast():
                    predictions = self.model(inputs)
                    difference_pred = predictions['difference']
                    
                    # Calculate difference loss only
                    difference_loss_batch = self.criterion(difference_pred, difference_targets_converted)
                    difference_loss_batch = (difference_loss_batch * train_mask).mean()
                    
                    loss = difference_loss_batch / self.gradient_accumulation_steps
            else:
                predictions = self.model(inputs)
                difference_pred = predictions['difference']
                
                # Calculate difference loss only
                difference_loss_batch = self.criterion(difference_pred, difference_targets_converted)
                difference_loss_batch = (difference_loss_batch * train_mask).mean()
                
                loss = difference_loss_batch / self.gradient_accumulation_steps
            
            # Backward pass with gradient accumulation
            if self.mixed_precision:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()
            
            # Update weights after accumulation
            if (batch_idx + 1) % self.gradient_accumulation_steps == 0:
                if self.mixed_precision:
                    self.scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                    self.scaler.step(optimizer)
                    self.scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                    optimizer.step()
                
                optimizer.zero_grad(set_to_none=True)  # More memory efficient
            
            # Calculate accuracy
            with torch.no_grad():
                difference_pred_class = torch.argmax(difference_pred, dim=1)
                difference_pred_original = (difference_pred_class - 1).float()  # Convert back to {-1, 0, 1}
                correct = (difference_pred_original == difference_targets).float()
                accuracy = (correct * train_mask).sum() / train_mask.sum()
            
            # Update metrics
            total_loss += loss.item() * self.gradient_accumulation_steps
            difference_loss += difference_loss_batch.item()
            difference_accuracy += accuracy.item()
            num_batches += 1
            
            # Update progress bar
            pbar.set_postfix({
                'loss': total_loss/num_batches,
                'diff_loss': difference_loss/num_batches,
                'diff_acc': difference_accuracy/num_batches
            })
            
            # Log to tensorboard and wandb
            if self.global_step % 10 == 0:
                self.writer.add_scalar('train/difference_loss', difference_loss_batch.item(), self.global_step)
                self.writer.add_scalar('train/difference_accuracy', accuracy.item(), self.global_step)
                
                if self.use_wandb:
                    wandb_log = {
                        'train/difference_loss': difference_loss_batch.item(),
                        'train/difference_accuracy': accuracy.item(),
                        'global_step': self.global_step
                    }
                    
                    # Add memory stats if available
                    if torch.cuda.is_available():
                        wandb_log['system/gpu_memory_allocated'] = torch.cuda.memory_allocated() / 1e9
                        wandb_log['system/gpu_memory_reserved'] = torch.cuda.memory_reserved() / 1e9
                    
                    wandb.log(wandb_log)
            
            # Periodic memory cleanup
            if batch_idx % 50 == 0:
                torch.cuda.empty_cache()
            
            self.global_step += 1
        
        # Return average metrics
        return {
            'total_loss': total_loss/num_batches,
            'difference_loss': difference_loss/num_batches,
            'difference_accuracy': difference_accuracy/num_batches
        }
    
    def validate(self, 
                dataloader,
                epoch: int = 0):
        """Validate with memory optimization."""
        
        self.model.eval()
        total_loss = 0
        difference_loss = 0
        difference_accuracy = 0
        num_batches = 0
        
        torch.cuda.empty_cache()
        
        with torch.no_grad():
            for batch in tqdm(dataloader, desc=f'Validation [Difference]'):
                # Move to device
                inputs = batch['inputs'].to(self.device, non_blocking=True)
                difference_targets = batch['targets']['difference'].to(self.device, non_blocking=True)
                hole_mask = batch['hole_mask'].to(self.device, non_blocking=True)
                train_mask = batch['train_mask'].to(self.device, non_blocking=True)
                
                # Convert difference targets from {-1, 0, 1} to {0, 1, 2} for CrossEntropy
                difference_targets_converted = (difference_targets + 1).long()
                
                # Forward pass with mixed precision
                if self.mixed_precision:
                    with autocast():
                        predictions = self.model(inputs)
                        difference_pred = predictions['difference']
                        
                        # Calculate difference loss only
                        difference_loss_batch = self.criterion(difference_pred, difference_targets_converted)
                        difference_loss_batch = (difference_loss_batch * train_mask).mean()
                        
                        loss = difference_loss_batch
                else:
                    predictions = self.model(inputs)
                    difference_pred = predictions['difference']
                    
                    # Calculate difference loss only
                    difference_loss_batch = self.criterion(difference_pred, difference_targets_converted)
                    difference_loss_batch = (difference_loss_batch * train_mask).mean()
                    
                    loss = difference_loss_batch
                
                # Calculate accuracy
                difference_pred_class = torch.argmax(difference_pred, dim=1)
                difference_pred_original = (difference_pred_class - 1).float()  # Convert back to {-1, 0, 1}
                correct = (difference_pred_original == difference_targets).float()
                accuracy = (correct * train_mask).sum() / train_mask.sum()
                
                # Update metrics
                total_loss += loss.item()
                difference_loss += difference_loss_batch.item()
                difference_accuracy += accuracy.item()
                num_batches += 1
        
        # Return average metrics
        return {
            'total_loss': total_loss/num_batches,
            'difference_loss': difference_loss/num_batches,
            'difference_accuracy': difference_accuracy/num_batches
        }
    
    def save_checkpoint(self, 
                       optimizer: optim.Optimizer,
                       epoch: int,
                       val_loss: float,
                       is_best: bool = False):
        """Save training checkpoint."""
        
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'val_loss': val_loss,
            'best_val_loss': self.best_val_loss,
            'global_step': self.global_step
        }
        
        # Save latest checkpoint
        latest_path = os.path.join(self.checkpoint_dir, 'difference_latest.pth')
        torch.save(checkpoint, latest_path)
        
        # Save epoch checkpoint
        epoch_path = os.path.join(self.checkpoint_dir, f'difference_epoch_{epoch}.pth')
        torch.save(checkpoint, epoch_path)
        
        # Save best checkpoint
        if is_best:
            best_path = os.path.join(self.checkpoint_dir, 'difference_best.pth')
            torch.save(checkpoint, best_path)
            self.best_val_loss = val_loss
            print(f"✅ New best model saved! Val Loss: {val_loss:.6f}")
        
        print(f"💾 Checkpoint saved: {epoch_path}")
    
    def load_checkpoint(self, 
                       checkpoint_path: str,
                       optimizer: optim.Optimizer):
        """Load training checkpoint."""
        
        if not os.path.exists(checkpoint_path):
            print(f"❌ Checkpoint not found: {checkpoint_path}")
            return 0, float('inf')
        
        print(f"🔄 Loading checkpoint: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.current_epoch = checkpoint['epoch']
        self.global_step = checkpoint['global_step']
        self.best_val_loss = checkpoint['best_val_loss']
        
        print(f"✅ Checkpoint loaded from epoch {self.current_epoch}")
        print(f"   Best val loss: {self.best_val_loss:.6f}")
        print(f"   Global step: {self.global_step}")
        
        return self.current_epoch, self.best_val_loss


def create_difference_only_model(base_channels: int = 64, num_downs: int = 3):
    """Create a model with only the Difference head."""
    
    # Import here to avoid circular imports
    from models import UNetWithHeads
    
    model = UNetWithHeads(base_channels=base_channels, num_downs=num_downs)
    
    # Remove factor and confidence heads
    del model.factor_head
    del model.confidence_head
    
    # Modify forward method to only return difference
    def forward_difference_only(self, x):
        # Encoder path
        encoder_features = []
        current = x
        
        for block in self.encoder_blocks:
            current = block(current)
            encoder_features.append(current)
            current = self.pool(current)
        
        # Bottleneck
        current = self.bottleneck(current)
        
        # Decoder path
        for i, (up_conv, block) in enumerate(zip(self.up_convs, self.decoder_blocks)):
            current = up_conv(current)
            
            # Handle size mismatch for odd-sized inputs
            skip_feature = encoder_features[-(i+1)]
            if current.size() != skip_feature.size():
                # Pad current to match skip_feature size
                diff_h = skip_feature.size(2) - current.size(2)
                diff_w = skip_feature.size(3) - current.size(3)
                current = F.pad(current, (0, diff_w, 0, diff_h))
            
            current = torch.cat([current, skip_feature], dim=1)
            current = block(current)
        
        # Difference head only (3-class output)
        difference_logits = self.difference_head(current)
        
        return {'difference': difference_logits}
    
    # Replace the forward method
    model.forward = forward_difference_only.__get__(model, UNetWithHeads)
    
    return model


def main():
    parser = argparse.ArgumentParser(description='Train Difference head only')
    parser.add_argument('--batch-size', type=int, default=4, help='Batch size')
    parser.add_argument('--epochs', type=int, default=20, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--base-channels', type=int, default=64, help='Base channels')
    parser.add_argument('--device', type=str, default='cuda', help='Device to use')
    parser.add_argument('--mixed-precision', action='store_true', help='Use mixed precision')
    parser.add_argument('--gradient-accumulation', type=int, default=1, help='Gradient accumulation steps')
    parser.add_argument('--num-workers', type=int, default=4, help='Number of workers')
    parser.add_argument('--use-wandb', action='store_true', help='Use Weights & Biases')
    parser.add_argument('--wandb-project', type=str, default='liouville-difference-only', help='W&B project name')
    parser.add_argument('--checkpoint-dir', type=str, default='checkpoints', help='Checkpoint directory')
    parser.add_argument('--resume', type=str, default='', help='Resume from checkpoint')
    
    args = parser.parse_args()
    
    # Device setup
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create model (difference head only)
    model = create_difference_only_model(base_channels=args.base_channels)
    model = model.to(device)
    
    # Print model info
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"📊 Model parameters: {total_params:,} total, {trainable_params:,} trainable")
    print(f"💾 Model size: {total_params * 4 / 1e9:.2f} GB (FP32)")
    
    # Create dataloaders
    train_loader, val_loader, test_loader = create_dataloaders(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        stage='difference'  # Only difference stage
    )
    
    # Create trainer
    trainer = DifferenceOnlyTrainer(
        model=model,
        device=device,
        checkpoint_dir=args.checkpoint_dir,
        use_wandb=args.use_wandb,
        wandb_project=args.wandb_project,
        mixed_precision=args.mixed_precision,
        gradient_accumulation_steps=args.gradient_accumulation
    )
    
    # Optimizer and scheduler
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3, verbose=True
    )
    
    # Resume from checkpoint if specified
    start_epoch = 0
    if args.resume:
        start_epoch, _ = trainer.load_checkpoint(args.resume, optimizer)
        start_epoch += 1  # Start from next epoch
    
    # Training loop
    print(f"🚀 Starting training for {args.epochs} epochs...")
    
    for epoch in range(start_epoch, args.epochs):
        print(f"\n{'='*60}")
        print(f"Epoch {epoch+1}/{args.epochs}")
        print(f"{'='*60}")
        
        # Train
        train_metrics = trainer.train_epoch(train_loader, optimizer, epoch)
        
        # Validate
        val_metrics = trainer.validate(val_loader, epoch)
        
        # Learning rate scheduling
        scheduler.step(val_metrics['difference_loss'])
        
        # Print metrics
        print(f"\n📊 Epoch {epoch+1} Results:")
        print(f"   Train - Loss: {train_metrics['difference_loss']:.6f}, Acc: {train_metrics['difference_accuracy']:.4f}")
        print(f"   Val   - Loss: {val_metrics['difference_loss']:.6f}, Acc: {val_metrics['difference_accuracy']:.4f}")
        print(f"   LR: {optimizer.param_groups[0]['lr']:.2e}")
        
        # Save checkpoint
        is_best = val_metrics['difference_loss'] < trainer.best_val_loss
        trainer.save_checkpoint(optimizer, epoch, val_metrics['difference_loss'], is_best)
        
        # Log to tensorboard
        trainer.writer.add_scalar('epoch/train_loss', train_metrics['difference_loss'], epoch)
        trainer.writer.add_scalar('epoch/train_accuracy', train_metrics['difference_accuracy'], epoch)
        trainer.writer.add_scalar('epoch/val_loss', val_metrics['difference_loss'], epoch)
        trainer.writer.add_scalar('epoch/val_accuracy', val_metrics['difference_accuracy'], epoch)
        trainer.writer.add_scalar('epoch/learning_rate', optimizer.param_groups[0]['lr'], epoch)
        
        # Log to wandb
        if args.use_wandb:
            wandb.log({
                'epoch': epoch,
                'train/difference_loss': train_metrics['difference_loss'],
                'train/difference_accuracy': train_metrics['difference_accuracy'],
                'val/difference_loss': val_metrics['difference_loss'],
                'val/difference_accuracy': val_metrics['difference_accuracy'],
                'learning_rate': optimizer.param_groups[0]['lr']
            })
    
    print(f"\n🎉 Training completed!")
    print(f"📁 Checkpoints saved in: {args.checkpoint_dir}")
    
    # Close tensorboard writer
    trainer.writer.close()


if __name__ == '__main__':
    main()

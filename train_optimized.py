"""
Optimized training script with memory-efficient techniques for Liouville function prediction.
"""

import torch
import torch.nn as nn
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

from models import create_model, MultiHeadLoss
from dataset import create_dataloaders

# Try to import wandb
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False


class OptimizedTrainer:
    """Memory-optimized trainer with mixed precision and gradient accumulation."""
    
    def __init__(self, 
                 model: nn.Module,
                 device: torch.device,
                 checkpoint_dir: str = 'checkpoints',
                 log_dir: str = 'logs',
                 use_wandb: bool = False,
                 wandb_project: str = 'liouville-prediction',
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
            wandb.init(
                project=wandb_project,
                config=wandb_config,
                name=f"optimized_run_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                tags=['liouville', 'ulam-spiral', 'unet', 'optimized']
            )
            # Log model architecture
            wandb.watch(model, log='all', log_freq=100)
            print("✓ W&B logging enabled")
        
        # Mixed precision scaler
        self.scaler = GradScaler() if mixed_precision else None
        
        # Loss function
        self.criterion = MultiHeadLoss(focal_gamma=2.0)
        
        # Training state
        self.current_epoch = 0
        self.global_step = 0
        self.best_val_loss = float('inf')
        
        print(f"Optimizer settings:")
        print(f"  Mixed Precision: {mixed_precision}")
        print(f"  Gradient Accumulation Steps: {gradient_accumulation_steps}")
        
    def train_epoch(self, 
                   dataloader,
                   optimizer,
                   stage: str = 'factor',
                   epoch: int = 0):
        """Train for one epoch with memory optimization."""
        
        self.model.train()
        losses = {'total': 0, 'factor': 0, 'difference': 0, 'confidence': 0}
        num_batches = 0
        
        # Clear cache before starting
        torch.cuda.empty_cache()
        gc.collect()
        
        pbar = tqdm(dataloader, desc=f'Epoch {epoch} [{stage}]')
        
        for batch_idx, batch in enumerate(pbar):
            # Move to device
            inputs = batch['inputs'].to(self.device, non_blocking=True)
            targets = {k: v.to(self.device, non_blocking=True) for k, v in batch['targets'].items()}
            hole_mask = batch['hole_mask'].to(self.device, non_blocking=True)
            train_mask = batch['train_mask'].to(self.device, non_blocking=True)
            
            # Mixed precision forward pass
            if self.mixed_precision:
                with autocast():
                    predictions = self.model(inputs)
                    loss_dict = self.criterion(predictions, targets, hole_mask, train_mask, stage)
                    loss = loss_dict['total'] / self.gradient_accumulation_steps
            else:
                predictions = self.model(inputs)
                loss_dict = self.criterion(predictions, targets, hole_mask, train_mask, stage)
                loss = loss_dict['total'] / self.gradient_accumulation_steps
            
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
            
            # Update metrics
            for key in losses:
                if key in loss_dict:
                    losses[key] += loss_dict[key].item()
            num_batches += 1
            
            # Update progress bar
            pbar.set_postfix({k: v/num_batches for k, v in losses.items() if v > 0})
            
            # Log to tensorboard and wandb
            if self.global_step % 10 == 0:
                for key, value in loss_dict.items():
                    self.writer.add_scalar(f'train/{stage}/{key}', value.item(), self.global_step)
                
                if self.use_wandb:
                    wandb_log = {f'train/{stage}/{key}': value.item() 
                                 for key, value in loss_dict.items()}
                    wandb_log['global_step'] = self.global_step
                    
                    # Add memory stats if available
                    if torch.cuda.is_available():
                        wandb_log['system/gpu_memory_allocated'] = torch.cuda.memory_allocated() / 1e9
                        wandb_log['system/gpu_memory_reserved'] = torch.cuda.memory_reserved() / 1e9
                    
                    wandb.log(wandb_log)
            
            # Periodic memory cleanup
            if batch_idx % 50 == 0:
                torch.cuda.empty_cache()
            
            self.global_step += 1
            
        # Return average losses
        return {k: v/num_batches for k, v in losses.items()}
    
    def validate(self, 
                dataloader,
                stage: str = 'factor',
                epoch: int = 0):
        """Validate with memory optimization."""
        
        self.model.eval()
        losses = {'total': 0, 'factor': 0, 'difference': 0, 'confidence': 0}
        accuracies = {'factor': 0, 'difference': 0, 'liouville': 0}
        num_batches = 0
        
        torch.cuda.empty_cache()
        
        with torch.no_grad():
            for batch in tqdm(dataloader, desc=f'Validation [{stage}]'):
                # Move to device
                inputs = batch['inputs'].to(self.device, non_blocking=True)
                targets = {k: v.to(self.device, non_blocking=True) for k, v in batch['targets'].items()}
                hole_mask = batch['hole_mask'].to(self.device, non_blocking=True)
                train_mask = batch['train_mask'].to(self.device, non_blocking=True)
                
                # Forward pass with mixed precision
                if self.mixed_precision:
                    with autocast():
                        predictions = self.model(inputs)
                        loss_dict = self.criterion(predictions, targets, hole_mask, train_mask, stage)
                else:
                    predictions = self.model(inputs)
                    loss_dict = self.criterion(predictions, targets, hole_mask, train_mask, stage)
                
                # Update losses
                for key in losses:
                    if key in loss_dict:
                        losses[key] += loss_dict[key].item()
                        
                # Compute accuracies
                mask = hole_mask * train_mask
                if mask.sum() > 0:
                    factor_pred = (torch.sigmoid(predictions['factor']) > 0.5).float()
                    factor_acc = ((factor_pred == targets['factor']) * mask).sum() / mask.sum()
                    accuracies['factor'] += factor_acc.item()
                    
                num_batches += 1
                
        # Average metrics
        losses = {k: v/num_batches for k, v in losses.items()}
        accuracies = {k: v/num_batches for k, v in accuracies.items() if v > 0}
        
        # Log to tensorboard and wandb
        for key, value in losses.items():
            self.writer.add_scalar(f'val/{stage}/loss_{key}', value, epoch)
        for key, value in accuracies.items():
            self.writer.add_scalar(f'val/{stage}/acc_{key}', value, epoch)
        
        if self.use_wandb:
            wandb_log = {f'val/{stage}/loss_{key}': value for key, value in losses.items()}
            wandb_log.update({f'val/{stage}/acc_{key}': value for key, value in accuracies.items()})
            wandb_log['epoch'] = epoch
            wandb.log(wandb_log)
        
        return losses, accuracies
    
    def save_checkpoint(self, stage: str, epoch: int, optimizer: optim.Optimizer):
        """Save model checkpoint."""
        checkpoint = {
            'epoch': epoch,
            'stage': stage,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'best_val_loss': self.best_val_loss,
            'global_step': self.global_step
        }
        
        if self.mixed_precision and self.scaler is not None:
            checkpoint['scaler_state_dict'] = self.scaler.state_dict()
        
        path = os.path.join(self.checkpoint_dir, f'{stage}_epoch_{epoch}.pth')
        torch.save(checkpoint, path)
        print(f"  ✓ Saved checkpoint: {path}")
        return path


def main():
    parser = argparse.ArgumentParser(description='Optimized training for Liouville prediction')
    parser.add_argument('--batch-size', type=int, default=4, help='Batch size per GPU')
    parser.add_argument('--epochs-stage1', type=int, default=20, help='Epochs for stage 1')
    parser.add_argument('--epochs-stage2', type=int, default=30, help='Epochs for stage 2')
    parser.add_argument('--lr-stage1', type=float, default=2e-4, help='Learning rate for stage 1')
    parser.add_argument('--lr-stage2', type=float, default=5e-5, help='Learning rate for stage 2')
    parser.add_argument('--base-channels', type=int, default=64, help='Base channels for U-Net')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--mixed-precision', action='store_true', help='Use mixed precision training')
    parser.add_argument('--gradient-accumulation', type=int, default=1, 
                       help='Gradient accumulation steps (simulates larger batch size)')
    parser.add_argument('--num-workers', type=int, default=2, help='Number of data loader workers')
    parser.add_argument('--use-wandb', action='store_true', help='Use Weights & Biases for logging')
    parser.add_argument('--wandb-project', type=str, default='liouville-prediction', 
                       help='W&B project name')
    parser.add_argument('--wandb-entity', type=str, default=None, help='W&B entity (username or team)')
    
    args = parser.parse_args()
    
    # Memory optimization settings
    if torch.cuda.is_available():
        # Enable cuDNN autotuner for better performance
        torch.backends.cudnn.benchmark = True
        
        # Clear cache before starting
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        
        # Set memory fraction if needed
        # torch.cuda.set_per_process_memory_fraction(0.9)  # Use 90% of GPU memory max
    
    device = torch.device(args.device)
    print(f"Using device: {device}")
    
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f"GPU: {props.name}")
        print(f"Memory: {props.total_memory / 1e9:.2f} GB")
    
    # Effective batch size with gradient accumulation
    effective_batch_size = args.batch_size * args.gradient_accumulation
    print(f"Effective batch size: {effective_batch_size} (batch_size={args.batch_size} × accumulation={args.gradient_accumulation})")
    
    # Create model
    model = create_model(
        model_type='unet',
        in_channels=26,
        base_channels=args.base_channels
    ).to(device)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Estimate memory usage
    param_memory = sum(p.numel() * p.element_size() for p in model.parameters()) / 1e9
    print(f"Model size: {param_memory:.2f} GB")
    
    # Create wandb config
    wandb_config = {
        'model_type': 'unet',
        'in_channels': 26,
        'base_channels': args.base_channels,
        'batch_size': args.batch_size,
        'effective_batch_size': effective_batch_size,
        'epochs_stage1': args.epochs_stage1,
        'epochs_stage2': args.epochs_stage2,
        'lr_stage1': args.lr_stage1,
        'lr_stage2': args.lr_stage2,
        'mixed_precision': args.mixed_precision,
        'gradient_accumulation': args.gradient_accumulation,
        'weight_decay': 0.05,
        'device': str(device),
        'model_parameters': sum(p.numel() for p in model.parameters()),
        'model_size_gb': param_memory,
        'spiral_size': 1025,
        'prime_bound': 29
    }
    
    # Create trainer
    trainer = OptimizedTrainer(
        model, 
        device,
        mixed_precision=args.mixed_precision,
        gradient_accumulation_steps=args.gradient_accumulation,
        use_wandb=args.use_wandb,
        wandb_project=args.wandb_project,
        wandb_config=wandb_config
    )
    
    print("\n" + "="*50)
    print("STAGE 1: Pretraining Factor Head")
    print("="*50)
    
    # Create dataloaders with optimized settings
    train_loader, val_loader, test_loader = create_dataloaders(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        stage='factor'
    )
    
    # Optimizer for stage 1
    optimizer = optim.AdamW(
        model.parameters(),
        lr=args.lr_stage1,
        weight_decay=0.05
    )
    
    # Train stage 1
    best_checkpoint_stage1 = None
    for epoch in range(args.epochs_stage1):
        train_losses = trainer.train_epoch(train_loader, optimizer, 'factor', epoch)
        val_losses, val_accs = trainer.validate(val_loader, 'factor', epoch)
        
        print(f"Epoch {epoch}: Train Loss: {train_losses['total']:.4f}, "
              f"Val Loss: {val_losses['total']:.4f}, "
              f"Val Factor Acc: {val_accs.get('factor', 0):.4f}")
        
        # Save checkpoint if best
        if val_losses['total'] < trainer.best_val_loss:
            trainer.best_val_loss = val_losses['total']
            best_checkpoint_stage1 = trainer.save_checkpoint('factor', epoch, optimizer)
            print(f"  ✓ New best model!")
        
        # Memory stats
        if torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated() / 1e9
            reserved = torch.cuda.memory_reserved() / 1e9
            print(f"  GPU Memory: Allocated={allocated:.2f}GB, Reserved={reserved:.2f}GB")
    
    print("\n" + "="*50)
    print("STAGE 2: Fine-tuning Difference + Confidence Heads")
    print("="*50)
    
    # Create dataloaders for stage 2
    train_loader, val_loader, test_loader = create_dataloaders(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        stage='difference',
        mask_config={
            'small_rect': 0.30,
            'medium_rect': 0.20,
            'large_rect': 0.20,
            'strip_h': 0.15,
            'strip_v': 0.15
        }
    )
    
    # Optimizer for stage 2 (lower learning rate)
    optimizer = optim.AdamW(
        model.parameters(),
        lr=args.lr_stage2,
        weight_decay=0.05
    )
    
    # Reset best val loss for stage 2
    trainer.best_val_loss = float('inf')
    best_checkpoint_stage2 = None
    
    # Train stage 2
    for epoch in range(args.epochs_stage2):
        train_losses = trainer.train_epoch(train_loader, optimizer, 'difference', epoch)
        val_losses, val_accs = trainer.validate(val_loader, 'difference', epoch)
        
        print(f"Epoch {epoch}: Train Loss: {train_losses['total']:.4f}, "
              f"Val Loss: {val_losses['total']:.4f}, "
              f"Val Factor Acc: {val_accs.get('factor', 0):.4f}")
        
        # Save checkpoint if best
        if val_losses['total'] < trainer.best_val_loss:
            trainer.best_val_loss = val_losses['total']
            best_checkpoint_stage2 = trainer.save_checkpoint('difference', epoch, optimizer)
            print(f"  ✓ New best model!")
        
        # Memory stats
        if torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated() / 1e9
            reserved = torch.cuda.memory_reserved() / 1e9
            print(f"  GPU Memory: Allocated={allocated:.2f}GB, Reserved={reserved:.2f}GB")
    
    print("\n" + "="*50)
    print("TRAINING COMPLETE!")
    print("="*50)
    
    # Final memory stats
    if torch.cuda.is_available():
        print("\nFinal GPU Memory Stats:")
        print(f"  Peak allocated: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
        print(f"  Peak reserved: {torch.cuda.max_memory_reserved() / 1e9:.2f} GB")
        
        # Log final stats to wandb
        if trainer.use_wandb:
            wandb.run.summary['peak_gpu_memory_gb'] = torch.cuda.max_memory_allocated() / 1e9
            wandb.run.summary['final_val_loss'] = val_losses['total']
            wandb.run.summary['final_val_acc'] = val_accs.get('factor', 0)
    
    # Report saved checkpoints
    print("\nSaved Checkpoints:")
    if best_checkpoint_stage1:
        print(f"  Stage 1 (Factor): {best_checkpoint_stage1}")
    if best_checkpoint_stage2:
        print(f"  Stage 2 (Difference): {best_checkpoint_stage2}")
    
    if not best_checkpoint_stage1 and not best_checkpoint_stage2:
        print("  ⚠️ No checkpoints were saved! Check if validation loss improved.")
    
    # Close wandb
    if trainer.use_wandb:
        wandb.finish()
        print("✓ W&B run completed")


if __name__ == '__main__':
    main() 
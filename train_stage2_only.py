"""
Direct Stage 2 training script for Liouville function prediction.
Skips Stage 1 and trains all heads together from the start.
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


def train_stage2_only(args):
    """Train directly with Stage 2 (all heads together) with full optimizations."""
    
    device = torch.device(args.device)
    print(f"Using device: {device}")
    
    # Memory optimization settings
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f"GPU: {props.name}")
        print(f"Memory: {props.total_memory / 1e9:.2f} GB")
        torch.backends.cudnn.benchmark = True
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    
    # Create directories
    os.makedirs('checkpoints', exist_ok=True)
    os.makedirs('logs', exist_ok=True)
    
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
    
    # Create criterion and optimizer
    criterion = MultiHeadLoss(focal_gamma=2.0)
    optimizer = optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=0.05
    )
    
    # Mixed precision
    scaler = GradScaler() if args.mixed_precision and torch.cuda.is_available() else None
    print(f"Mixed Precision: {args.mixed_precision and torch.cuda.is_available()}")
    print(f"Gradient Accumulation Steps: {args.gradient_accumulation}")
    
    # Create dataloaders for Stage 2 (difference training)
    train_loader, val_loader, test_loader = create_dataloaders(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        stage='difference',  # This is the key - start directly with Stage 2 data
        mask_config={
            'small_rect': 0.30,
            'medium_rect': 0.20,
            'large_rect': 0.20,
            'strip_h': 0.15,
            'strip_v': 0.15
        }
    )
    
    # Create wandb config
    wandb_config = {
        'model_type': 'unet',
        'stage': 'difference_only',
        'in_channels': 26,
        'base_channels': args.base_channels,
        'batch_size': args.batch_size,
        'effective_batch_size': effective_batch_size,
        'lr': args.lr,
        'epochs': args.epochs,
        'mixed_precision': args.mixed_precision and torch.cuda.is_available(),
        'gradient_accumulation': args.gradient_accumulation,
        'weight_decay': 0.05,
        'device': str(device),
        'model_parameters': sum(p.numel() for p in model.parameters()),
        'model_size_gb': param_memory,
        'spiral_size': 1025,
        'prime_bound': 29
    }
    
    # Initialize wandb if requested
    if args.use_wandb and WANDB_AVAILABLE:
        wandb.init(
            project=args.wandb_project,
            name=f"stage2_only_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            config=wandb_config,
            tags=['liouville', 'ulam-spiral', 'unet', 'stage2-only']
        )
        wandb.watch(model, log='all', log_freq=100)
        print("✓ W&B logging enabled")
    
    # Tensorboard writer
    writer = SummaryWriter('logs/stage2_only')
    
    print("\n" + "="*60)
    print("STAGE 2 TRAINING (All Heads Together)")
    print("="*60)
    
    best_val_loss = float('inf')
    global_step = 0
    
    for epoch in range(args.epochs):
        # Training with full optimizations
        model.train()
        train_losses = {'total': 0, 'factor': 0, 'difference': 0, 'confidence': 0}
        num_batches = 0
        
        # Clear cache before starting
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        pbar = tqdm(train_loader, desc=f'Epoch {epoch}')
        
        for batch_idx, batch in enumerate(pbar):
            # Move to device
            inputs = batch['inputs'].to(device, non_blocking=True)
            targets = {k: v.to(device, non_blocking=True) for k, v in batch['targets'].items()}
            hole_mask = batch['hole_mask'].to(device, non_blocking=True)
            train_mask = batch['train_mask'].to(device, non_blocking=True)
            
            # Forward pass with mixed precision
            if scaler is not None:
                with autocast():
                    predictions = model(inputs)
                    loss_dict = criterion(predictions, targets, hole_mask, train_mask, 'difference')
                    loss = loss_dict['total'] / args.gradient_accumulation
            else:
                predictions = model(inputs)
                loss_dict = criterion(predictions, targets, hole_mask, train_mask, 'difference')
                loss = loss_dict['total'] / args.gradient_accumulation
            
            # Backward pass with gradient accumulation
            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            
            # Update weights after accumulation
            if (batch_idx + 1) % args.gradient_accumulation == 0:
                if scaler is not None:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
                
                optimizer.zero_grad(set_to_none=True)  # More memory efficient
            
            # Update metrics
            for key in train_losses:
                if key in loss_dict:
                    train_losses[key] += loss_dict[key].item()
            num_batches += 1
            
            # Update progress bar
            pbar.set_postfix({k: v/num_batches for k, v in train_losses.items() if v > 0})
            
            # Log to tensorboard and wandb
            if global_step % 10 == 0:
                for key, value in loss_dict.items():
                    writer.add_scalar(f'train/{key}', value.item(), global_step)
                
                if args.use_wandb and WANDB_AVAILABLE:
                    wandb_log = {f'train/{key}': value.item() for key, value in loss_dict.items()}
                    wandb_log['global_step'] = global_step
                    
                    # Add memory stats if available
                    if torch.cuda.is_available():
                        wandb_log['system/gpu_memory_allocated'] = torch.cuda.memory_allocated() / 1e9
                        wandb_log['system/gpu_memory_reserved'] = torch.cuda.memory_reserved() / 1e9
                    
                    wandb.log(wandb_log)
            
            # Periodic memory cleanup
            if batch_idx % 50 == 0 and torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            global_step += 1
        
        # Validation with memory optimization
        model.eval()
        val_losses = {'total': 0, 'factor': 0, 'difference': 0, 'confidence': 0}
        val_accuracies = {'factor': 0}
        val_batches = 0
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        with torch.no_grad():
            for batch in tqdm(val_loader, desc='Validation'):
                inputs = batch['inputs'].to(device, non_blocking=True)
                targets = {k: v.to(device, non_blocking=True) for k, v in batch['targets'].items()}
                hole_mask = batch['hole_mask'].to(device, non_blocking=True)
                train_mask = batch['train_mask'].to(device, non_blocking=True)
                
                # Forward pass with mixed precision
                if scaler is not None:
                    with autocast():
                        predictions = model(inputs)
                        loss_dict = criterion(predictions, targets, hole_mask, train_mask, 'difference')
                else:
                    predictions = model(inputs)
                    loss_dict = criterion(predictions, targets, hole_mask, train_mask, 'difference')
                
                # Update losses
                for key in val_losses:
                    if key in loss_dict:
                        val_losses[key] += loss_dict[key].item()
                
                # Compute factor accuracy
                mask = hole_mask * train_mask
                if mask.sum() > 0:
                    factor_pred = (torch.sigmoid(predictions['factor']) > 0.5).float()
                    factor_acc = ((factor_pred == targets['factor']) * mask).sum() / mask.sum()
                    val_accuracies['factor'] += factor_acc.item()
                
                val_batches += 1
        
        # Average metrics
        train_losses = {k: v/num_batches for k, v in train_losses.items()}
        val_losses = {k: v/val_batches for k, v in val_losses.items()}
        val_accuracies = {k: v/val_batches for k, v in val_accuracies.items()}
        
        # Log to tensorboard and wandb
        for key, value in val_losses.items():
            writer.add_scalar(f'val/{key}', value, epoch)
        for key, value in val_accuracies.items():
            writer.add_scalar(f'val/acc_{key}', value, epoch)
        
        if args.use_wandb and WANDB_AVAILABLE:
            wandb_log = {f'val/{key}': value for key, value in val_losses.items()}
            wandb_log.update({f'val/acc_{key}': value for key, value in val_accuracies.items()})
            wandb_log['epoch'] = epoch
            wandb.log(wandb_log)
        
        print(f"Epoch {epoch}:")
        print(f"  Train Loss: {train_losses['total']:.4f}")
        print(f"  Val Loss: {val_losses['total']:.4f}")
        print(f"  Val Factor Acc: {val_accuracies['factor']:.4f}")
        
        # Save checkpoint if best
        if val_losses['total'] < best_val_loss:
            best_val_loss = val_losses['total']
            checkpoint = {
                'epoch': epoch,
                'stage': 'difference',
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_val_loss': best_val_loss,
                'global_step': global_step,
                'val_loss': val_losses['total'],
                'val_acc': val_accuracies['factor']
            }
            
            if scaler is not None:
                checkpoint['scaler_state_dict'] = scaler.state_dict()
            
            path = f'checkpoints/stage2_only_epoch_{epoch}.pth'
            torch.save(checkpoint, path)
            print(f"  ✓ New best model saved: {path}")
        
        # Memory stats
        if torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated() / 1e9
            reserved = torch.cuda.memory_reserved() / 1e9
            print(f"  GPU Memory: Allocated={allocated:.2f}GB, Reserved={reserved:.2f}GB")
    
    print("\n" + "="*60)
    print("TRAINING COMPLETE!")
    print("="*60)
    print(f"Best validation loss: {best_val_loss:.4f}")
    
    # Final memory stats
    if torch.cuda.is_available():
        print("\nFinal GPU Memory Stats:")
        print(f"  Peak allocated: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
        print(f"  Peak reserved: {torch.cuda.max_memory_reserved() / 1e9:.2f} GB")
        
        # Log final stats to wandb
        if args.use_wandb and WANDB_AVAILABLE:
            wandb.run.summary['peak_gpu_memory_gb'] = torch.cuda.max_memory_allocated() / 1e9
            wandb.run.summary['final_val_loss'] = best_val_loss
            wandb.run.summary['final_val_acc'] = val_accuracies['factor']
    
    # Close wandb
    if args.use_wandb and WANDB_AVAILABLE:
        wandb.finish()
        print("✓ W&B run completed")
    
    writer.close()


def main():
    parser = argparse.ArgumentParser(description='Stage 2 only training for Liouville prediction')
    parser.add_argument('--batch-size', type=int, default=4, help='Batch size per GPU')
    parser.add_argument('--epochs', type=int, default=20, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--base-channels', type=int, default=64, help='Base channels for U-Net')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--mixed-precision', action='store_true', help='Use mixed precision training')
    parser.add_argument('--gradient-accumulation', type=int, default=1, 
                       help='Gradient accumulation steps (simulates larger batch size)')
    parser.add_argument('--num-workers', type=int, default=2, help='Number of data loader workers')
    parser.add_argument('--use-wandb', action='store_true', help='Use Weights & Biases for logging')
    parser.add_argument('--wandb-project', type=str, default='liouville-prediction', help='W&B project name')
    
    args = parser.parse_args()
    train_stage2_only(args)


if __name__ == '__main__':
    main()

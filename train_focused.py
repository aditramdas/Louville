"""
Focused training for small rectangle masks - the most promising approach.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler
import argparse
from train_optimized import OptimizedTrainer
from models import create_model
from dataset import create_dataloaders

def main():
    parser = argparse.ArgumentParser(description='Focused training for small rectangles')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to Stage 2 checkpoint')
    parser.add_argument('--epochs', type=int, default=20, help='Additional training epochs')
    parser.add_argument('--lr', type=float, default=1e-5, help='Learning rate (very low for fine-tuning)')
    parser.add_argument('--batch-size', type=int, default=4, help='Batch size')
    parser.add_argument('--use-wandb', action='store_true', help='Use W&B logging')
    
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create model and load checkpoint
    model = create_model('unet', 26, 64).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"✓ Loaded checkpoint from epoch {checkpoint.get('epoch', 'unknown')}")
    
    # Create trainer
    wandb_config = {
        'focused_training': True,
        'mask_strategy': 'small_rectangles_only',
        'base_model': args.checkpoint,
        'lr': args.lr,
        'epochs': args.epochs
    }
    
    trainer = OptimizedTrainer(
        model, 
        device,
        mixed_precision=True,
        gradient_accumulation_steps=1,
        use_wandb=args.use_wandb,
        wandb_project='liouville-focused',
        wandb_config=wandb_config
    )
    
    # Create dataloaders focused on small rectangles
    train_loader, val_loader, test_loader = create_dataloaders(
        batch_size=args.batch_size,
        stage='difference',
        mask_config={
            'small_rect': 0.70,      # Focus heavily on small rectangles
            'medium_rect': 0.20,     # Some medium rectangles
            'strip_h': 0.05,         # Minimal strips
            'strip_v': 0.05          # Minimal strips
        }
    )
    
    # Very low learning rate optimizer for focused fine-tuning
    optimizer = optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=0.01  # Lower weight decay
    )
    
    print("\n" + "="*50)
    print("FOCUSED TRAINING: Small Rectangle Optimization")
    print("="*50)
    
    best_checkpoint = None
    trainer.best_val_loss = float('inf')
    
    for epoch in range(args.epochs):
        train_losses = trainer.train_epoch(train_loader, optimizer, 'difference', epoch)
        val_losses, val_accs = trainer.validate(val_loader, 'difference', epoch)
        
        print(f"Epoch {epoch}: Train Loss: {train_losses['total']:.4f}, "
              f"Val Loss: {val_losses['total']:.4f}, "
              f"Val Factor Acc: {val_accs.get('factor', 0):.4f}")
        
        # Save checkpoint if best
        if val_losses['total'] < trainer.best_val_loss:
            trainer.best_val_loss = val_losses['total']
            best_checkpoint = trainer.save_checkpoint('focused', epoch, optimizer)
            print(f"  ✓ New best focused model!")
    
    print(f"\n✓ Focused training complete!")
    if best_checkpoint:
        print(f"Best checkpoint: {best_checkpoint}")
        print("\nNow evaluate with:")
        print(f"python evaluate_model.py --checkpoint {best_checkpoint} --num-samples 200 --visualize")

if __name__ == '__main__':
    main() 
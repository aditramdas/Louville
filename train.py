"""
Training script for Liouville function prediction.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from tqdm import tqdm
import os
import argparse
from typing import Dict, Optional
import json
from datetime import datetime
import matplotlib.pyplot as plt

from models import create_model, MultiHeadLoss
from dataset import create_dataloaders

# Try to import wandb
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    print("Warning: wandb not installed. Install with 'pip install wandb' for experiment tracking.")


class Trainer:
    """Trainer class for two-stage training."""
    
    def __init__(self, 
                 model: nn.Module,
                 device: torch.device,
                 checkpoint_dir: str = 'checkpoints',
                 log_dir: str = 'logs',
                 use_wandb: bool = False,
                 wandb_project: str = 'liouville-prediction',
                 wandb_config: Optional[Dict] = None):
        
        self.model = model
        self.device = device
        self.checkpoint_dir = checkpoint_dir
        self.log_dir = log_dir
        self.use_wandb = use_wandb and WANDB_AVAILABLE
        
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
                name=f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                tags=['liouville', 'ulam-spiral', 'unet']
            )
            # Log model architecture
            wandb.watch(model, log='all', log_freq=100)
            
        # Loss function
        self.criterion = MultiHeadLoss(focal_gamma=2.0)
        
        # Training state
        self.current_epoch = 0
        self.global_step = 0
        self.best_val_loss = float('inf')
        
    def train_epoch(self, 
                   dataloader,
                   optimizer,
                   stage: str = 'factor',
                   epoch: int = 0):
        """Train for one epoch."""
        
        self.model.train()
        losses = {'total': 0, 'factor': 0, 'difference': 0, 'confidence': 0}
        num_batches = 0
        
        pbar = tqdm(dataloader, desc=f'Epoch {epoch} [{stage}]')
        for batch in pbar:
            # Move to device
            inputs = batch['inputs'].to(self.device)
            targets = {k: v.to(self.device) for k, v in batch['targets'].items()}
            hole_mask = batch['hole_mask'].to(self.device)
            train_mask = batch['train_mask'].to(self.device)
            
            # Forward pass
            predictions = self.model(inputs)
            
            # Compute loss
            loss_dict = self.criterion(predictions, targets, hole_mask, train_mask, stage)
            
            # Backward pass
            optimizer.zero_grad()
            loss_dict['total'].backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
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
                    wandb.log(wandb_log)
                    
            self.global_step += 1
            
        # Return average losses
        return {k: v/num_batches for k, v in losses.items()}
    
    def validate(self, 
                dataloader,
                stage: str = 'factor',
                epoch: int = 0):
        """Validate the model."""
        
        self.model.eval()
        losses = {'total': 0, 'factor': 0, 'difference': 0, 'confidence': 0}
        accuracies = {'factor': 0, 'difference': 0, 'liouville': 0}
        num_batches = 0
        
        with torch.no_grad():
            for batch in tqdm(dataloader, desc=f'Validation [{stage}]'):
                # Move to device
                inputs = batch['inputs'].to(self.device)
                targets = {k: v.to(self.device) for k, v in batch['targets'].items()}
                hole_mask = batch['hole_mask'].to(self.device)
                train_mask = batch['train_mask'].to(self.device)
                
                # Forward pass
                predictions = self.model(inputs)
                
                # Compute loss
                loss_dict = self.criterion(predictions, targets, hole_mask, train_mask, stage)
                
                # Update losses
                for key in losses:
                    if key in loss_dict:
                        losses[key] += loss_dict[key].item()
                        
                # Compute accuracies (only in masked region)
                mask = hole_mask * train_mask
                if mask.sum() > 0:
                    # Factor accuracy
                    factor_pred = (torch.sigmoid(predictions['factor']) > 0.5).float()
                    factor_acc = ((factor_pred == targets['factor']) * mask).sum() / mask.sum()
                    accuracies['factor'] += factor_acc.item()
                    
                    if stage == 'difference' and 'difference_mask' in targets:
                        # Difference accuracy (only where D != 0)
                        diff_mask = mask * targets['difference_mask']
                        if diff_mask.sum() > 0:
                            diff_pred = (torch.sigmoid(predictions['difference']) > 0.5).float()
                            diff_acc = ((diff_pred == targets['difference']) * diff_mask).sum() / diff_mask.sum()
                            accuracies['difference'] += diff_acc.item()
                            
                            # Compute Liouville prediction using confidence gating
                            liouville_pred = self.compute_liouville_prediction(
                                predictions, confidence_threshold=0.5
                            )
                            liouville_acc = ((liouville_pred == targets['liouville']) * mask).sum() / mask.sum()
                            accuracies['liouville'] += liouville_acc.item()
                            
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
            
            # Log sample predictions as images (from last batch)
            if stage == 'difference' and mask.sum() > 0:
                self.log_prediction_images(
                    inputs, predictions, targets, 
                    hole_mask_tensor, stage, epoch
                )
            
            wandb.log(wandb_log)
            
        return losses, accuracies
    
    def log_prediction_images(self, inputs, predictions, targets, 
                              hole_mask, stage, epoch):
        """Log prediction visualizations to wandb."""
        if not self.use_wandb:
            return
            
        # Take first sample from batch
        idx = 0
        
        # Get predictions as probabilities
        factor_prob = torch.sigmoid(predictions['factor'][idx]).cpu().numpy()
        diff_prob = torch.sigmoid(predictions['difference'][idx]).cpu().numpy()
        conf_prob = torch.sigmoid(predictions['confidence'][idx]).cpu().numpy()
        
        # Get ground truth
        factor_gt = targets['factor'][idx].cpu().numpy()
        liouville_gt = targets['liouville'][idx].cpu().numpy()
        mask = hole_mask[idx].cpu().numpy()
        
        # Compute final prediction
        liouville_pred = self.compute_liouville_prediction(
            {k: v[idx:idx+1] for k, v in predictions.items()},
            confidence_threshold=0.5
        )[0].cpu().numpy()
        
        # Create figure with subplots
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        
        # Factor prediction
        axes[0, 0].imshow(factor_prob, cmap='binary', vmin=0, vmax=1)
        axes[0, 0].set_title('Factor Prediction')
        axes[0, 0].axis('off')
        
        # Difference prediction  
        axes[0, 1].imshow(diff_prob, cmap='binary', vmin=0, vmax=1)
        axes[0, 1].set_title('Difference Prediction')
        axes[0, 1].axis('off')
        
        # Confidence map
        axes[0, 2].imshow(conf_prob, cmap='viridis', vmin=0, vmax=1)
        axes[0, 2].set_title('Confidence Map')
        axes[0, 2].axis('off')
        
        # Ground truth Liouville
        axes[1, 0].imshow(liouville_gt, cmap='binary', vmin=0, vmax=1)
        axes[1, 0].set_title('Ground Truth Liouville')
        axes[1, 0].axis('off')
        
        # Final prediction
        axes[1, 1].imshow(liouville_pred, cmap='binary', vmin=0, vmax=1)
        axes[1, 1].set_title('Final Liouville Prediction')
        axes[1, 1].axis('off')
        
        # Error map
        error = np.abs(liouville_pred - liouville_gt) * mask
        axes[1, 2].imshow(error, cmap='hot', vmin=0, vmax=1)
        axes[1, 2].set_title('Prediction Error (in mask)')
        axes[1, 2].axis('off')
        
        # Add mask overlay to all images
        for ax in axes.flat:
            ax.imshow(mask, cmap='Reds', alpha=0.2)
        
        plt.suptitle(f'{stage.capitalize()} Stage - Epoch {epoch}')
        plt.tight_layout()
        
        # Log to wandb
        wandb.log({
            f"predictions/{stage}": wandb.Image(fig, caption=f"Epoch {epoch}")
        })
        
        plt.close(fig)
    
    def compute_liouville_prediction(self, 
                                    predictions: Dict[str, torch.Tensor],
                                    confidence_threshold: float = 0.5) -> torch.Tensor:
        """
        Compute final Liouville prediction using confidence gating.
        
        L = F.clone()
        mask = (C_prob > τ)
        L[mask] = Dlabel[mask]
        """
        # Get probabilities
        factor_prob = torch.sigmoid(predictions['factor'])
        diff_prob = torch.sigmoid(predictions['difference'])
        conf_prob = torch.sigmoid(predictions['confidence'])
        
        # Convert to hard labels
        factor_label = (factor_prob > 0.5).float()
        diff_label = (diff_prob > 0.5).float()
        
        # Confidence gating
        liouville = factor_label.clone()
        conf_mask = conf_prob > confidence_threshold
        liouville[conf_mask] = diff_label[conf_mask]
        
        return liouville
    
    def save_checkpoint(self, stage: str, epoch: int):
        """Save model checkpoint."""
        checkpoint = {
            'epoch': epoch,
            'stage': stage,
            'model_state_dict': self.model.state_dict(),
            'best_val_loss': self.best_val_loss,
            'global_step': self.global_step
        }
        
        path = os.path.join(self.checkpoint_dir, f'{stage}_epoch_{epoch}.pth')
        torch.save(checkpoint, path)
        print(f"Saved checkpoint: {path}")
        
    def load_checkpoint(self, path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.current_epoch = checkpoint['epoch']
        self.best_val_loss = checkpoint.get('best_val_loss', float('inf'))
        self.global_step = checkpoint.get('global_step', 0)
        print(f"Loaded checkpoint from epoch {self.current_epoch}")
        
    def train(self,
             num_epochs_stage1: int = 20,
             num_epochs_stage2: int = 30,
             batch_size: int = 4,
             lr_stage1: float = 2e-4,
             lr_stage2: float = 5e-5,
             weight_decay: float = 0.05):
        """
        Two-stage training procedure.
        
        Stage 1: Pretrain Factor head
        Stage 2: Fine-tune Difference + Confidence heads
        """
        
        print("="*50)
        print("STAGE 1: Pretraining Factor Head")
        print("="*50)
        
        # Create dataloaders for stage 1
        train_loader, val_loader, test_loader = create_dataloaders(
            batch_size=batch_size,
            stage='factor'
        )
        
        # Optimizer for stage 1
        optimizer = optim.AdamW(
            self.model.parameters(),
            lr=lr_stage1,
            weight_decay=weight_decay
        )
        
        # Learning rate scheduler
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=num_epochs_stage1
        )
        
        # Train stage 1
        for epoch in range(num_epochs_stage1):
            # Train
            train_losses = self.train_epoch(train_loader, optimizer, 'factor', epoch)
            
            # Validate
            val_losses, val_accs = self.validate(val_loader, 'factor', epoch)
            
            # Print metrics
            print(f"Epoch {epoch}: Train Loss: {train_losses['total']:.4f}, "
                  f"Val Loss: {val_losses['total']:.4f}, "
                  f"Val Factor Acc: {val_accs.get('factor', 0):.4f}")
            
            # Save best model
            if val_losses['total'] < self.best_val_loss:
                self.best_val_loss = val_losses['total']
                self.save_checkpoint('factor', epoch)
                
            scheduler.step()
            
        print("\n" + "="*50)
        print("STAGE 2: Fine-tuning Difference + Confidence Heads")
        print("="*50)
        
        # Create dataloaders for stage 2
        train_loader, val_loader, test_loader = create_dataloaders(
            batch_size=batch_size,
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
            self.model.parameters(),
            lr=lr_stage2,
            weight_decay=weight_decay
        )
        
        # Learning rate scheduler
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=num_epochs_stage2
        )
        
        # Reset best val loss for stage 2
        self.best_val_loss = float('inf')
        
        # Train stage 2
        for epoch in range(num_epochs_stage2):
            # Train
            train_losses = self.train_epoch(train_loader, optimizer, 'difference', epoch)
            
            # Validate
            val_losses, val_accs = self.validate(val_loader, 'difference', epoch)
            
            # Print metrics
            print(f"Epoch {epoch}: Train Loss: {train_losses['total']:.4f}, "
                  f"Val Loss: {val_losses['total']:.4f}, "
                  f"Val Factor Acc: {val_accs.get('factor', 0):.4f}, "
                  f"Val Diff Acc: {val_accs.get('difference', 0):.4f}, "
                  f"Val Liouville Acc: {val_accs.get('liouville', 0):.4f}")
            
            # Save best model
            if val_losses['total'] < self.best_val_loss:
                self.best_val_loss = val_losses['total']
                self.save_checkpoint('difference', epoch)
                
            scheduler.step()
            
        # Final test evaluation
        print("\n" + "="*50)
        print("FINAL TEST EVALUATION")
        print("="*50)
        
        test_losses, test_accs = self.validate(test_loader, 'difference', -1)
        print(f"Test Loss: {test_losses['total']:.4f}")
        print(f"Test Factor Acc: {test_accs.get('factor', 0):.4f}")
        print(f"Test Difference Acc: {test_accs.get('difference', 0):.4f}")
        print(f"Test Liouville Acc: {test_accs.get('liouville', 0):.4f}")
        
        # Save results
        results = {
            'test_losses': test_losses,
            'test_accuracies': test_accs,
            'timestamp': datetime.now().isoformat()
        }
        
        with open(os.path.join(self.checkpoint_dir, 'test_results.json'), 'w') as f:
            json.dump(results, f, indent=2)
            
        # Log final test results to wandb
        if self.use_wandb:
            wandb.log({
                'test/final_loss': test_losses['total'],
                'test/final_factor_acc': test_accs.get('factor', 0),
                'test/final_difference_acc': test_accs.get('difference', 0),
                'test/final_liouville_acc': test_accs.get('liouville', 0)
            })
            
            # Create summary metrics
            wandb.run.summary['best_val_loss'] = self.best_val_loss
            wandb.run.summary['final_test_accuracy'] = test_accs.get('liouville', 0)
            wandb.run.summary['success'] = test_accs.get('liouville', 0) > 0.50
            
            # Save model to wandb
            model_artifact = wandb.Artifact(
                name=f"liouville-model-{wandb.run.id}",
                type="model",
                description="Trained Liouville prediction model"
            )
            model_artifact.add_file(
                os.path.join(self.checkpoint_dir, f'difference_epoch_{self.current_epoch}.pth')
            )
            wandb.log_artifact(model_artifact)
            
            wandb.finish()
            
        self.writer.close()
        
        return test_accs.get('liouville', 0)


def main():
    parser = argparse.ArgumentParser(description='Train Liouville prediction model')
    parser.add_argument('--batch-size', type=int, default=4, help='Batch size')
    parser.add_argument('--epochs-stage1', type=int, default=20, help='Epochs for stage 1')
    parser.add_argument('--epochs-stage2', type=int, default=30, help='Epochs for stage 2')
    parser.add_argument('--lr-stage1', type=float, default=2e-4, help='Learning rate for stage 1')
    parser.add_argument('--lr-stage2', type=float, default=5e-5, help='Learning rate for stage 2')
    parser.add_argument('--base-channels', type=int, default=64, help='Base channels for U-Net')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--checkpoint', type=str, default=None, help='Path to checkpoint to resume from')
    parser.add_argument('--use-wandb', action='store_true', help='Use Weights & Biases for logging')
    parser.add_argument('--wandb-project', type=str, default='liouville-prediction', 
                       help='W&B project name')
    parser.add_argument('--wandb-entity', type=str, default=None, help='W&B entity (username or team)')
    
    args = parser.parse_args()
    
    # Set device
    device = torch.device(args.device)
    print(f"Using device: {device}")
    
    # Create model
    model = create_model(
        model_type='unet',
        in_channels=26,  # 1 image + 1 mask + 6 geometric + 18 modular
        base_channels=args.base_channels
    ).to(device)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Create wandb config
    wandb_config = {
        'model_type': 'unet',
        'in_channels': 26,
        'base_channels': args.base_channels,
        'batch_size': args.batch_size,
        'epochs_stage1': args.epochs_stage1,
        'epochs_stage2': args.epochs_stage2,
        'lr_stage1': args.lr_stage1,
        'lr_stage2': args.lr_stage2,
        'weight_decay': 0.05,
        'focal_gamma': 2.0,
        'device': str(device),
        'model_parameters': sum(p.numel() for p in model.parameters()),
        'spiral_size': 1025,
        'prime_bound': 29
    }
    
    # Create trainer
    trainer = Trainer(
        model, 
        device,
        use_wandb=args.use_wandb,
        wandb_project=args.wandb_project,
        wandb_config=wandb_config
    )
    
    # Load checkpoint if provided
    if args.checkpoint:
        trainer.load_checkpoint(args.checkpoint)
        
    # Train
    final_accuracy = trainer.train(
        num_epochs_stage1=args.epochs_stage1,
        num_epochs_stage2=args.epochs_stage2,
        batch_size=args.batch_size,
        lr_stage1=args.lr_stage1,
        lr_stage2=args.lr_stage2
    )
    
    print(f"\nFinal Liouville Accuracy: {final_accuracy:.4f}")
    
    if final_accuracy > 0.50:
        print("✓ Successfully achieved >50% accuracy on Liouville prediction!")
    else:
        print("✗ Did not achieve >50% accuracy. Consider adjusting hyperparameters.")


if __name__ == '__main__':
    main() 
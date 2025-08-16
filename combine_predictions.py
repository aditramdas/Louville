"""
Script to combine predictions from separate Factor and Difference models.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import argparse
import os
from tqdm import tqdm
import matplotlib.pyplot as plt
from typing import Dict, Tuple, Optional

from models import create_model
from dataset import create_dataloaders
from inference import predict_masked_region


class CombinedPredictor:
    """Combines predictions from separate Factor and Difference models."""
    
    def __init__(self, 
                 factor_model_path: str,
                 difference_model_path: str,
                 device: torch.device):
        
        self.device = device
        
        # Load Factor model
        print(f"🔄 Loading Factor model from: {factor_model_path}")
        self.factor_model = self._load_factor_model(factor_model_path)
        self.factor_model.eval()
        
        # Load Difference model
        print(f"🔄 Loading Difference model from: {difference_model_path}")
        self.difference_model = self._load_difference_model(difference_model_path)
        self.difference_model.eval()
        
        print("✅ Both models loaded successfully!")
    
    def _load_factor_model(self, checkpoint_path: str) -> nn.Module:
        """Load a model with only the Factor head."""
        from models import UNetWithHeads
        
        # Create base model
        model = UNetWithHeads(base_channels=64, num_downs=3)
        
        # Load checkpoint
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        model.load_state_dict(checkpoint['model_state_dict'])
        
        # Remove difference and confidence heads
        del model.difference_head
        del model.confidence_head
        
        # Modify forward method to only return factor
        def forward_factor_only(self, x):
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
            
            # Factor head only
            factor_logits = self.factor_head(current)
            
            return {'factor': factor_logits.squeeze(1)}
        
        # Replace the forward method
        model.forward = forward_factor_only.__get__(model, UNetWithHeads)
        
        return model.to(self.device)
    
    def _load_difference_model(self, checkpoint_path: str) -> nn.Module:
        """Load a model with only the Difference head."""
        from models import UNetWithHeads
        
        # Create base model
        model = UNetWithHeads(base_channels=64, num_downs=3)
        
        # Load checkpoint
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        model.load_state_dict(checkpoint['model_state_dict'])
        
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
        
        return model.to(self.device)
    
    def predict_combined(self, 
                        inputs: torch.Tensor,
                        hole_mask: torch.Tensor,
                        train_mask: torch.Tensor) -> Dict[str, np.ndarray]:
        """Get combined predictions from both models."""
        
        with torch.no_grad():
            # Get Factor prediction
            factor_predictions = self.factor_model(inputs)
            factor_pred = factor_predictions['factor']
            factor_pred_binary = (torch.sigmoid(factor_pred) > 0.5).float()
            
            # Get Difference prediction
            difference_predictions = self.difference_model(inputs)
            difference_pred = difference_predictions['difference']
            
            # Convert difference to {-1, 0, 1}
            difference_softmax = torch.softmax(difference_pred, dim=1)
            difference_class = torch.argmax(difference_softmax, dim=1)
            difference_pred_values = (difference_class - 1).float()
            
            # Combine: Liouville = Factor + Difference
            # Note: Factor is {0, 1}, Difference is {-1, 0, 1}
            # So we need to convert Factor to {-1, 1} first
            factor_pred_liouville = 2 * factor_pred_binary - 1  # Convert {0,1} to {-1,1}
            
            # Final Liouville prediction
            liouville_pred = factor_pred_liouville + difference_pred_values
            
            # Convert back to {0, 1} for comparison with ground truth
            liouville_pred_binary = (liouville_pred > 0).float()
            
            return {
                'factor_pred': factor_pred_binary.cpu().numpy(),
                'difference_pred': difference_pred_values.cpu().numpy(),
                'liouville_pred': liouville_pred_binary.cpu().numpy(),
                'factor_raw': factor_pred.cpu().numpy(),
                'difference_raw': difference_pred.cpu().numpy()
            }
    
    def evaluate_combined(self, 
                         dataloader,
                         num_samples: int = 100) -> Dict[str, float]:
        """Evaluate the combined model performance."""
        
        print(f"🔍 Evaluating combined model on {num_samples} samples...")
        
        total_accuracy = 0
        factor_accuracy = 0
        difference_accuracy = 0
        liouville_accuracy = 0
        
        sample_count = 0
        
        for batch_idx, batch in enumerate(tqdm(dataloader, desc="Evaluating")):
            if sample_count >= num_samples:
                break
            
            # Move to device
            inputs = batch['inputs'].to(self.device, non_blocking=True)
            targets = {k: v.to(self.device, non_blocking=True) for k, v in batch['targets'].items()}
            hole_mask = batch['hole_mask'].to(self.device, non_blocking=True)
            train_mask = batch['train_mask'].to(self.device, non_blocking=True)
            
            # Get predictions
            predictions = self.predict_combined(inputs, hole_mask, train_mask)
            
            # Calculate accuracies
            factor_targets = targets['factor'].cpu().numpy()
            difference_targets = targets['difference'].cpu().numpy()
            liouville_targets = targets['liouville'].cpu().numpy()
            
            # Convert targets to match prediction format
            factor_targets_binary = factor_targets
            difference_targets_binary = (difference_targets + 1) / 2  # Convert {-1,0,1} to {0,0.5,1}
            liouville_targets_binary = (liouville_targets + 1) / 2  # Convert {-1,1} to {0,1}
            
            # Calculate accuracies
            factor_correct = (predictions['factor_pred'] == factor_targets_binary).astype(float)
            factor_acc = (factor_correct * train_mask.cpu().numpy()).sum() / train_mask.cpu().numpy().sum()
            
            difference_correct = (predictions['difference_pred'] == difference_targets).astype(float)
            difference_acc = (difference_correct * train_mask.cpu().numpy()).sum() / train_mask.cpu().numpy().sum()
            
            liouville_correct = (predictions['liouville_pred'] == liouville_targets_binary).astype(float)
            liouville_acc = (liouville_correct * train_mask.cpu().numpy()).sum() / train_mask.cpu().numpy().sum()
            
            # Accumulate
            factor_accuracy += factor_acc
            difference_accuracy += difference_acc
            liouville_accuracy += liouville_acc
            total_accuracy += (factor_acc + difference_acc + liouville_acc) / 3
            
            sample_count += 1
        
        # Return average accuracies
        return {
            'total_accuracy': total_accuracy / sample_count,
            'factor_accuracy': factor_accuracy / sample_count,
            'difference_accuracy': difference_accuracy / sample_count,
            'liouville_accuracy': liouville_accuracy / sample_count
        }
    
    def visualize_predictions(self, 
                            dataloader,
                            save_dir: str = 'combined_predictions'):
        """Visualize predictions from both models."""
        
        os.makedirs(save_dir, exist_ok=True)
        
        print(f"🎨 Generating visualizations in: {save_dir}")
        
        for batch_idx, batch in enumerate(tqdm(dataloader, desc="Visualizing")):
            if batch_idx >= 5:  # Only visualize first 5 samples
                break
            
            # Move to device
            inputs = batch['inputs'].to(self.device, non_blocking=True)
            targets = {k: v.to(self.device, non_blocking=True) for k, v in batch['targets'].items()}
            hole_mask = batch['hole_mask'].to(self.device, non_blocking=True)
            train_mask = batch['train_mask'].to(self.device, non_blocking=True)
            
            # Get predictions
            predictions = self.predict_combined(inputs, hole_mask, train_mask)
            
            # Convert to numpy for visualization
            inputs_np = inputs.cpu().numpy()[0, 0]  # First channel of first sample
            factor_targets = targets['factor'].cpu().numpy()[0]
            difference_targets = targets['difference'].cpu().numpy()[0]
            liouville_targets = targets['liouville'].cpu().numpy()[0]
            hole_mask_np = hole_mask.cpu().numpy()[0]
            
            # Create visualization
            fig, axes = plt.subplots(2, 4, figsize=(20, 10))
            fig.suptitle(f'Combined Model Predictions - Sample {batch_idx + 1}', fontsize=16)
            
            # Row 1: Inputs and Targets
            axes[0, 0].imshow(inputs_np, cmap='gray')
            axes[0, 0].set_title('Input (Masked)')
            axes[0, 0].axis('off')
            
            axes[0, 1].imshow(factor_targets, cmap='gray')
            axes[0, 1].set_title('Factor Ground Truth')
            axes[0, 1].axis('off')
            
            axes[0, 2].imshow(difference_targets, cmap='RdBu', vmin=-1, vmax=1)
            axes[0, 2].set_title('Difference Ground Truth')
            axes[0, 2].axis('off')
            
            axes[0, 3].imshow(liouville_targets, cmap='gray')
            axes[0, 3].set_title('Liouville Ground Truth')
            axes[0, 3].axis('off')
            
            # Row 2: Predictions
            axes[1, 0].imshow(predictions['factor_pred'], cmap='gray')
            axes[1, 0].set_title('Factor Prediction')
            axes[1, 0].axis('off')
            
            axes[1, 1].imshow(predictions['difference_pred'], cmap='RdBu', vmin=-1, vmax=1)
            axes[1, 1].set_title('Difference Prediction')
            axes[1, 1].axis('off')
            
            axes[1, 2].imshow(predictions['liouville_pred'], cmap='gray')
            axes[1, 2].set_title('Liouville Prediction')
            axes[1, 2].axis('off')
            
            axes[1, 3].imshow(hole_mask_np, cmap='gray')
            axes[1, 3].set_title('Mask')
            axes[1, 3].axis('off')
            
            plt.tight_layout()
            plt.savefig(os.path.join(save_dir, f'combined_predictions_sample_{batch_idx + 1}.png'), 
                       dpi=150, bbox_inches='tight')
            plt.close()
        
        print(f"✅ Visualizations saved to: {save_dir}")


def main():
    parser = argparse.ArgumentParser(description='Combine predictions from separate Factor and Difference models')
    parser.add_argument('--factor-checkpoint', type=str, required=True, help='Path to Factor model checkpoint')
    parser.add_argument('--difference-checkpoint', type=str, required=True, help='Path to Difference model checkpoint')
    parser.add_argument('--device', type=str, default='cuda', help='Device to use')
    parser.add_argument('--num-samples', type=int, default=100, help='Number of samples to evaluate')
    parser.add_argument('--visualize', action='store_true', help='Generate visualizations')
    parser.add_argument('--batch-size', type=int, default=4, help='Batch size for evaluation')
    
    args = parser.parse_args()
    
    # Device setup
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Check if checkpoints exist
    if not os.path.exists(args.factor_checkpoint):
        print(f"❌ Factor checkpoint not found: {args.factor_checkpoint}")
        return
    
    if not os.path.exists(args.difference_checkpoint):
        print(f"❌ Difference checkpoint not found: {args.difference_checkpoint}")
        return
    
    # Create combined predictor
    predictor = CombinedPredictor(
        factor_model_path=args.factor_checkpoint,
        difference_model_path=args.difference_checkpoint,
        device=device
    )
    
    # Create dataloader for evaluation
    _, val_loader, _ = create_dataloaders(
        batch_size=args.batch_size,
        num_workers=2,
        stage='factor'  # Use factor stage for evaluation
    )
    
    # Evaluate combined model
    print(f"\n{'='*60}")
    print("COMBINED MODEL EVALUATION")
    print(f"{'='*60}")
    
    results = predictor.evaluate_combined(val_loader, args.num_samples)
    
    print(f"\n📊 Combined Model Results:")
    print(f"   Total Accuracy:     {results['total_accuracy']:.4f} ({results['total_accuracy']*100:.2f}%)")
    print(f"   Factor Accuracy:    {results['factor_accuracy']:.4f} ({results['factor_accuracy']*100:.2f}%)")
    print(f"   Difference Accuracy: {results['difference_accuracy']:.4f} ({results['difference_accuracy']*100:.2f}%)")
    print(f"   Liouville Accuracy: {results['liouville_accuracy']:.4f} ({results['liouville_accuracy']*100:.2f}%)")
    
    # Check if we achieved >50% accuracy
    if results['liouville_accuracy'] > 0.5:
        print(f"\n🎉 SUCCESS! Liouville accuracy >50%: {results['liouville_accuracy']*100:.2f}%")
    else:
        print(f"\n❌ Liouville accuracy still below 50%: {results['liouville_accuracy']*100:.2f}%")
    
    # Generate visualizations if requested
    if args.visualize:
        print(f"\n🎨 Generating visualizations...")
        predictor.visualize_predictions(val_loader)
    
    print(f"\n✅ Evaluation completed!")


if __name__ == '__main__':
    main()

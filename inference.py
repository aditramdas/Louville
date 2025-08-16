"""
Inference and evaluation script for Liouville function prediction.
"""

import torch
import torch.nn as nn
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
from typing import Dict, Tuple, Optional
import argparse
import json
import os

from models import create_model
from ulam_spiral import UlamSpiral
from dataset import MaskGenerator


class LiouvilleInference:
    """Class for inference and evaluation of Liouville predictions."""
    
    def __init__(self, 
                 model: nn.Module,
                 device: torch.device,
                 spiral_size: int = 1025,
                 prime_bound: int = 29):
        
        self.model = model
        self.device = device
        self.spiral_size = spiral_size
        self.prime_bound = prime_bound
        
        # Initialize spiral
        self.spiral = UlamSpiral(spiral_size)
        self.mask_gen = MaskGenerator(spiral_size)
        
        # Precompute data
        self.factor_ulam = self.spiral.generate_factor_ulam(prime_bound)
        self.liouville_ulam = self.spiral.generate_liouville_ulam()
        self.difference = self.spiral.generate_difference(prime_bound)
        
        # Get features
        self.features = self.spiral.get_all_features()
        
    def predict_masked_region(self,
                             mask: np.ndarray,
                             confidence_threshold: float = 0.5,
                             use_difference: bool = True) -> Dict[str, np.ndarray]:
        """
        Predict Liouville values in masked region.
        
        Args:
            mask: Boolean mask indicating region to predict
            confidence_threshold: Threshold for confidence gating
            use_difference: Whether to use difference head (stage 2)
            
        Returns:
            Dictionary with predictions and probabilities
        """
        self.model.eval()
        
        with torch.no_grad():
            # Prepare inputs
            if use_difference:
                # Use difference representation
                diff_normalized = (self.difference + 1) / 2.0
                image = torch.tensor(diff_normalized, dtype=torch.float32).unsqueeze(0)
            else:
                # Use factor representation
                image = torch.tensor(self.factor_ulam, dtype=torch.float32).unsqueeze(0)
                
            # Mask the image
            mask_tensor = torch.tensor(mask, dtype=torch.float32)
            masked_image = image * (1 - mask_tensor.unsqueeze(0))
            
            # Stack inputs
            inputs = torch.cat([
                masked_image,
                mask_tensor.unsqueeze(0),
                self.features
            ], dim=0).unsqueeze(0).to(self.device)
            
            # Forward pass
            predictions = self.model(inputs)
            
            # Get probabilities
            factor_prob = torch.sigmoid(predictions['factor']).squeeze().cpu().numpy()
            conf_prob = torch.sigmoid(predictions['confidence']).squeeze().cpu().numpy()
            
            # Convert 3-class difference output to {-1, 0, 1} values
            diff_softmax = torch.softmax(predictions['difference'], dim=1)
            diff_class = torch.argmax(diff_softmax, dim=1)  # {0, 1, 2}
            diff_pred = (diff_class - 1).float()  # {0, 1, 2} → {-1, 0, 1}
            diff_pred = diff_pred.squeeze().cpu().numpy()
            
            # Compute final Liouville prediction with confidence gating
            factor_pred = (factor_prob > 0.5).astype(float)
            
            # Apply difference to factor prediction: L = F + D (clamped to [0,1])
            liouville_pred = factor_pred.copy()
            conf_mask = conf_prob > confidence_threshold
            liouville_pred[conf_mask] = np.clip(factor_pred[conf_mask] + diff_pred[conf_mask], 0, 1)
            
        return {
            'liouville_pred': liouville_pred,
            'factor_prob': factor_prob,
            'diff_pred': diff_pred,  # Now contains {-1, 0, 1} values
            'conf_prob': conf_prob,
            'factor_pred': factor_pred
        }
    
    def evaluate_accuracy(self,
                         num_samples: int = 100,
                         mask_type: str = 'mixed',
                         ring: Tuple[float, float] = (0.85, 1.0),
                         confidence_threshold: float = 0.5) -> Dict[str, float]:
        """
        Evaluate model accuracy on multiple masked samples.
        
        Args:
            num_samples: Number of samples to evaluate
            mask_type: Type of mask to use
            ring: Ring region to evaluate (inner_ratio, outer_ratio)
            confidence_threshold: Threshold for confidence gating
            
        Returns:
            Dictionary with accuracy metrics and confidence intervals
        """
        accuracies = []
        factor_accuracies = []
        diff_accuracies = []
        total_pixels = 0
        correct_pixels = 0
        
        # Get ring mask
        ring_mask = self.spiral.get_ring_mask(*ring)
        
        for i in range(num_samples):
            # Generate mask based on type
            if mask_type == 'strip':
                hole_mask = self.mask_gen.generate_strip_mask('horizontal', 3)
            elif mask_type == 'small_rect':
                hole_mask = self.mask_gen.generate_rectangular_mask(20, 100)
            elif mask_type == 'large_rect':
                hole_mask = self.mask_gen.generate_rectangular_mask(200, 400)
            else:  # mixed
                mask_config = {
                    'small_rect': 0.30,
                    'medium_rect': 0.20,
                    'large_rect': 0.20,
                    'strip_h': 0.15,
                    'strip_v': 0.15
                }
                hole_mask = self.mask_gen.generate_mixed_mask(mask_config)
                
            # Only evaluate in ring region
            eval_mask = hole_mask & ring_mask
            
            if eval_mask.sum() == 0:
                continue
                
            # Get predictions
            results = self.predict_masked_region(hole_mask, confidence_threshold)
            
            # Compute accuracy
            liouville_pred = results['liouville_pred']
            liouville_gt = self.liouville_ulam
            
            correct = (liouville_pred == liouville_gt) * eval_mask
            accuracy = correct.sum() / eval_mask.sum()
            accuracies.append(accuracy)
            
            # Track overall statistics
            total_pixels += eval_mask.sum()
            correct_pixels += correct.sum()
            
            # Factor accuracy
            factor_pred = results['factor_pred']
            factor_gt = self.factor_ulam
            factor_acc = ((factor_pred == factor_gt) * eval_mask).sum() / eval_mask.sum()
            factor_accuracies.append(factor_acc)
            
            # Difference accuracy (where D != 0)
            diff_mask = eval_mask & (self.difference != 0)
            if diff_mask.sum() > 0:
                diff_pred = results['diff_pred']
                diff_gt = (self.difference == 1).astype(float)
                diff_acc = ((diff_pred == diff_gt) * diff_mask).sum() / diff_mask.sum()
                diff_accuracies.append(diff_acc)
                
        # Compute statistics
        mean_acc = np.mean(accuracies)
        std_acc = np.std(accuracies)
        
        # Wilson confidence interval (99%)
        overall_acc = correct_pixels / total_pixels if total_pixels > 0 else 0
        ci_lower, ci_upper = self.wilson_confidence_interval(
            correct_pixels, total_pixels, confidence=0.99
        )
        
        return {
            'mean_accuracy': mean_acc,
            'std_accuracy': std_acc,
            'overall_accuracy': overall_acc,
            'ci_lower': ci_lower,
            'ci_upper': ci_upper,
            'total_pixels': total_pixels,
            'correct_pixels': correct_pixels,
            'factor_accuracy': np.mean(factor_accuracies) if factor_accuracies else 0,
            'difference_accuracy': np.mean(diff_accuracies) if diff_accuracies else 0,
            'num_samples': len(accuracies)
        }
    
    def wilson_confidence_interval(self, 
                                  successes: int,
                                  trials: int,
                                  confidence: float = 0.99) -> Tuple[float, float]:
        """
        Compute Wilson confidence interval for binomial proportion.
        
        Args:
            successes: Number of successful predictions
            trials: Total number of predictions
            confidence: Confidence level (e.g., 0.99 for 99%)
            
        Returns:
            (lower_bound, upper_bound) of confidence interval
        """
        if trials == 0:
            return 0.0, 0.0
            
        p_hat = successes / trials
        z = stats.norm.ppf((1 + confidence) / 2)
        
        denominator = 1 + z**2 / trials
        center = (p_hat + z**2 / (2 * trials)) / denominator
        margin = z * np.sqrt(p_hat * (1 - p_hat) / trials + z**2 / (4 * trials**2)) / denominator
        
        return max(0, center - margin), min(1, center + margin)
    
    def visualize_predictions(self,
                            mask_type: str = 'strip',
                            save_path: Optional[str] = None):
        """Visualize predictions on a sample mask."""
        
        # Generate mask
        if mask_type == 'strip':
            hole_mask = self.mask_gen.generate_strip_mask('horizontal', 3)
        elif mask_type == 'small_rect':
            hole_mask = self.mask_gen.generate_rectangular_mask(50, 150)
        else:
            hole_mask = self.mask_gen.generate_rectangular_mask(200, 300)
            
        # Get predictions
        results = self.predict_masked_region(hole_mask)
        
        # Create visualization
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        
        # Original Liouville
        axes[0, 0].imshow(self.liouville_ulam, cmap='binary', interpolation='nearest')
        axes[0, 0].imshow(hole_mask, cmap='Reds', alpha=0.3, interpolation='nearest')
        axes[0, 0].set_title('Ground Truth Liouville')
        axes[0, 0].axis('off')
        
        # Factor prediction
        axes[0, 1].imshow(results['factor_pred'], cmap='binary', interpolation='nearest')
        axes[0, 1].imshow(hole_mask, cmap='Reds', alpha=0.3, interpolation='nearest')
        axes[0, 1].set_title('Factor Prediction')
        axes[0, 1].axis('off')
        
        # Difference prediction
        axes[0, 2].imshow(results['diff_pred'], cmap='binary', interpolation='nearest')
        axes[0, 2].imshow(hole_mask, cmap='Reds', alpha=0.3, interpolation='nearest')
        axes[0, 2].set_title('Difference Prediction')
        axes[0, 2].axis('off')
        
        # Confidence map
        axes[1, 0].imshow(results['conf_prob'], cmap='viridis', interpolation='nearest')
        axes[1, 0].imshow(hole_mask, cmap='Reds', alpha=0.3, interpolation='nearest')
        axes[1, 0].set_title('Confidence Probability')
        axes[1, 0].axis('off')
        
        # Final prediction
        axes[1, 1].imshow(results['liouville_pred'], cmap='binary', interpolation='nearest')
        axes[1, 1].imshow(hole_mask, cmap='Reds', alpha=0.3, interpolation='nearest')
        axes[1, 1].set_title('Final Liouville Prediction')
        axes[1, 1].axis('off')
        
        # Error map
        error = np.abs(results['liouville_pred'] - self.liouville_ulam) * hole_mask
        axes[1, 2].imshow(error, cmap='hot', interpolation='nearest')
        axes[1, 2].set_title('Prediction Error')
        axes[1, 2].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved visualization to {save_path}")
            
        plt.show()
        
        # Compute accuracy in masked region
        correct = (results['liouville_pred'] == self.liouville_ulam) * hole_mask
        accuracy = correct.sum() / hole_mask.sum() if hole_mask.sum() > 0 else 0
        print(f"Accuracy in masked region: {accuracy:.4f}")
        
        return fig


def main():
    parser = argparse.ArgumentParser(description='Inference for Liouville prediction')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--num-samples', type=int, default=100, help='Number of samples for evaluation')
    parser.add_argument('--mask-type', type=str, default='mixed', 
                       choices=['mixed', 'strip', 'small_rect', 'large_rect'])
    parser.add_argument('--confidence-threshold', type=float, default=0.5,
                       help='Confidence threshold for gating')
    parser.add_argument('--visualize', action='store_true', help='Create visualizations')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    
    args = parser.parse_args()
    
    # Set device
    device = torch.device(args.device)
    print(f"Using device: {device}")
    
    # Create model
    model = create_model(
        model_type='unet',
        in_channels=26,
        base_channels=64
    ).to(device)
    
    # Load checkpoint
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"Loaded checkpoint from epoch {checkpoint['epoch']}")
    
    # Create inference object
    inference = LiouvilleInference(model, device)
    
    # Evaluate accuracy
    print("\nEvaluating model accuracy...")
    metrics = inference.evaluate_accuracy(
        num_samples=args.num_samples,
        mask_type=args.mask_type,
        confidence_threshold=args.confidence_threshold
    )
    
    print("\n" + "="*50)
    print("EVALUATION RESULTS")
    print("="*50)
    print(f"Number of samples: {metrics['num_samples']}")
    print(f"Total pixels evaluated: {metrics['total_pixels']:,}")
    print(f"Correct pixels: {metrics['correct_pixels']:,}")
    print(f"Overall accuracy: {metrics['overall_accuracy']:.4f}")
    print(f"Mean accuracy: {metrics['mean_accuracy']:.4f} ± {metrics['std_accuracy']:.4f}")
    print(f"Factor accuracy: {metrics['factor_accuracy']:.4f}")
    print(f"Difference accuracy: {metrics['difference_accuracy']:.4f}")
    print(f"99% Wilson CI: [{metrics['ci_lower']:.4f}, {metrics['ci_upper']:.4f}]")
    
    # Check if we achieved >50% accuracy
    if metrics['ci_lower'] > 0.50:
        print("\n✓ SUCCESS: Lower bound of 99% CI > 50%")
        print("  The model achieves statistically significant better-than-random performance!")
    elif metrics['overall_accuracy'] > 0.50:
        print("\n⚠ PARTIAL SUCCESS: Mean accuracy > 50% but CI includes 50%")
        print("  More samples needed for statistical significance.")
    else:
        print("\n✗ FAILURE: Accuracy ≤ 50%")
        print("  Consider adjusting hyperparameters or model architecture.")
        
    # Save results
    results_path = args.checkpoint.replace('.pth', '_eval_results.json')
    with open(results_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"\nSaved evaluation results to {results_path}")
    
    # Create visualizations
    if args.visualize:
        print("\nCreating visualizations...")
        for mask_type in ['strip', 'small_rect', 'large_rect']:
            save_path = args.checkpoint.replace('.pth', f'_viz_{mask_type}.png')
            inference.visualize_predictions(mask_type, save_path)


if __name__ == '__main__':
    main() 
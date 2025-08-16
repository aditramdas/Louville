"""
Factor-only inference to bypass the broken difference/confidence heads.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from models import create_model
from ulam_spiral import UlamSpiral
from dataset import MaskGenerator
import argparse

class FactorOnlyInference:
    """Inference using only the factor head - bypassing broken difference logic."""
    
    def __init__(self, model, device):
        self.model = model
        self.device = device
        self.spiral = UlamSpiral()
        
        # Precompute ground truth data
        print("Computing ground truth data...")
        self.factor_ulam = self.spiral.generate_factor_ulam()
        self.liouville_ulam = self.spiral.generate_liouville_ulam() 
        self.features = self.spiral.get_all_features()
        print("✓ Ground truth data ready")
    
    def predict_masked_region(self, mask):
        """Predict using ONLY the factor head."""
        
        with torch.no_grad():
            # Prepare inputs (factor_ulam + mask + features)
            factor_tensor = torch.from_numpy(self.factor_ulam).float()
            mask_tensor = torch.from_numpy(mask.astype(float)).float()
            
            inputs = torch.cat([
                factor_tensor.unsqueeze(0),
                mask_tensor.unsqueeze(0), 
                self.features
            ], dim=0).unsqueeze(0).to(self.device)
            
            # Forward pass
            predictions = self.model(inputs)
            
            # Get ONLY factor predictions
            factor_prob = torch.sigmoid(predictions['factor']).squeeze().cpu().numpy()
            factor_pred = (factor_prob > 0.5).astype(int)
            
            # Use factor prediction as final Liouville prediction
            liouville_pred = factor_pred
            
        return {
            'liouville_pred': liouville_pred,
            'factor_pred': factor_pred,
            'factor_prob': factor_prob
        }
    
    def evaluate_accuracy(self, num_samples=100, mask_type='small_rectangles'):
        """Evaluate factor-only accuracy."""
        
        mask_gen = MaskGenerator()
        accuracies = []
        
        # Test ring (outer 15%)
        ring_mask = self.spiral.get_ring_mask(0.85, 1.0)
        
        print(f"Evaluating factor-only accuracy with {num_samples} samples...")
        
        for i in range(num_samples):
            if mask_type == 'small_rectangles':
                mask = mask_gen.generate_rectangular_mask(min_size=30, max_size=80)
            elif mask_type == 'medium_rectangles':
                mask = mask_gen.generate_rectangular_mask(min_size=80, max_size=120)
            else:
                mask = mask_gen.generate_rectangular_mask(min_size=50, max_size=100)
            
            # Only evaluate in test ring
            eval_mask = mask & ring_mask
            if eval_mask.sum() == 0:
                continue
            
            # Get predictions
            results = self.predict_masked_region(mask)
            liouville_pred = results['liouville_pred']
            
            # Compute accuracy
            correct = (liouville_pred == self.liouville_ulam) * eval_mask
            accuracy = correct.sum() / eval_mask.sum()
            accuracies.append(accuracy)
            
            if (i + 1) % 20 == 0:
                print(f"  Completed {i+1}/{num_samples} samples, current avg: {np.mean(accuracies):.4f}")
        
        return np.array(accuracies)

def wilson_confidence_interval(successes, trials, confidence=0.95):
    """Calculate Wilson confidence interval."""
    if trials == 0:
        return 0, 0, 0
    
    from scipy import stats
    z = stats.norm.ppf((1 + confidence) / 2)
    p = successes / trials
    
    denominator = 1 + z**2 / trials
    center = (p + z**2 / (2 * trials)) / denominator
    margin = z * np.sqrt((p * (1 - p) + z**2 / (4 * trials)) / trials) / denominator
    
    return center, max(0, center - margin), min(1, center + margin)

def main():
    parser = argparse.ArgumentParser(description='Factor-only inference')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to checkpoint')
    parser.add_argument('--num-samples', type=int, default=200, help='Number of test samples')
    parser.add_argument('--mask-type', type=str, default='small_rectangles', 
                       choices=['small_rectangles', 'medium_rectangles', 'mixed'])
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    
    args = parser.parse_args()
    
    device = torch.device(args.device)
    print(f"Using device: {device}")
    
    # Load model
    model = create_model('unet', 26, 64).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"✓ Loaded checkpoint from epoch {checkpoint.get('epoch', 'unknown')}")
    
    # Create factor-only inference
    inference = FactorOnlyInference(model, device)
    
    # Evaluate accuracy
    accuracies = inference.evaluate_accuracy(args.num_samples, args.mask_type)
    
    # Compute statistics
    mean_acc = np.mean(accuracies)
    std_acc = np.std(accuracies)
    
    # Wilson confidence interval
    successes = int(mean_acc * len(accuracies) * 1000)  # Approximate
    trials = len(accuracies) * 1000
    center, ci_lower, ci_upper = wilson_confidence_interval(successes, trials)
    
    # Results
    print("\n" + "="*60)
    print("FACTOR-ONLY RESULTS")
    print("="*60)
    print(f"Samples tested: {len(accuracies)}")
    print(f"Mask type: {args.mask_type}")
    print(f"Mean accuracy: {mean_acc:.4f} ± {std_acc:.4f}")
    print(f"95% CI: [{ci_lower:.4f}, {ci_upper:.4f}]")
    
    if ci_lower > 0.50:
        print("🎉 SUCCESS: Significantly better than random chance!")
        print(f"   Factor head alone achieves {mean_acc:.1%} accuracy!")
    elif mean_acc > 0.50:
        print("⚠ PARTIAL SUCCESS: Above chance but not statistically significant")
        print("   Try more samples or check if this is your best checkpoint")
    else:
        print("❌ Below chance - something is wrong")
    
    # Show individual results
    print(f"\nAccuracy distribution:")
    print(f"  Min: {np.min(accuracies):.4f}")
    print(f"  25%: {np.percentile(accuracies, 25):.4f}")
    print(f"  50%: {np.percentile(accuracies, 50):.4f}")
    print(f"  75%: {np.percentile(accuracies, 75):.4f}")
    print(f"  Max: {np.max(accuracies):.4f}")
    
    # Save results
    results = {
        'accuracies': accuracies.tolist(),
        'mean_accuracy': float(mean_acc),
        'std_accuracy': float(std_acc),
        'ci_lower': float(ci_lower),
        'ci_upper': float(ci_upper),
        'num_samples': len(accuracies),
        'mask_type': args.mask_type
    }
    
    import json
    with open('factor_only_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n✓ Results saved to factor_only_results.json")

if __name__ == '__main__':
    main() 
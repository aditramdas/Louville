"""
Quick script to check what the difference head is actually predicting
and how well it's performing on the difference spiral.
"""

import torch
import numpy as np
from models import create_model
from inference import LiouvilleInference
from dataset import MaskGenerator

def analyze_difference_performance():
    """Check difference head performance on predicting the difference spiral."""
    
    # Load model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    model = create_model('unet', 26, 64).to(device)
    checkpoint = torch.load('checkpoints/factor_epoch_8.pth', map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"✅ Loaded checkpoint from epoch {checkpoint.get('epoch', 'unknown')}")
    
    # Create inference
    inference = LiouvilleInference(model, device)
    mask_gen = MaskGenerator()
    
    # Get ring mask for test region
    ring_mask = inference.spiral.get_ring_mask(0.85, 1.0)
    
    # Generate a test mask
    test_mask = mask_gen.generate_rectangular_mask(20, 60)
    eval_mask = test_mask & ring_mask
    
    # Try multiple masks if needed
    attempts = 0
    while eval_mask.sum() == 0 and attempts < 10:
        test_mask = mask_gen.generate_rectangular_mask(20, 60)
        eval_mask = test_mask & ring_mask
        attempts += 1
    
    if eval_mask.sum() == 0:
        print("❌ No evaluation pixels found after 10 attempts")
        return
    
    print(f"Evaluating {eval_mask.sum()} pixels in test region")
    
    # Get predictions
    results = inference.predict_masked_region(test_mask, confidence_threshold=0.65)
    
    # Extract predictions and ground truth for evaluation region
    diff_pred = results['diff_pred'][eval_mask]  # Model's difference prediction {-1, 0, 1}
    diff_gt = inference.difference[eval_mask]     # True difference values {-1, 0, 1}
    
    factor_pred = results['factor_pred'][eval_mask]
    factor_gt = inference.factor_ulam[eval_mask]
    
    liouville_pred = results['liouville_pred'][eval_mask]
    liouville_gt = inference.liouville_ulam[eval_mask]
    
    conf_prob = results['conf_prob'][eval_mask]
    
    print(f"\n{'='*60}")
    print("DIFFERENCE HEAD ANALYSIS")
    print(f"{'='*60}")
    
    # Difference prediction accuracy
    diff_accuracy = (diff_pred == diff_gt).mean()
    print(f"Difference Prediction Accuracy: {diff_accuracy:.4f} ({diff_accuracy*100:.2f}%)")
    
    # Breakdown by difference value
    for val in [-1, 0, 1]:
        mask_val = (diff_gt == val)
        if mask_val.sum() > 0:
            acc_val = (diff_pred[mask_val] == val).mean()
            count_val = mask_val.sum()
            print(f"  D={val:2d} accuracy: {acc_val:.4f} ({count_val:4d} pixels)")
    
    # Distribution analysis
    print(f"\nDifference Distribution:")
    print(f"Ground Truth:")
    for val in [-1, 0, 1]:
        count = (diff_gt == val).sum()
        pct = count / len(diff_gt) * 100
        print(f"  D={val:2d}: {count:4d} pixels ({pct:5.1f}%)")
    
    print(f"Model Predictions:")
    for val in [-1, 0, 1]:
        count = (diff_pred == val).sum()
        pct = count / len(diff_pred) * 100
        print(f"  D={val:2d}: {count:4d} pixels ({pct:5.1f}%)")
    
    # Confidence analysis
    print(f"\nConfidence Analysis:")
    conf_mean = conf_prob.mean()
    conf_std = conf_prob.std()
    high_conf_mask = conf_prob > 0.65
    high_conf_pct = high_conf_mask.mean() * 100
    
    print(f"Mean confidence: {conf_mean:.4f} ± {conf_std:.4f}")
    print(f"High confidence (>0.65): {high_conf_pct:.1f}% of pixels")
    
    if high_conf_mask.sum() > 0:
        diff_acc_high_conf = (diff_pred[high_conf_mask] == diff_gt[high_conf_mask]).mean()
        print(f"Difference accuracy on high-confidence pixels: {diff_acc_high_conf:.4f}")
    
    # Final comparison
    print(f"\n{'='*60}")
    print("FINAL PERFORMANCE COMPARISON")
    print(f"{'='*60}")
    
    factor_accuracy = (factor_pred == factor_gt).mean()
    liouville_accuracy = (liouville_pred == liouville_gt).mean()
    
    print(f"Factor Head Accuracy:    {factor_accuracy:.4f} ({factor_accuracy*100:.2f}%)")
    print(f"Difference Head Accuracy: {diff_accuracy:.4f} ({diff_accuracy*100:.2f}%)")
    print(f"Final Liouville Accuracy: {liouville_accuracy:.4f} ({liouville_accuracy*100:.2f}%)")
    
    improvement = liouville_accuracy - factor_accuracy
    print(f"Liouville vs Factor:     {improvement:+.4f} ({improvement*100:+.2f}%)")
    
    if improvement > 0.01:
        print("✅ Difference head is helping!")
    elif improvement > -0.01:
        print("⚠️  Difference head has minimal impact")
    else:
        print("❌ Difference head is hurting performance")

if __name__ == '__main__':
    analyze_difference_performance()

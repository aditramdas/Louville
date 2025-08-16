"""
Debug script to analyze prediction components and verify the combination logic.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from models import create_model
from inference import LiouvilleInference
from dataset import MaskGenerator
import argparse

def analyze_prediction_components(model, device, confidence_threshold=0.6):
    """Analyze how the different prediction components combine."""
    
    inference = LiouvilleInference(model, device)
    mask_gen = MaskGenerator()
    
    # Generate a medium-sized mask for analysis
    mask = mask_gen.generate_rectangular_mask(min_size=80, max_size=120)
    
    # Get predictions
    results = inference.predict_masked_region(mask, confidence_threshold=confidence_threshold)
    
    # Extract components
    factor_pred = results['factor_pred']
    diff_pred = results['diff_pred'] 
    confidence = results['conf_prob']  # This is the confidence probability
    final_pred = results['liouville_pred']
    
    # Ground truth
    factor_gt = inference.factor_ulam
    liouville_gt = inference.liouville_ulam
    diff_gt = inference.difference
    
    # Analyze the masked region only
    masked_region = mask
    
    print("="*60)
    print("PREDICTION ANALYSIS")
    print("="*60)
    
    # 1. Factor prediction accuracy
    factor_correct = (factor_pred == factor_gt) * masked_region
    factor_accuracy = factor_correct.sum() / masked_region.sum()
    print(f"Factor prediction accuracy in mask: {factor_accuracy:.4f}")
    
    # 2. Difference prediction analysis
    diff_values_gt = diff_gt[masked_region]
    diff_values_pred = diff_pred[masked_region]
    
    print(f"\nDifference ground truth distribution in mask:")
    unique_gt, counts_gt = np.unique(diff_values_gt, return_counts=True)
    for val, count in zip(unique_gt, counts_gt):
        pct = count / len(diff_values_gt) * 100
        print(f"  {int(val):2d}: {count:5d} pixels ({pct:5.1f}%)")
    
    print(f"\nDifference prediction distribution in mask:")
    print(f"  NOTE: Model predicts binary (0/1), but ground truth is (-1/0/1)")
    unique_pred, counts_pred = np.unique(diff_values_pred, return_counts=True)
    for val, count in zip(unique_pred, counts_pred):
        pct = count / len(diff_values_pred) * 100
        print(f"  {val:2.0f}: {count:5d} pixels ({pct:5.1f}%)")
    
    # 3. Confidence analysis
    conf_values = confidence[masked_region]
    high_conf_mask = conf_values > confidence_threshold
    low_conf_mask = conf_values <= confidence_threshold
    
    print(f"\nConfidence analysis in mask:")
    print(f"  High confidence (>{confidence_threshold}): {high_conf_mask.sum():5d} pixels ({high_conf_mask.sum()/len(conf_values)*100:5.1f}%)")
    print(f"  Low confidence  (<={confidence_threshold}): {low_conf_mask.sum():5d} pixels ({low_conf_mask.sum()/len(conf_values)*100:5.1f}%)")
    print(f"  Average confidence: {conf_values.mean():.4f}")
    
    # 4. Final combination analysis
    print(f"\nFinal combination logic check:")
    print(f"  WARNING: Current inference logic may be incorrect for difference prediction")
    
    # The current inference treats diff_pred as binary (0/1) 
    # but it should represent the difference (-1/0/1)
    # This is likely why the combination isn't working as expected
    
    # Reconstruct what the current inference is doing
    manual_final = factor_pred.copy()
    
    # Current (possibly incorrect) logic: just replace with diff_pred where confidence is high
    high_conf_full_mask = confidence > confidence_threshold
    manual_final[high_conf_full_mask] = diff_pred[high_conf_full_mask]
    
    # Check if our manual reconstruction matches the actual final prediction
    matches = (manual_final == final_pred).all()
    print(f"  Manual reconstruction matches final: {matches}")
    
    if not matches:
        diff_pixels = (manual_final != final_pred).sum()
        print(f"  Difference: {diff_pixels} pixels don't match")
    
    # 5. Final accuracy
    final_correct = (final_pred == liouville_gt) * masked_region
    final_accuracy = final_correct.sum() / masked_region.sum()
    print(f"\nFinal Liouville accuracy in mask: {final_accuracy:.4f}")
    
    # 6. Improvement analysis
    improvement = final_accuracy - factor_accuracy
    print(f"Improvement over factor alone: {improvement:+.4f}")
    
    # 7. Detailed pixel-level analysis
    print(f"\nPixel-level changes in masked region:")
    factor_in_mask = factor_pred[masked_region]
    final_in_mask = final_pred[masked_region]
    
    changed_pixels = (factor_in_mask != final_in_mask).sum()
    total_pixels = masked_region.sum()
    
    print(f"  Pixels changed by difference head: {changed_pixels}/{total_pixels} ({changed_pixels/total_pixels*100:.1f}%)")
    
    if changed_pixels > 0:
        # Analyze the changes
        changed_mask = factor_in_mask != final_in_mask
        factor_changed = factor_in_mask[changed_mask]
        final_changed = final_in_mask[changed_mask]
        gt_changed = liouville_gt[masked_region][changed_mask]
        
        # How many changes were good vs bad?
        factor_was_wrong = factor_changed != gt_changed
        final_is_right = final_changed == gt_changed
        
        improvements = factor_was_wrong & final_is_right
        degradations = (~factor_was_wrong) & (~final_is_right)
        
        print(f"    Improvements (wrong→right): {improvements.sum()} pixels")
        print(f"    Degradations (right→wrong): {degradations.sum()} pixels")
        print(f"    Net improvement: {improvements.sum() - degradations.sum()} pixels")
    
    return {
        'mask': mask,
        'factor_accuracy': factor_accuracy,
        'final_accuracy': final_accuracy,
        'improvement': improvement,
        'changed_pixels': changed_pixels,
        'total_pixels': total_pixels
    }

def visualize_components(results):
    """Create detailed visualization of prediction components."""
    
    mask = results['mask']
    
    # Create a focused view of the masked region
    y_indices, x_indices = np.where(mask)
    y_min, y_max = y_indices.min() - 10, y_indices.max() + 10
    x_min, x_max = x_indices.min() - 10, x_indices.max() + 10
    
    # Crop to the region of interest
    crop_slice = (slice(y_min, y_max), slice(x_min, x_max))
    
    print(f"\nCreating detailed visualization of region {y_min}:{y_max}, {x_min}:{x_max}")
    
    return crop_slice

def main():
    parser = argparse.ArgumentParser(description='Debug prediction components')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to checkpoint')
    parser.add_argument('--confidence-threshold', type=float, default=0.6, help='Confidence threshold')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    
    args = parser.parse_args()
    
    device = torch.device(args.device)
    print(f"Using device: {device}")
    
    # Load model
    model = create_model('unet', 26, 64).to(device)
    
    try:
        checkpoint = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"✓ Loaded checkpoint from epoch {checkpoint.get('epoch', 'unknown')}")
    except FileNotFoundError:
        print("⚠ Checkpoint not found - using untrained model for analysis")
        print("  (This will show random predictions, useful for debugging logic)")
    
    # Analyze predictions
    results = analyze_prediction_components(model, device, args.confidence_threshold)
    
    # Summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    
    if results['improvement'] > 0.001:
        print("✓ Difference head is providing meaningful improvements!")
    elif results['improvement'] > -0.001:
        print("⚠ Difference head has minimal impact")
    else:
        print("✗ Difference head is making things worse")
    
    print(f"Factor accuracy:  {results['factor_accuracy']:.4f}")
    print(f"Final accuracy:   {results['final_accuracy']:.4f}")
    print(f"Net improvement:  {results['improvement']:+.4f}")
    print(f"Pixels modified:  {results['changed_pixels']}/{results['total_pixels']} ({results['changed_pixels']/results['total_pixels']*100:.1f}%)")

if __name__ == '__main__':
    main() 
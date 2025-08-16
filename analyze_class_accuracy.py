"""
Detailed class-wise accuracy analysis for Liouville function prediction.
Provides total accuracy, mean class accuracy, and per-class breakdowns.
"""

import torch
import numpy as np
import argparse
import os
from scipy import stats
import matplotlib.pyplot as plt
from collections import defaultdict

from models import create_model
from inference import LiouvilleInference
from ulam_spiral import UlamSpiral
from dataset import MaskGenerator


def analyze_class_performance(model, device, num_samples=100, mask_type='small_rect', 
                             confidence_threshold=0.65, ring=(0.85, 1.0), verbose=True):
    """
    Analyze model performance broken down by class (λ=-1 vs λ=+1).
    
    Returns detailed metrics including total accuracy, mean class accuracy,
    per-class accuracies, and class distribution statistics.
    """
    
    if verbose:
        print(f"\n{'='*60}")
        print(f"CLASS-WISE ACCURACY ANALYSIS")
        print(f"{'='*60}")
        print(f"Mask type: {mask_type}")
        print(f"Samples: {num_samples}")
        print(f"Confidence threshold: {confidence_threshold}")
        print(f"Ring evaluation: {ring[0]:.1%} to {ring[1]:.1%}")
    
    # Initialize components
    inference = LiouvilleInference(model, device)
    mask_gen = MaskGenerator()
    
    # Get ring mask for evaluation (same as original evaluation)
    ring_mask = inference.spiral.get_ring_mask(*ring)
    
    # Storage for all predictions and targets
    all_predictions = []
    all_targets = []
    all_factor_predictions = []
    all_factor_targets = []
    sample_accuracies = []
    
    # Generate test samples
    for i in range(num_samples):
        # Generate mask based on type
        if mask_type == 'small_rect':
            mask = mask_gen.generate_rectangular_mask(min_size=20, max_size=60)
        elif mask_type == 'large_rect':
            mask = mask_gen.generate_rectangular_mask(min_size=80, max_size=150)
        elif mask_type == 'strip':
            orientation = 'horizontal' if np.random.rand() > 0.5 else 'vertical'
            mask = mask_gen.generate_strip_mask(orientation=orientation, thickness=3)
        else:  # mixed
            mask_types = ['small_rect', 'large_rect', 'strip']
            chosen_type = np.random.choice(mask_types)
            if chosen_type == 'small_rect':
                mask = mask_gen.generate_rectangular_mask(min_size=20, max_size=60)
            elif chosen_type == 'large_rect':
                mask = mask_gen.generate_rectangular_mask(min_size=80, max_size=150)
            else:
                orientation = 'horizontal' if np.random.rand() > 0.5 else 'vertical'
                mask = mask_gen.generate_strip_mask(orientation=orientation, thickness=3)
        
        # Get predictions
        results = inference.predict_masked_region(mask, confidence_threshold=confidence_threshold)
        
        # Only evaluate in ring region (same as original evaluation)
        eval_mask = mask & ring_mask
        
        if eval_mask.sum() == 0:
            continue
        
        # Extract data from evaluation region (masked AND in test ring)
        liouville_pred = results['liouville_pred'][eval_mask]
        liouville_gt = inference.liouville_ulam[eval_mask]
        factor_pred = results['factor_pred'][eval_mask] 
        factor_gt = inference.factor_ulam[eval_mask]
        
        # Store for aggregate analysis
        all_predictions.extend(liouville_pred.flatten())
        all_targets.extend(liouville_gt.flatten())
        all_factor_predictions.extend(factor_pred.flatten())
        all_factor_targets.extend(factor_gt.flatten())
        
        # Calculate sample accuracy
        if len(liouville_pred) > 0:
            sample_acc = (liouville_pred == liouville_gt).mean()
            sample_accuracies.append(sample_acc)
        
        if verbose and (i + 1) % 20 == 0:
            print(f"  Processed {i+1}/{num_samples} samples...")
    
    # Convert to numpy arrays
    all_predictions = np.array(all_predictions)
    all_targets = np.array(all_targets)
    all_factor_predictions = np.array(all_factor_predictions)
    all_factor_targets = np.array(all_factor_targets)
    sample_accuracies = np.array(sample_accuracies)
    
    # === LIOUVILLE ANALYSIS ===
    
    # Overall accuracy
    total_accuracy = (all_predictions == all_targets).mean()
    
    # Class distribution in ground truth
    class_0_count = (all_targets == 0).sum()  # λ=-1 mapped to 0
    class_1_count = (all_targets == 1).sum()  # λ=+1 mapped to 1
    total_pixels = len(all_targets)
    
    # Per-class accuracy
    class_0_mask = (all_targets == 0)
    class_1_mask = (all_targets == 1)
    
    if class_0_count > 0:
        class_0_correct = (all_predictions[class_0_mask] == 0).sum()
        class_0_accuracy = class_0_correct / class_0_count
    else:
        class_0_accuracy = 0.0
        
    if class_1_count > 0:
        class_1_correct = (all_predictions[class_1_mask] == 1).sum()
        class_1_accuracy = class_1_correct / class_1_count
    else:
        class_1_accuracy = 0.0
    
    # Mean class accuracy
    mean_class_accuracy = (class_0_accuracy + class_1_accuracy) / 2
    
    # Prediction distribution
    pred_class_0_count = (all_predictions == 0).sum()
    pred_class_1_count = (all_predictions == 1).sum()
    
    # === FACTOR ANALYSIS (for comparison) ===
    factor_total_accuracy = (all_factor_predictions == all_factor_targets).mean()
    
    factor_class_0_count = (all_factor_targets == 0).sum()
    factor_class_1_count = (all_factor_targets == 1).sum()
    
    factor_class_0_mask = (all_factor_targets == 0)
    factor_class_1_mask = (all_factor_targets == 1)
    
    if factor_class_0_count > 0:
        factor_class_0_correct = (all_factor_predictions[factor_class_0_mask] == 0).sum()
        factor_class_0_accuracy = factor_class_0_correct / factor_class_0_count
    else:
        factor_class_0_accuracy = 0.0
        
    if factor_class_1_count > 0:
        factor_class_1_correct = (all_factor_predictions[factor_class_1_mask] == 1).sum()
        factor_class_1_accuracy = factor_class_1_correct / factor_class_1_count
    else:
        factor_class_1_accuracy = 0.0
    
    factor_mean_class_accuracy = (factor_class_0_accuracy + factor_class_1_accuracy) / 2
    
    # === STATISTICAL ANALYSIS ===
    
    # Confidence intervals for total accuracy
    mean_acc = sample_accuracies.mean()
    std_acc = sample_accuracies.std()
    n_samples = len(sample_accuracies)
    
    # 99% confidence interval using t-distribution
    t_value = stats.t.ppf(0.995, n_samples - 1)  # 99% CI
    margin_error = t_value * std_acc / np.sqrt(n_samples)
    ci_lower = mean_acc - margin_error
    ci_upper = mean_acc + margin_error
    
    # Results dictionary
    results = {
        # Liouville results
        'total_accuracy': total_accuracy,
        'mean_class_accuracy': mean_class_accuracy,
        'class_0_accuracy': class_0_accuracy,  # λ=-1 accuracy
        'class_1_accuracy': class_1_accuracy,  # λ=+1 accuracy
        
        # Class distribution
        'class_0_count': class_0_count,
        'class_1_count': class_1_count,
        'class_0_percentage': class_0_count / total_pixels * 100,
        'class_1_percentage': class_1_count / total_pixels * 100,
        
        # Prediction distribution
        'pred_class_0_count': pred_class_0_count,
        'pred_class_1_count': pred_class_1_count,
        'pred_class_0_percentage': pred_class_0_count / total_pixels * 100,
        'pred_class_1_percentage': pred_class_1_count / total_pixels * 100,
        
        # Factor comparison
        'factor_total_accuracy': factor_total_accuracy,
        'factor_mean_class_accuracy': factor_mean_class_accuracy,
        'factor_class_0_accuracy': factor_class_0_accuracy,
        'factor_class_1_accuracy': factor_class_1_accuracy,
        
        # Statistical measures
        'sample_mean_accuracy': mean_acc,
        'sample_std_accuracy': std_acc,
        'ci_lower': ci_lower,
        'ci_upper': ci_upper,
        'total_pixels': total_pixels,
        'num_samples': num_samples
    }
    
    if verbose:
        print_detailed_results(results)
    
    return results


def print_detailed_results(results):
    """Print comprehensive results in a readable format."""
    
    print(f"\n{'='*60}")
    print("LIOUVILLE PREDICTION RESULTS")
    print(f"{'='*60}")
    
    print(f"\n📊 ACCURACY METRICS:")
    print(f"  Total Accuracy:      {results['total_accuracy']:.4f} ({results['total_accuracy']*100:.2f}%)")
    print(f"  Mean Class Accuracy: {results['mean_class_accuracy']:.4f} ({results['mean_class_accuracy']*100:.2f}%)")
    print(f"  Sample Mean (±std):  {results['sample_mean_accuracy']:.4f} ± {results['sample_std_accuracy']:.4f}")
    print(f"  99% Confidence Interval: [{results['ci_lower']:.4f}, {results['ci_upper']:.4f}]")
    
    print(f"\n🎯 PER-CLASS PERFORMANCE:")
    print(f"  Class 0 (λ=-1) Accuracy: {results['class_0_accuracy']:.4f} ({results['class_0_accuracy']*100:.2f}%)")
    print(f"  Class 1 (λ=+1) Accuracy: {results['class_1_accuracy']:.4f} ({results['class_1_accuracy']*100:.2f}%)")
    
    class_diff = abs(results['class_0_accuracy'] - results['class_1_accuracy'])
    if class_diff > 0.05:
        better_class = "Class 0 (λ=-1)" if results['class_0_accuracy'] > results['class_1_accuracy'] else "Class 1 (λ=+1)"
        print(f"  ⚠️  Class imbalance detected: {better_class} performs {class_diff:.3f} better")
    else:
        print(f"  ✅ Balanced performance across classes (diff: {class_diff:.3f})")
    
    print(f"\n📈 CLASS DISTRIBUTION:")
    print(f"  Ground Truth:")
    print(f"    Class 0 (λ=-1): {results['class_0_count']:,} pixels ({results['class_0_percentage']:.1f}%)")
    print(f"    Class 1 (λ=+1): {results['class_1_count']:,} pixels ({results['class_1_percentage']:.1f}%)")
    
    print(f"  Model Predictions:")
    print(f"    Class 0 (λ=-1): {results['pred_class_0_count']:,} pixels ({results['pred_class_0_percentage']:.1f}%)")
    print(f"    Class 1 (λ=+1): {results['pred_class_1_count']:,} pixels ({results['pred_class_1_percentage']:.1f}%)")
    
    # Check for prediction bias
    gt_balance = abs(results['class_0_percentage'] - 50.0)
    pred_balance = abs(results['pred_class_0_percentage'] - 50.0)
    
    if pred_balance > gt_balance + 5:
        bias_direction = "Class 0 (λ=-1)" if results['pred_class_0_percentage'] > 55 else "Class 1 (λ=+1)"
        print(f"  ⚠️  Model shows prediction bias toward {bias_direction}")
    else:
        print(f"  ✅ Model predictions are reasonably balanced")
    
    print(f"\n{'='*60}")
    print("FACTOR PREDICTION COMPARISON")
    print(f"{'='*60}")
    
    print(f"  Factor Total Accuracy:      {results['factor_total_accuracy']:.4f} ({results['factor_total_accuracy']*100:.2f}%)")
    print(f"  Factor Mean Class Accuracy: {results['factor_mean_class_accuracy']:.4f} ({results['factor_mean_class_accuracy']*100:.2f}%)")
    print(f"  Factor Class 0 Accuracy:    {results['factor_class_0_accuracy']:.4f} ({results['factor_class_0_accuracy']*100:.2f}%)")
    print(f"  Factor Class 1 Accuracy:    {results['factor_class_1_accuracy']:.4f} ({results['factor_class_1_accuracy']*100:.2f}%)")
    
    print(f"\n📊 COMPARISON:")
    improvement = results['total_accuracy'] - results['factor_total_accuracy']
    mean_class_improvement = results['mean_class_accuracy'] - results['factor_mean_class_accuracy']
    
    print(f"  Liouville vs Factor (Total):     {improvement:+.4f} ({improvement*100:+.2f}%)")
    print(f"  Liouville vs Factor (Mean Class): {mean_class_improvement:+.4f} ({mean_class_improvement*100:+.2f}%)")
    
    if improvement > 0.001:
        print(f"  ✅ Liouville prediction improves over factor baseline!")
    elif improvement > -0.001:
        print(f"  ⚠️  Liouville prediction similar to factor baseline")
    else:
        print(f"  ❌ Liouville prediction worse than factor baseline")
    
    print(f"\n📋 SUMMARY:")
    print(f"  Total pixels analyzed: {results['total_pixels']:,}")
    print(f"  Number of samples: {results['num_samples']}")
    
    if results['ci_lower'] > 0.5:
        print(f"  🎉 STATISTICALLY SIGNIFICANT: Lower bound > 50%!")
        print(f"     Your model beats random chance with 99% confidence!")
    elif results['total_accuracy'] > 0.5:
        print(f"  ⚡ PROMISING: Mean accuracy > 50% but CI includes 50%")
        print(f"     Consider more samples for statistical significance")
    else:
        print(f"  📈 NEEDS IMPROVEMENT: Accuracy ≤ 50%")


def create_visualization(results, save_path='class_accuracy_analysis.png'):
    """Create visualization of class-wise performance."""
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle('Class-wise Accuracy Analysis', fontsize=16, fontweight='bold')
    
    # 1. Accuracy comparison
    metrics = ['Total', 'Mean Class', 'Class 0 (λ=-1)', 'Class 1 (λ=+1)']
    liouville_accs = [results['total_accuracy'], results['mean_class_accuracy'], 
                     results['class_0_accuracy'], results['class_1_accuracy']]
    factor_accs = [results['factor_total_accuracy'], results['factor_mean_class_accuracy'],
                  results['factor_class_0_accuracy'], results['factor_class_1_accuracy']]
    
    x = np.arange(len(metrics))
    width = 0.35
    
    axes[0,0].bar(x - width/2, liouville_accs, width, label='Liouville', color='orange', alpha=0.8)
    axes[0,0].bar(x + width/2, factor_accs, width, label='Factor', color='green', alpha=0.8)
    axes[0,0].axhline(y=0.5, color='red', linestyle='--', alpha=0.7, label='Random Chance')
    axes[0,0].set_ylabel('Accuracy')
    axes[0,0].set_title('Accuracy Comparison')
    axes[0,0].set_xticks(x)
    axes[0,0].set_xticklabels(metrics, rotation=45)
    axes[0,0].legend()
    axes[0,0].grid(True, alpha=0.3)
    
    # 2. Class distribution
    gt_counts = [results['class_0_count'], results['class_1_count']]
    pred_counts = [results['pred_class_0_count'], results['pred_class_1_count']]
    classes = ['Class 0 (λ=-1)', 'Class 1 (λ=+1)']
    
    x = np.arange(len(classes))
    axes[0,1].bar(x - width/2, gt_counts, width, label='Ground Truth', color='blue', alpha=0.8)
    axes[0,1].bar(x + width/2, pred_counts, width, label='Predictions', color='red', alpha=0.8)
    axes[0,1].set_ylabel('Pixel Count')
    axes[0,1].set_title('Class Distribution')
    axes[0,1].set_xticks(x)
    axes[0,1].set_xticklabels(classes)
    axes[0,1].legend()
    axes[0,1].grid(True, alpha=0.3)
    
    # 3. Confidence interval visualization
    ci_data = [results['sample_mean_accuracy']]
    ci_errors = [[results['sample_mean_accuracy'] - results['ci_lower']], 
                 [results['ci_upper'] - results['sample_mean_accuracy']]]
    
    axes[1,0].bar([0], ci_data, color='purple', alpha=0.8, label='Mean Accuracy')
    axes[1,0].errorbar([0], ci_data, yerr=ci_errors, fmt='none', color='black', 
                      capsize=10, capthick=2, label='99% CI')
    axes[1,0].axhline(y=0.5, color='red', linestyle='--', alpha=0.7, label='Random Chance')
    axes[1,0].set_ylabel('Accuracy')
    axes[1,0].set_title('Statistical Significance')
    axes[1,0].set_xticks([0])
    axes[1,0].set_xticklabels(['Model Performance'])
    axes[1,0].legend()
    axes[1,0].grid(True, alpha=0.3)
    axes[1,0].set_ylim(0.45, 0.55)
    
    # 4. Summary text
    axes[1,1].axis('off')
    
    summary_text = f"""ANALYSIS SUMMARY

Total Accuracy: {results['total_accuracy']:.3f}
Mean Class Accuracy: {results['mean_class_accuracy']:.3f}

Class Performance:
  λ=-1: {results['class_0_accuracy']:.3f}
  λ=+1: {results['class_1_accuracy']:.3f}

99% Confidence Interval:
  [{results['ci_lower']:.3f}, {results['ci_upper']:.3f}]

Statistical Significance:
  {"✅ YES" if results['ci_lower'] > 0.5 else "❌ NO"}

Total Pixels: {results['total_pixels']:,}
Samples: {results['num_samples']}"""
    
    axes[1,1].text(0.05, 0.95, summary_text, transform=axes[1,1].transAxes,
                   fontsize=10, verticalalignment='top', fontfamily='monospace',
                   bbox=dict(boxstyle="round,pad=0.5", facecolor="lightblue", alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"✅ Visualization saved to: {save_path}")


def main():
    parser = argparse.ArgumentParser(description='Analyze class-wise accuracy for Liouville prediction')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to checkpoint')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--num-samples', type=int, default=200, help='Number of test samples')
    parser.add_argument('--mask-type', type=str, default='small_rect', 
                       choices=['small_rect', 'large_rect', 'strip', 'mixed'],
                       help='Type of mask to test')
    parser.add_argument('--confidence-threshold', type=float, default=0.65, 
                       help='Confidence threshold for predictions')
    parser.add_argument('--ring', type=float, nargs=2, default=[0.85, 1.0],
                       help='Ring evaluation range (inner_ratio outer_ratio)')
    parser.add_argument('--save-viz', type=str, default='class_accuracy_analysis.png',
                       help='Path to save visualization')
    parser.add_argument('--quiet', action='store_true', help='Reduce output verbosity')
    
    args = parser.parse_args()
    
    device = torch.device(args.device)
    print(f"Using device: {device}")
    
    # Load model
    model = create_model('unet', 26, 64).to(device)
    
    if not os.path.exists(args.checkpoint):
        print(f"❌ Checkpoint not found: {args.checkpoint}")
        return
    
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"✅ Loaded checkpoint from epoch {checkpoint.get('epoch', 'unknown')}")
    
    # Run analysis
    results = analyze_class_performance(
        model, device, 
        num_samples=args.num_samples,
        mask_type=args.mask_type,
        confidence_threshold=args.confidence_threshold,
        ring=tuple(args.ring),
        verbose=not args.quiet
    )
    
    # Create visualization
    create_visualization(results, args.save_viz)
    
    print(f"\n{'='*60}")
    print("ANALYSIS COMPLETE")
    print(f"{'='*60}")
    print(f"Results based on {results['num_samples']} samples with {results['total_pixels']:,} total pixels")
    
    if results['ci_lower'] > 0.5:
        print("🎉 Your model achieves statistically significant better-than-random performance!")
    else:
        print("📈 Consider more training or samples for statistical significance")


if __name__ == '__main__':
    main()

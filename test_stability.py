"""
Test the stability of Liouville accuracy across multiple evaluation runs.
This will help determine if the ~51-52% accuracy is consistent or fluctuates.
"""

import torch
import numpy as np
from models import create_model
from inference import LiouvilleInference
from dataset import MaskGenerator
import matplotlib.pyplot as plt
from scipy import stats
import argparse

def test_accuracy_stability(checkpoint_path, num_runs=20, samples_per_run=50, 
                           mask_type='small_rect', confidence_threshold=0.65):
    """
    Test stability of Liouville accuracy across multiple evaluation runs.
    
    Args:
        checkpoint_path: Path to model checkpoint
        num_runs: Number of evaluation runs to perform
        samples_per_run: Number of samples per run
        mask_type: Type of mask to use
        confidence_threshold: Confidence threshold for predictions
    """
    
    # Load model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    model = create_model('unet', 26, 64).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"✅ Loaded checkpoint from epoch {checkpoint.get('epoch', 'unknown')}")
    
    # Initialize components
    inference = LiouvilleInference(model, device)
    mask_gen = MaskGenerator()
    ring_mask = inference.spiral.get_ring_mask(0.85, 1.0)
    
    print(f"\n{'='*60}")
    print("LIOUVILLE ACCURACY STABILITY TEST")
    print(f"{'='*60}")
    print(f"Runs: {num_runs}")
    print(f"Samples per run: {samples_per_run}")
    print(f"Mask type: {mask_type}")
    print(f"Confidence threshold: {confidence_threshold}")
    print(f"Ring evaluation: 85.0% to 100.0%")
    
    # Storage for results
    run_accuracies = []
    run_details = []
    
    # Run multiple evaluations
    for run_idx in range(num_runs):
        print(f"\n--- Run {run_idx + 1}/{num_runs} ---")
        
        sample_accuracies = []
        total_pixels = 0
        correct_pixels = 0
        
        valid_samples = 0
        attempts = 0
        max_attempts = samples_per_run * 3  # Allow more attempts to get valid samples
        
        while valid_samples < samples_per_run and attempts < max_attempts:
            attempts += 1
            
            # Generate mask based on type
            if mask_type == 'small_rect':
                mask = mask_gen.generate_rectangular_mask(20, 60)
            elif mask_type == 'large_rect':
                mask = mask_gen.generate_rectangular_mask(80, 150)
            elif mask_type == 'strip':
                orientation = 'horizontal' if np.random.rand() > 0.5 else 'vertical'
                mask = mask_gen.generate_strip_mask(orientation=orientation, thickness=3)
            else:  # mixed
                mask_types = ['small_rect', 'large_rect', 'strip']
                chosen_type = np.random.choice(mask_types)
                if chosen_type == 'small_rect':
                    mask = mask_gen.generate_rectangular_mask(20, 60)
                elif chosen_type == 'large_rect':
                    mask = mask_gen.generate_rectangular_mask(80, 150)
                else:
                    orientation = 'horizontal' if np.random.rand() > 0.5 else 'vertical'
                    mask = mask_gen.generate_strip_mask(orientation=orientation, thickness=3)
            
            # Only evaluate in ring region
            eval_mask = mask & ring_mask
            
            if eval_mask.sum() == 0:
                continue
            
            valid_samples += 1
            
            # Get predictions
            results = inference.predict_masked_region(mask, confidence_threshold=confidence_threshold)
            
            # Extract data from evaluation region
            liouville_pred = results['liouville_pred'][eval_mask]
            liouville_gt = inference.liouville_ulam[eval_mask]
            
            # Calculate sample accuracy
            sample_correct = (liouville_pred == liouville_gt).sum()
            sample_total = len(liouville_pred)
            sample_acc = sample_correct / sample_total
            
            sample_accuracies.append(sample_acc)
            total_pixels += sample_total
            correct_pixels += sample_correct
        
        if valid_samples == 0:
            print(f"❌ No valid samples found in run {run_idx + 1}")
            continue
        
        # Calculate run statistics
        run_accuracy = correct_pixels / total_pixels if total_pixels > 0 else 0
        run_mean_acc = np.mean(sample_accuracies)
        run_std_acc = np.std(sample_accuracies)
        
        run_accuracies.append(run_accuracy)
        run_details.append({
            'run': run_idx + 1,
            'accuracy': run_accuracy,
            'mean_sample_acc': run_mean_acc,
            'std_sample_acc': run_std_acc,
            'total_pixels': total_pixels,
            'correct_pixels': correct_pixels,
            'valid_samples': valid_samples,
            'attempts': attempts
        })
        
        print(f"  Accuracy: {run_accuracy:.4f} ({run_accuracy*100:.2f}%)")
        print(f"  Samples: {valid_samples} (attempts: {attempts})")
        print(f"  Pixels: {total_pixels}")
    
    # Analyze overall stability
    if len(run_accuracies) == 0:
        print("❌ No successful runs completed")
        return
    
    run_accuracies = np.array(run_accuracies)
    
    print(f"\n{'='*60}")
    print("STABILITY ANALYSIS")
    print(f"{'='*60}")
    
    # Basic statistics
    mean_acc = run_accuracies.mean()
    std_acc = run_accuracies.std()
    min_acc = run_accuracies.min()
    max_acc = run_accuracies.max()
    range_acc = max_acc - min_acc
    
    print(f"Mean Accuracy:     {mean_acc:.4f} ± {std_acc:.4f}")
    print(f"Range:             [{min_acc:.4f}, {max_acc:.4f}]")
    print(f"Spread:            {range_acc:.4f} ({range_acc*100:.2f}%)")
    print(f"Coefficient of Variation: {std_acc/mean_acc:.4f} ({std_acc/mean_acc*100:.2f}%)")
    
    # Statistical tests
    # Test if mean is significantly different from 50%
    t_stat, p_value = stats.ttest_1samp(run_accuracies, 0.5)
    print(f"\nT-test vs 50%:")
    print(f"  t-statistic: {t_stat:.4f}")
    print(f"  p-value: {p_value:.6f}")
    
    if p_value < 0.01:
        direction = "above" if mean_acc > 0.5 else "below"
        print(f"  ✅ Significantly {direction} 50% (p < 0.01)")
    elif p_value < 0.05:
        direction = "above" if mean_acc > 0.5 else "below"
        print(f"  ⚠️  Marginally {direction} 50% (p < 0.05)")
    else:
        print(f"  ❌ Not significantly different from 50%")
    
    # Confidence interval
    ci_lower, ci_upper = stats.t.interval(0.95, len(run_accuracies)-1, 
                                         loc=mean_acc, 
                                         scale=stats.sem(run_accuracies))
    
    print(f"\n95% Confidence Interval: [{ci_lower:.4f}, {ci_upper:.4f}]")
    
    if ci_lower > 0.5:
        print(f"✅ Lower bound > 50%: Consistently better than random!")
    elif ci_upper < 0.5:
        print(f"❌ Upper bound < 50%: Consistently worse than random")
    else:
        print(f"⚠️  CI includes 50%: Not consistently better than random")
    
    # Stability assessment
    print(f"\nStability Assessment:")
    if std_acc < 0.01:
        print(f"✅ Very stable (σ < 1%)")
    elif std_acc < 0.02:
        print(f"✅ Stable (σ < 2%)")
    elif std_acc < 0.05:
        print(f"⚠️  Moderately stable (σ < 5%)")
    else:
        print(f"❌ Unstable (σ ≥ 5%)")
    
    # Detailed run information
    print(f"\n{'='*60}")
    print("DETAILED RUN RESULTS")
    print(f"{'='*60}")
    print(f"{'Run':>3} {'Accuracy':>8} {'Pixels':>7} {'Samples':>7}")
    print(f"{'-'*3} {'-'*8} {'-'*7} {'-'*7}")
    
    for detail in run_details:
        print(f"{detail['run']:3d} {detail['accuracy']:8.4f} {detail['total_pixels']:7d} {detail['valid_samples']:7d}")
    
    # Create visualization
    create_stability_plot(run_accuracies, mean_acc, std_acc, ci_lower, ci_upper)
    
    return {
        'mean_accuracy': mean_acc,
        'std_accuracy': std_acc,
        'min_accuracy': min_acc,
        'max_accuracy': max_acc,
        'range_accuracy': range_acc,
        'cv': std_acc/mean_acc,
        't_stat': t_stat,
        'p_value': p_value,
        'ci_lower': ci_lower,
        'ci_upper': ci_upper,
        'run_accuracies': run_accuracies,
        'run_details': run_details
    }


def create_stability_plot(accuracies, mean_acc, std_acc, ci_lower, ci_upper):
    """Create visualization of accuracy stability."""
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Time series plot
    runs = np.arange(1, len(accuracies) + 1)
    ax1.plot(runs, accuracies, 'bo-', alpha=0.7, markersize=6)
    ax1.axhline(y=mean_acc, color='red', linestyle='-', alpha=0.8, label=f'Mean: {mean_acc:.4f}')
    ax1.axhline(y=0.5, color='gray', linestyle='--', alpha=0.6, label='Random (50%)')
    ax1.fill_between(runs, ci_lower, ci_upper, alpha=0.2, color='red', label='95% CI')
    
    ax1.set_xlabel('Run Number')
    ax1.set_ylabel('Accuracy')
    ax1.set_title('Accuracy Across Runs')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(0.45, 0.60)
    
    # Histogram
    ax2.hist(accuracies, bins=min(10, len(accuracies)//2), alpha=0.7, color='blue', edgecolor='black')
    ax2.axvline(x=mean_acc, color='red', linestyle='-', alpha=0.8, label=f'Mean: {mean_acc:.4f}')
    ax2.axvline(x=0.5, color='gray', linestyle='--', alpha=0.6, label='Random (50%)')
    
    ax2.set_xlabel('Accuracy')
    ax2.set_ylabel('Frequency')
    ax2.set_title('Accuracy Distribution')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('liouville_stability_analysis.png', dpi=150, bbox_inches='tight')
    print(f"\n✅ Stability plot saved to: liouville_stability_analysis.png")
    
    return fig


def main():
    parser = argparse.ArgumentParser(description='Test Liouville accuracy stability')
    parser.add_argument('--checkpoint', type=str, default='checkpoints/factor_epoch_8.pth',
                       help='Path to model checkpoint')
    parser.add_argument('--runs', type=int, default=20, help='Number of evaluation runs')
    parser.add_argument('--samples-per-run', type=int, default=50, help='Samples per run')
    parser.add_argument('--mask-type', type=str, default='small_rect',
                       choices=['small_rect', 'large_rect', 'strip', 'mixed'],
                       help='Type of mask to test')
    parser.add_argument('--confidence-threshold', type=float, default=0.65,
                       help='Confidence threshold for predictions')
    
    args = parser.parse_args()
    
    results = test_accuracy_stability(
        checkpoint_path=args.checkpoint,
        num_runs=args.runs,
        samples_per_run=args.samples_per_run,
        mask_type=args.mask_type,
        confidence_threshold=args.confidence_threshold
    )
    
    if results:
        print(f"\n🎯 CONCLUSION:")
        if results['ci_lower'] > 0.5 and results['std_accuracy'] < 0.02:
            print("✅ Model shows STABLE, SIGNIFICANT performance above random chance!")
        elif results['ci_lower'] > 0.5:
            print("✅ Model is significantly better than random, but with some variability")
        elif results['mean_accuracy'] > 0.5 and results['std_accuracy'] < 0.02:
            print("⚠️  Model shows stable performance above 50%, but not statistically significant")
        else:
            print("❌ Model performance is either unstable or not better than random")


if __name__ == '__main__':
    main()

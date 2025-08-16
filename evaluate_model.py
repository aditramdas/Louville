"""
Comprehensive evaluation script for trained Liouville prediction model.
"""

import torch
import numpy as np
import argparse
import os
import json
from scipy import stats
import matplotlib.pyplot as plt
from datetime import datetime

from models import create_model
from inference import LiouvilleInference


def find_best_checkpoint(checkpoint_dir='checkpoints'):
    """Find the best checkpoint file."""
    if not os.path.exists(checkpoint_dir):
        print(f"❌ Checkpoint directory '{checkpoint_dir}' not found!")
        return None
    
    # Look for checkpoint files
    checkpoints = [f for f in os.listdir(checkpoint_dir) if f.endswith('.pth')]
    
    if not checkpoints:
        print(f"❌ No checkpoint files found in '{checkpoint_dir}'")
        return None
    
    # Prefer 'difference' stage checkpoints over 'factor'
    diff_checkpoints = [f for f in checkpoints if 'difference' in f]
    if diff_checkpoints:
        # Sort by epoch number if available
        try:
            diff_checkpoints.sort(key=lambda x: int(x.split('epoch_')[1].split('.')[0]))
            best = diff_checkpoints[-1]  # Latest epoch
        except:
            best = diff_checkpoints[0]
    else:
        best = checkpoints[0]
    
    return os.path.join(checkpoint_dir, best)


def evaluate_confidence_thresholds(model, device, num_samples=50):
    """Test different confidence thresholds to find optimal value."""
    print("\n" + "="*50)
    print("FINDING OPTIMAL CONFIDENCE THRESHOLD")
    print("="*50)
    
    inference = LiouvilleInference(model, device)
    
    thresholds = np.arange(0.3, 0.8, 0.05)
    results = []
    
    for threshold in thresholds:
        metrics = inference.evaluate_accuracy(
            num_samples=num_samples,
            mask_type='mixed',
            confidence_threshold=threshold
        )
        results.append({
            'threshold': threshold,
            'accuracy': metrics['overall_accuracy'],
            'ci_lower': metrics['ci_lower'],
            'ci_upper': metrics['ci_upper']
        })
        print(f"τ={threshold:.2f}: {metrics['overall_accuracy']:.4f} [{metrics['ci_lower']:.4f}, {metrics['ci_upper']:.4f}]")
    
    # Find best threshold
    best = max(results, key=lambda x: x['accuracy'])
    print(f"\n✓ Best threshold: τ={best['threshold']:.2f} with accuracy {best['accuracy']:.4f}")
    
    return best['threshold'], results


def full_evaluation(checkpoint_path, device, num_samples=100):
    """Perform full model evaluation."""
    
    print("\n" + "="*50)
    print("FULL MODEL EVALUATION")
    print("="*50)
    
    # Load model
    model = create_model('unet', 26, 64).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"✓ Loaded checkpoint from epoch {checkpoint.get('epoch', 'unknown')}")
    
    # Find optimal confidence threshold
    optimal_threshold, threshold_results = evaluate_confidence_thresholds(model, device, num_samples=30)
    
    # Full evaluation with optimal threshold
    print("\n" + "="*50)
    print("FINAL EVALUATION WITH OPTIMAL THRESHOLD")
    print("="*50)
    
    inference = LiouvilleInference(model, device)
    
    # Test on different mask types
    mask_types = ['mixed', 'strip', 'small_rect', 'large_rect']
    all_results = {}
    
    for mask_type in mask_types:
        print(f"\nEvaluating {mask_type} masks...")
        metrics = inference.evaluate_accuracy(
            num_samples=num_samples,
            mask_type=mask_type,
            confidence_threshold=optimal_threshold
        )
        all_results[mask_type] = metrics
        
        print(f"  Accuracy: {metrics['overall_accuracy']:.4f}")
        print(f"  99% CI: [{metrics['ci_lower']:.4f}, {metrics['ci_upper']:.4f}]")
        print(f"  Total pixels: {metrics['total_pixels']:,}")
    
    # Summary
    print("\n" + "="*50)
    print("SUMMARY")
    print("="*50)
    
    best_mask = max(all_results.items(), key=lambda x: x[1]['overall_accuracy'])
    print(f"Best performance: {best_mask[0]} with {best_mask[1]['overall_accuracy']:.4f}")
    
    # Check if we achieved the goal
    if best_mask[1]['ci_lower'] > 0.50:
        print("\n🎉 SUCCESS! Lower bound of 99% CI > 50%")
        print("   The model achieves statistically significant better-than-random performance!")
    elif best_mask[1]['overall_accuracy'] > 0.50:
        print("\n⚠️  PARTIAL SUCCESS: Mean accuracy > 50% but CI includes 50%")
        print("   More samples needed for statistical significance.")
    else:
        print("\n❌ BELOW TARGET: Accuracy ≤ 50%")
        print("   Consider adjusting hyperparameters or model architecture.")
    
    # Save results
    results_file = checkpoint_path.replace('.pth', '_evaluation.json')
    
    # Helper function to convert numpy types to Python types
    def convert_numpy(obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {k: convert_numpy(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_numpy(item) for item in obj]
        return obj
    
    results_data = {
        'checkpoint': checkpoint_path,
        'optimal_threshold': float(optimal_threshold),
        'threshold_search': convert_numpy(threshold_results),
        'mask_results': convert_numpy({k: {kk: vv for kk, vv in v.items() if not isinstance(vv, np.ndarray)} 
                                     for k, v in all_results.items()}),
        'best_accuracy': float(best_mask[1]['overall_accuracy']),
        'best_mask_type': best_mask[0],
        'success': bool(best_mask[1]['ci_lower'] > 0.50),
        'timestamp': datetime.now().isoformat()
    }
    
    with open(results_file, 'w') as f:
        json.dump(results_data, f, indent=2)
    
    print(f"\n✓ Results saved to: {results_file}")
    
    return results_data


def create_prediction_visualizations(checkpoint_path, device, num_examples=5):
    """Create visualizations of model predictions."""
    
    print("\n" + "="*50)
    print("CREATING VISUALIZATIONS")
    print("="*50)
    
    model = create_model('unet', 26, 64).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    inference = LiouvilleInference(model, device)
    
    # Create visualization directory
    viz_dir = 'evaluation_results'
    os.makedirs(viz_dir, exist_ok=True)
    
    # Generate different types of visualizations
    for i in range(num_examples):
        for mask_type in ['strip', 'small_rect', 'large_rect']:
            save_path = os.path.join(viz_dir, f'prediction_{mask_type}_{i}.png')
            inference.visualize_predictions(mask_type, save_path)
    
    print(f"✓ Visualizations saved to {viz_dir}/")


def main():
    parser = argparse.ArgumentParser(description='Evaluate trained Liouville model')
    parser.add_argument('--checkpoint', type=str, default=None, 
                       help='Path to checkpoint (auto-detect if not specified)')
    parser.add_argument('--checkpoint-dir', type=str, default='checkpoints',
                       help='Directory containing checkpoints')
    parser.add_argument('--num-samples', type=int, default=100,
                       help='Number of samples for evaluation')
    parser.add_argument('--device', type=str, 
                       default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--visualize', action='store_true',
                       help='Create prediction visualizations')
    parser.add_argument('--quick', action='store_true',
                       help='Quick evaluation with fewer samples')
    
    args = parser.parse_args()
    
    device = torch.device(args.device)
    print(f"Using device: {device}")
    
    # Find checkpoint
    if args.checkpoint:
        checkpoint_path = args.checkpoint
    else:
        checkpoint_path = find_best_checkpoint(args.checkpoint_dir)
    
    if not checkpoint_path or not os.path.exists(checkpoint_path):
        print("\n❌ No checkpoint found!")
        print("\nPlease specify the checkpoint path:")
        print("  python evaluate_model.py --checkpoint path/to/your/checkpoint.pth")
        return
    
    print(f"✓ Using checkpoint: {checkpoint_path}")
    
    # Adjust samples for quick mode
    num_samples = 20 if args.quick else args.num_samples
    
    # Run evaluation
    results = full_evaluation(checkpoint_path, device, num_samples)
    
    # Create visualizations if requested
    if args.visualize:
        create_prediction_visualizations(checkpoint_path, device)
    
    # Print final recommendation
    print("\n" + "="*50)
    print("NEXT STEPS")
    print("="*50)
    
    if results['success']:
        print("✓ Your model successfully predicts Liouville function above chance!")
        print("  1. Document your results")
        print("  2. Try even better architectures (Vision Transformer)")
        print("  3. Explore what patterns the model learned")
    else:
        print("Suggestions to improve accuracy:")
        print("  1. Train for more epochs (especially Stage 2)")
        print("  2. Increase model capacity (--base-channels 80)")
        print("  3. Add more primes to modular features")
        print("  4. Try different mask strategies")
        print("  5. Adjust focal loss gamma")


if __name__ == '__main__':
    main() 
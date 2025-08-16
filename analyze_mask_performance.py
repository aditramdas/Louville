"""
Analyze model performance by mask size and type to understand failure modes.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from models import create_model
from inference import LiouvilleInference
import argparse
import os

def analyze_by_mask_size(model, device, num_samples_per_size=20):
    """Analyze performance by different mask sizes."""
    
    inference = LiouvilleInference(model, device)
    
    # Different mask sizes to test
    mask_sizes = [
        (20, 50),    # Very small
        (50, 100),   # Small  
        (100, 150),  # Medium
        (150, 200),  # Large
        (200, 300),  # Very large
    ]
    
    results = []
    
    print("Analyzing performance by mask size...")
    
    for min_size, max_size in mask_sizes:
        print(f"\nTesting {min_size}x{min_size} to {max_size}x{max_size} rectangles...")
        
        accuracies = []
        
        for i in range(num_samples_per_size):
            # Generate specific sized mask
            mask = np.zeros((1025, 1025), dtype=bool)
            h = np.random.randint(min_size, max_size + 1)
            w = np.random.randint(min_size, max_size + 1)
            y = np.random.randint(0, max(1, 1025 - h))
            x = np.random.randint(0, max(1, 1025 - w))
            mask[y:y+h, x:x+w] = True
            
            # Only evaluate in test ring
            ring_mask = inference.spiral.get_ring_mask(0.85, 1.0)
            eval_mask = mask & ring_mask
            
            if eval_mask.sum() == 0:
                continue
                
            # Get predictions
            results_pred = inference.predict_masked_region(mask, confidence_threshold=0.6)
            
            # Compute accuracy
            liouville_pred = results_pred['liouville_pred']
            liouville_gt = inference.liouville_ulam
            
            correct = (liouville_pred == liouville_gt) * eval_mask
            accuracy = correct.sum() / eval_mask.sum()
            accuracies.append(accuracy)
        
        avg_accuracy = np.mean(accuracies)
        std_accuracy = np.std(accuracies)
        
        results.append({
            'size_range': f"{min_size}-{max_size}",
            'avg_size': (min_size + max_size) / 2,
            'accuracy': avg_accuracy,
            'std': std_accuracy,
            'num_samples': len(accuracies)
        })
        
        print(f"  Average accuracy: {avg_accuracy:.4f} ± {std_accuracy:.4f}")
    
    return results

def analyze_by_context_amount(model, device, num_samples_per_type=20):
    """Analyze how much local context affects performance."""
    
    inference = LiouvilleInference(model, device)
    
    print("\nAnalyzing performance by context availability...")
    
    # Different context scenarios
    scenarios = [
        {"name": "Center (least context)", "region": (0.4, 0.6)},
        {"name": "Mid-ring (some context)", "region": (0.6, 0.8)},
        {"name": "Edge (most context)", "region": (0.8, 1.0)},
    ]
    
    results = []
    
    for scenario in scenarios:
        print(f"\nTesting {scenario['name']}...")
        
        accuracies = []
        
        for i in range(num_samples_per_type):
            # Generate mask in specific region
            ring_mask = inference.spiral.get_ring_mask(*scenario['region'])
            
            # Create small rectangle in this region
            mask = np.zeros((1025, 1025), dtype=bool)
            
            # Find valid positions in this ring
            valid_positions = np.where(ring_mask)
            if len(valid_positions[0]) == 0:
                continue
                
            # Random position in ring
            idx = np.random.randint(len(valid_positions[0]))
            center_y, center_x = valid_positions[0][idx], valid_positions[1][idx]
            
            # Small rectangle around this position
            size = 40
            y1 = max(0, center_y - size//2)
            y2 = min(1025, center_y + size//2)
            x1 = max(0, center_x - size//2)  
            x2 = min(1025, center_x + size//2)
            
            mask[y1:y2, x1:x2] = True
            eval_mask = mask & ring_mask
            
            if eval_mask.sum() == 0:
                continue
                
            # Get predictions
            results_pred = inference.predict_masked_region(mask, confidence_threshold=0.6)
            
            # Compute accuracy
            liouville_pred = results_pred['liouville_pred']
            liouville_gt = inference.liouville_ulam
            
            correct = (liouville_pred == liouville_gt) * eval_mask
            accuracy = correct.sum() / eval_mask.sum()
            accuracies.append(accuracy)
        
        avg_accuracy = np.mean(accuracies)
        std_accuracy = np.std(accuracies)
        
        results.append({
            'scenario': scenario['name'],
            'accuracy': avg_accuracy,
            'std': std_accuracy,
            'num_samples': len(accuracies)
        })
        
        print(f"  Average accuracy: {avg_accuracy:.4f} ± {std_accuracy:.4f}")
    
    return results

def plot_results(size_results, context_results):
    """Plot the analysis results."""
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Plot by mask size
    sizes = [r['avg_size'] for r in size_results]
    accuracies = [r['accuracy'] for r in size_results]
    stds = [r['std'] for r in size_results]
    
    ax1.errorbar(sizes, accuracies, yerr=stds, marker='o', capsize=5)
    ax1.axhline(y=0.5, color='r', linestyle='--', alpha=0.5, label='Random chance')
    ax1.set_xlabel('Average Mask Size (pixels)')
    ax1.set_ylabel('Accuracy')
    ax1.set_title('Accuracy vs Mask Size')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    # Plot by context
    scenarios = [r['scenario'] for r in context_results]
    accuracies = [r['accuracy'] for r in context_results]
    stds = [r['std'] for r in context_results]
    
    x_pos = range(len(scenarios))
    ax2.bar(x_pos, accuracies, yerr=stds, capsize=5, alpha=0.7)
    ax2.axhline(y=0.5, color='r', linestyle='--', alpha=0.5, label='Random chance')
    ax2.set_xlabel('Context Scenario')
    ax2.set_ylabel('Accuracy')
    ax2.set_title('Accuracy vs Context Availability')
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([s.split(' (')[0] for s in scenarios], rotation=45)
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    
    plt.tight_layout()
    plt.savefig('mask_analysis.png', dpi=150, bbox_inches='tight')
    print("\n✓ Analysis plots saved to mask_analysis.png")
    plt.show()

def main():
    parser = argparse.ArgumentParser(description='Analyze mask performance')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to checkpoint')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--samples-per-test', type=int, default=15, help='Samples per test condition')
    
    args = parser.parse_args()
    
    device = torch.device(args.device)
    print(f"Using device: {device}")
    
    # Load model
    model = create_model('unet', 26, 64).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"✓ Loaded checkpoint from epoch {checkpoint.get('epoch', 'unknown')}")
    
    # Run analyses
    size_results = analyze_by_mask_size(model, device, args.samples_per_test)
    context_results = analyze_by_context_amount(model, device, args.samples_per_test)
    
    # Plot results
    plot_results(size_results, context_results)
    
    # Summary
    print("\n" + "="*50)
    print("ANALYSIS SUMMARY")
    print("="*50)
    
    print("\nBy Mask Size:")
    for r in size_results:
        status = "✓" if r['accuracy'] > 0.5 else "✗"
        print(f"  {status} {r['size_range']:12} pixels: {r['accuracy']:.4f} ± {r['std']:.4f}")
    
    print("\nBy Context:")
    for r in context_results:
        status = "✓" if r['accuracy'] > 0.5 else "✗"
        print(f"  {status} {r['scenario']:25}: {r['accuracy']:.4f} ± {r['std']:.4f}")
    
    # Find the sweet spot
    best_size = max(size_results, key=lambda x: x['accuracy'])
    print(f"\n🎯 Best performing mask size: {best_size['size_range']} pixels ({best_size['accuracy']:.4f})")
    
    if best_size['accuracy'] > 0.52:
        print("✓ Strong evidence of pattern learning!")
    elif best_size['accuracy'] > 0.505:
        print("⚠ Weak but real pattern learning")
    else:
        print("✗ No clear pattern learning detected")

if __name__ == '__main__':
    main() 
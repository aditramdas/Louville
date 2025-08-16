"""
Debug script to understand the discrepancy between debug_prediction.py and factor_only_inference.py
"""

import torch
import numpy as np
from models import create_model
from ulam_spiral import UlamSpiral
from dataset import MaskGenerator
from inference import LiouvilleInference
import argparse

def compare_evaluation_methods(model, device):
    """Compare different evaluation approaches to find the discrepancy."""
    
    print("="*60)
    print("COMPARING EVALUATION METHODS")
    print("="*60)
    
    # Method 1: Original inference (like debug_prediction.py)
    print("\n1. ORIGINAL INFERENCE METHOD:")
    inference_orig = LiouvilleInference(model, device)
    mask_gen = MaskGenerator()
    
    # Generate the same type of mask
    mask = mask_gen.generate_rectangular_mask(min_size=80, max_size=120)
    
    # Get predictions using original method
    results_orig = inference_orig.predict_masked_region(mask, confidence_threshold=0.6)
    
    # Evaluate factor prediction accuracy
    factor_pred = results_orig['factor_pred']
    factor_gt = inference_orig.factor_ulam
    
    factor_correct = (factor_pred == factor_gt) * mask
    factor_accuracy = factor_correct.sum() / mask.sum()
    print(f"  Factor prediction accuracy: {factor_accuracy:.4f}")
    
    # Evaluate final Liouville accuracy  
    liouville_pred = results_orig['liouville_pred']
    liouville_gt = inference_orig.liouville_ulam
    
    liouville_correct = (liouville_pred == liouville_gt) * mask
    liouville_accuracy = liouville_correct.sum() / mask.sum()
    print(f"  Final Liouville accuracy: {liouville_accuracy:.4f}")
    
    # Method 2: Factor-only approach
    print("\n2. FACTOR-ONLY METHOD:")
    
    spiral = UlamSpiral()
    factor_ulam = spiral.generate_factor_ulam()
    liouville_ulam = spiral.generate_liouville_ulam()
    features = spiral.get_all_features()
    
    with torch.no_grad():
        # Prepare inputs
        factor_tensor = torch.from_numpy(factor_ulam).float()
        mask_tensor = torch.from_numpy(mask.astype(float)).float()
        
        inputs = torch.cat([
            factor_tensor.unsqueeze(0),
            mask_tensor.unsqueeze(0), 
            features
        ], dim=0).unsqueeze(0).to(device)
        
        # Forward pass
        predictions = model(inputs)
        
        # Get factor predictions
        factor_prob = torch.sigmoid(predictions['factor']).squeeze().cpu().numpy()
        factor_pred_new = (factor_prob > 0.5).astype(int)
        
        # Use factor prediction as Liouville prediction
        liouville_pred_new = factor_pred_new
    
    # Compare factor predictions
    factor_correct_new = (factor_pred_new == factor_ulam) * mask
    factor_accuracy_new = factor_correct_new.sum() / mask.sum()
    print(f"  Factor prediction accuracy: {factor_accuracy_new:.4f}")
    
    # Compare Liouville predictions
    liouville_correct_new = (liouville_pred_new == liouville_ulam) * mask
    liouville_accuracy_new = liouville_correct_new.sum() / mask.sum()
    print(f"  Liouville accuracy (using factor pred): {liouville_accuracy_new:.4f}")
    
    # Method 3: Check what factor prediction should achieve
    print("\n3. THEORETICAL ANALYSIS:")
    
    # What's the relationship between factor and Liouville?
    factor_vals = factor_ulam[mask]
    liouville_vals = liouville_ulam[mask]
    
    # How often does factor prediction = Liouville ground truth?
    matches = (factor_vals == liouville_vals).sum()
    total = mask.sum()
    theoretical_accuracy = matches / total
    print(f"  Factor pattern matches Liouville: {theoretical_accuracy:.4f}")
    print(f"  This is the MAXIMUM possible accuracy using factor-only")
    
    # Method 4: Check ring evaluation
    print("\n4. RING EVALUATION CHECK:")
    
    ring_mask = spiral.get_ring_mask(0.85, 1.0)
    eval_mask = mask & ring_mask
    
    print(f"  Total mask pixels: {mask.sum()}")
    print(f"  Ring mask pixels: {ring_mask.sum()}")
    print(f"  Overlap pixels: {eval_mask.sum()}")
    print(f"  Overlap ratio: {eval_mask.sum() / mask.sum():.4f}")
    
    if eval_mask.sum() > 0:
        # Factor accuracy in ring
        factor_correct_ring = (factor_pred_new == factor_ulam) * eval_mask
        factor_accuracy_ring = factor_correct_ring.sum() / eval_mask.sum()
        print(f"  Factor accuracy in ring: {factor_accuracy_ring:.4f}")
        
        # Liouville accuracy in ring
        liouville_correct_ring = (liouville_pred_new == liouville_ulam) * eval_mask
        liouville_accuracy_ring = liouville_correct_ring.sum() / eval_mask.sum()
        print(f"  Liouville accuracy in ring: {liouville_accuracy_ring:.4f}")
        
        # Theoretical max in ring
        matches_ring = (factor_ulam[eval_mask] == liouville_ulam[eval_mask]).sum()
        theoretical_ring = matches_ring / eval_mask.sum()
        print(f"  Theoretical max in ring: {theoretical_ring:.4f}")
    
    return {
        'original_factor_acc': factor_accuracy,
        'original_liouville_acc': liouville_accuracy,
        'new_factor_acc': factor_accuracy_new,
        'new_liouville_acc': liouville_accuracy_new,
        'theoretical_max': theoretical_accuracy,
        'ring_overlap': eval_mask.sum() / mask.sum() if mask.sum() > 0 else 0
    }

def test_multiple_masks(model, device, num_tests=20):
    """Test multiple masks to get statistics."""
    
    print(f"\n5. MULTIPLE MASK TEST ({num_tests} samples):")
    
    spiral = UlamSpiral()
    factor_ulam = spiral.generate_factor_ulam()
    liouville_ulam = spiral.generate_liouville_ulam()
    features = spiral.get_all_features()
    ring_mask = spiral.get_ring_mask(0.85, 1.0)
    
    mask_gen = MaskGenerator()
    
    factor_accuracies = []
    liouville_accuracies = []
    theoretical_maxes = []
    valid_samples = 0
    
    for i in range(num_tests):
        # Generate mask
        mask = mask_gen.generate_rectangular_mask(min_size=30, max_size=80)
        eval_mask = mask & ring_mask
        
        if eval_mask.sum() < 100:  # Skip very small overlaps
            continue
        
        valid_samples += 1
        
        with torch.no_grad():
            # Prepare inputs
            factor_tensor = torch.from_numpy(factor_ulam).float()
            mask_tensor = torch.from_numpy(mask.astype(float)).float()
            
            inputs = torch.cat([
                factor_tensor.unsqueeze(0),
                mask_tensor.unsqueeze(0), 
                features
            ], dim=0).unsqueeze(0).to(device)
            
            # Forward pass
            predictions = model(inputs)
            
            # Get predictions
            factor_prob = torch.sigmoid(predictions['factor']).squeeze().cpu().numpy()
            factor_pred = (factor_prob > 0.5).astype(int)
        
        # Evaluate in ring
        factor_correct = (factor_pred == factor_ulam) * eval_mask
        factor_acc = factor_correct.sum() / eval_mask.sum()
        factor_accuracies.append(factor_acc)
        
        liouville_correct = (factor_pred == liouville_ulam) * eval_mask
        liouville_acc = liouville_correct.sum() / eval_mask.sum()
        liouville_accuracies.append(liouville_acc)
        
        # Theoretical max
        theoretical = (factor_ulam[eval_mask] == liouville_ulam[eval_mask]).sum() / eval_mask.sum()
        theoretical_maxes.append(theoretical)
    
    print(f"  Valid samples: {valid_samples}")
    if valid_samples > 0:
        print(f"  Factor prediction accuracy: {np.mean(factor_accuracies):.4f} ± {np.std(factor_accuracies):.4f}")
        print(f"  Liouville accuracy (factor-only): {np.mean(liouville_accuracies):.4f} ± {np.std(liouville_accuracies):.4f}")
        print(f"  Theoretical maximum: {np.mean(theoretical_maxes):.4f} ± {np.std(theoretical_maxes):.4f}")
        
        return {
            'factor_acc_mean': np.mean(factor_accuracies),
            'liouville_acc_mean': np.mean(liouville_accuracies),
            'theoretical_mean': np.mean(theoretical_maxes),
            'valid_samples': valid_samples
        }
    
    return None

def main():
    parser = argparse.ArgumentParser(description='Debug factor evaluation discrepancy')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to checkpoint')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    
    args = parser.parse_args()
    
    device = torch.device(args.device)
    print(f"Using device: {device}")
    
    # Load model
    model = create_model('unet', 26, 64).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"✓ Loaded checkpoint from epoch {checkpoint.get('epoch', 'unknown')}")
    
    # Compare methods
    single_result = compare_evaluation_methods(model, device)
    
    # Test multiple masks
    multi_result = test_multiple_masks(model, device, 50)
    
    # Summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    
    print(f"Single mask test:")
    print(f"  Original method factor accuracy: {single_result['original_factor_acc']:.4f}")
    print(f"  New method factor accuracy: {single_result['new_factor_acc']:.4f}")
    print(f"  Theoretical maximum: {single_result['theoretical_max']:.4f}")
    
    if multi_result:
        print(f"\nMultiple mask test:")
        print(f"  Factor prediction accuracy: {multi_result['factor_acc_mean']:.4f}")
        print(f"  Liouville accuracy (factor-only): {multi_result['liouville_acc_mean']:.4f}")
        print(f"  Theoretical maximum: {multi_result['theoretical_mean']:.4f}")
        
        if multi_result['factor_acc_mean'] > 0.8:
            print("✅ Factor head is working well!")
        elif multi_result['factor_acc_mean'] > 0.6:
            print("⚠ Factor head has moderate performance")
        else:
            print("❌ Factor head performance is poor")
    
    print("\n🔍 KEY INSIGHT:")
    print("The factor head predicts FACTOR PATTERNS, not Liouville directly.")
    print("Factor patterns ≠ Liouville patterns, so factor-only can't exceed ~50% Liouville accuracy.")
    print("The original approach (factor + difference) was correct in principle!")

if __name__ == '__main__':
    main() 
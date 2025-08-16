"""
Analyze the confidence head performance and behavior.
"""

import torch
import numpy as np
from models import create_model
from inference import LiouvilleInference
from dataset import MaskGenerator
import matplotlib.pyplot as plt

def analyze_confidence_head():
    """Analyze confidence head performance and calibration."""
    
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
    ring_mask = inference.spiral.get_ring_mask(0.85, 1.0)
    
    print(f"\n{'='*60}")
    print("CONFIDENCE HEAD ANALYSIS")
    print(f"{'='*60}")
    
    # Collect data from multiple samples
    all_conf_prob = []
    all_diff_correct = []
    all_diff_pred = []
    all_diff_gt = []
    all_factor_correct = []
    all_final_correct = []
    
    num_samples = 30
    valid_samples = 0
    
    for i in range(num_samples * 3):
        # Generate mask
        mask = mask_gen.generate_rectangular_mask(20, 60)
        eval_mask = mask & ring_mask
        
        if eval_mask.sum() == 0:
            continue
            
        valid_samples += 1
        if valid_samples > num_samples:
            break
            
        # Get predictions
        results = inference.predict_masked_region(mask, confidence_threshold=0.65)
        
        # Extract data
        conf_prob = results['conf_prob'][eval_mask]
        diff_pred = results['diff_pred'][eval_mask]
        factor_pred = results['factor_pred'][eval_mask]
        final_pred = results['liouville_pred'][eval_mask]
        
        diff_gt = inference.difference[eval_mask]
        factor_gt = inference.factor_ulam[eval_mask]
        final_gt = inference.liouville_ulam[eval_mask]
        
        # Calculate correctness
        diff_correct = (diff_pred == diff_gt).astype(float)
        factor_correct = (factor_pred == factor_gt).astype(float)
        final_correct = (final_pred == final_gt).astype(float)
        
        # Store
        all_conf_prob.extend(conf_prob.flatten())
        all_diff_correct.extend(diff_correct.flatten())
        all_diff_pred.extend(diff_pred.flatten())
        all_diff_gt.extend(diff_gt.flatten())
        all_factor_correct.extend(factor_correct.flatten())
        all_final_correct.extend(final_correct.flatten())
    
    # Convert to numpy
    conf_prob = np.array(all_conf_prob)
    diff_correct = np.array(all_diff_correct)
    diff_pred = np.array(all_diff_pred)
    diff_gt = np.array(all_diff_gt)
    factor_correct = np.array(all_factor_correct)
    final_correct = np.array(all_final_correct)
    
    print(f"Analyzed {valid_samples} samples with {len(conf_prob):,} total pixels")
    
    # === CONFIDENCE DISTRIBUTION ===
    print(f"\n📊 CONFIDENCE DISTRIBUTION:")
    print(f"  Mean confidence: {conf_prob.mean():.4f}")
    print(f"  Std confidence:  {conf_prob.std():.4f}")
    print(f"  Min confidence:  {conf_prob.min():.4f}")
    print(f"  Max confidence:  {conf_prob.max():.4f}")
    
    # Confidence thresholds
    thresholds = [0.5, 0.6, 0.65, 0.7, 0.8, 0.9]
    print(f"\n🎯 CONFIDENCE THRESHOLD ANALYSIS:")
    print(f"{'Threshold':>9} {'% Pixels':>9} {'Diff Acc':>9} {'Final Acc':>10}")
    print(f"{'-'*9} {'-'*9} {'-'*9} {'-'*10}")
    
    for thresh in thresholds:
        high_conf_mask = conf_prob > thresh
        pct_pixels = high_conf_mask.mean() * 100
        
        if high_conf_mask.sum() > 0:
            diff_acc = diff_correct[high_conf_mask].mean()
            final_acc = final_correct[high_conf_mask].mean()
            print(f"{thresh:9.2f} {pct_pixels:8.1f}% {diff_acc:8.4f} {final_acc:9.4f}")
        else:
            print(f"{thresh:9.2f} {'0.0%':>9} {'N/A':>9} {'N/A':>10}")
    
    # === CONFIDENCE CALIBRATION ===
    print(f"\n🎯 CONFIDENCE CALIBRATION:")
    
    # Bin confidence scores and check if they match actual accuracy
    bins = np.linspace(0, 1, 11)  # 10 bins
    bin_centers = (bins[:-1] + bins[1:]) / 2
    
    print(f"{'Bin':>10} {'Conf':>6} {'Count':>7} {'Diff Acc':>9} {'Gap':>8}")
    print(f"{'-'*10} {'-'*6} {'-'*7} {'-'*9} {'-'*8}")
    
    calibration_gap = []
    for i in range(len(bins)-1):
        bin_mask = (conf_prob >= bins[i]) & (conf_prob < bins[i+1])
        if bin_mask.sum() > 10:  # At least 10 samples
            bin_conf = conf_prob[bin_mask].mean()
            bin_diff_acc = diff_correct[bin_mask].mean()
            gap = abs(bin_conf - bin_diff_acc)
            calibration_gap.append(gap)
            
            print(f"{bin_centers[i]:10.2f} {bin_conf:6.3f} {bin_mask.sum():7d} {bin_diff_acc:9.4f} {gap:8.4f}")
    
    if calibration_gap:
        mean_calibration_gap = np.mean(calibration_gap)
        print(f"\nMean calibration gap: {mean_calibration_gap:.4f}")
        
        if mean_calibration_gap < 0.05:
            print("✅ Well calibrated (gap < 0.05)")
        elif mean_calibration_gap < 0.10:
            print("⚠️  Moderately calibrated (gap < 0.10)")
        else:
            print("❌ Poorly calibrated (gap ≥ 0.10)")
    
    # === CONFIDENCE VS DIFFERENCE TYPE ===
    print(f"\n📊 CONFIDENCE BY DIFFERENCE TYPE:")
    for diff_val in [-1, 0, 1]:
        mask = (diff_gt == diff_val)
        if mask.sum() > 0:
            mean_conf = conf_prob[mask].mean()
            diff_acc = diff_correct[mask].mean()
            count = mask.sum()
            print(f"  D={diff_val:2d}: conf={mean_conf:.4f}, acc={diff_acc:.4f}, count={count:,}")
    
    # === WHEN CONFIDENCE HELPS/HURTS ===
    print(f"\n🎯 CONFIDENCE IMPACT ANALYSIS:")
    
    high_conf_mask = conf_prob > 0.65
    low_conf_mask = ~high_conf_mask
    
    # Where confidence is high (difference applied)
    if high_conf_mask.sum() > 0:
        final_acc_high = final_correct[high_conf_mask].mean()
        factor_acc_high = factor_correct[high_conf_mask].mean()
        print(f"  High confidence (applied diff): {high_conf_mask.mean()*100:.1f}% of pixels")
        print(f"    Final accuracy:  {final_acc_high:.4f}")
        print(f"    Factor accuracy: {factor_acc_high:.4f}")
        print(f"    Difference impact: {final_acc_high - factor_acc_high:+.4f}")
    
    # Where confidence is low (factor kept)
    if low_conf_mask.sum() > 0:
        final_acc_low = final_correct[low_conf_mask].mean()
        factor_acc_low = factor_correct[low_conf_mask].mean()
        print(f"  Low confidence (kept factor):   {low_conf_mask.mean()*100:.1f}% of pixels")
        print(f"    Final accuracy:  {final_acc_low:.4f}")
        print(f"    Factor accuracy: {factor_acc_low:.4f}")
        print(f"    Should match:    {abs(final_acc_low - factor_acc_low) < 0.001}")
    
    # === PROBLEMS IDENTIFIED ===
    print(f"\n🚨 POTENTIAL ISSUES:")
    
    issues = []
    
    # Check if confidence is well calibrated
    if calibration_gap and np.mean(calibration_gap) > 0.10:
        issues.append("Confidence is poorly calibrated")
    
    # Check if confidence is too high/low overall
    if conf_prob.mean() > 0.8:
        issues.append("Confidence is generally too high (overconfident)")
    elif conf_prob.mean() < 0.3:
        issues.append("Confidence is generally too low (underconfident)")
    
    # Check if high confidence actually corresponds to better accuracy
    if high_conf_mask.sum() > 0 and low_conf_mask.sum() > 0:
        high_conf_acc = diff_correct[high_conf_mask].mean()
        low_conf_acc = diff_correct[low_conf_mask].mean()
        if high_conf_acc <= low_conf_acc:
            issues.append("High confidence doesn't correspond to better accuracy")
    
    # Check if confidence helps overall
    overall_final_acc = final_correct.mean()
    overall_factor_acc = factor_correct.mean()
    if overall_final_acc <= overall_factor_acc - 0.01:
        issues.append("Confidence mechanism hurts overall performance")
    
    if issues:
        for issue in issues:
            print(f"  ❌ {issue}")
    else:
        print(f"  ✅ No major issues detected")
    
    return {
        'mean_confidence': conf_prob.mean(),
        'std_confidence': conf_prob.std(),
        'calibration_gap': np.mean(calibration_gap) if calibration_gap else None,
        'high_conf_diff_acc': diff_correct[high_conf_mask].mean() if high_conf_mask.sum() > 0 else None,
        'low_conf_diff_acc': diff_correct[low_conf_mask].mean() if low_conf_mask.sum() > 0 else None,
        'issues': issues
    }

if __name__ == '__main__':
    analyze_confidence_head()

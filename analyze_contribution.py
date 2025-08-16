"""
Analyze how much each component (Factor vs Difference) contributes to final accuracy.
This will show why we get >50% despite broken difference head.
"""

import torch
import numpy as np
from models import create_model
from inference import LiouvilleInference
from dataset import MaskGenerator

def analyze_component_contributions():
    """Analyze how Factor vs Difference heads contribute to final accuracy."""
    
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
    
    print(f"\n{'='*70}")
    print("COMPONENT CONTRIBUTION ANALYSIS")
    print(f"{'='*70}")
    
    # Collect data from multiple samples
    all_factor_pred = []
    all_liouville_pred = []
    all_factor_gt = []
    all_liouville_gt = []
    all_diff_pred = []
    all_diff_gt = []
    all_conf_prob = []
    
    num_samples = 50
    valid_samples = 0
    
    for i in range(num_samples * 3):  # Try more attempts
        # Generate small rectangle mask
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
        factor_pred = results['factor_pred'][eval_mask]
        liouville_pred = results['liouville_pred'][eval_mask]
        diff_pred = results['diff_pred'][eval_mask]
        conf_prob = results['conf_prob'][eval_mask]
        
        factor_gt = inference.factor_ulam[eval_mask]
        liouville_gt = inference.liouville_ulam[eval_mask]
        diff_gt = inference.difference[eval_mask]
        
        # Store
        all_factor_pred.extend(factor_pred.flatten())
        all_liouville_pred.extend(liouville_pred.flatten())
        all_factor_gt.extend(factor_gt.flatten())
        all_liouville_gt.extend(liouville_gt.flatten())
        all_diff_pred.extend(diff_pred.flatten())
        all_diff_gt.extend(diff_gt.flatten())
        all_conf_prob.extend(conf_prob.flatten())
    
    # Convert to numpy
    factor_pred = np.array(all_factor_pred)
    liouville_pred = np.array(all_liouville_pred)
    factor_gt = np.array(all_factor_gt)
    liouville_gt = np.array(all_liouville_gt)
    diff_pred = np.array(all_diff_pred)
    diff_gt = np.array(all_diff_gt)
    conf_prob = np.array(all_conf_prob)
    
    print(f"Analyzed {valid_samples} samples with {len(factor_pred):,} total pixels")
    
    # === COMPONENT ACCURACIES ===
    factor_accuracy = (factor_pred == factor_gt).mean()
    diff_accuracy = (diff_pred == diff_gt).mean()
    final_accuracy = (liouville_pred == liouville_gt).mean()
    
    print(f"\n📊 COMPONENT ACCURACIES:")
    print(f"  Factor Head:     {factor_accuracy:.4f} ({factor_accuracy*100:.2f}%)")
    print(f"  Difference Head: {diff_accuracy:.4f} ({diff_accuracy*100:.2f}%)")
    print(f"  Final Liouville: {final_accuracy:.4f} ({final_accuracy*100:.2f}%)")
    
    # === WHAT IF WE ONLY USED FACTOR HEAD? ===
    # Simulate using only factor predictions (no difference correction)
    factor_only_accuracy = (factor_pred == liouville_gt).mean()
    
    print(f"\n🔍 HYPOTHETICAL SCENARIOS:")
    print(f"  Factor-only Liouville: {factor_only_accuracy:.4f} ({factor_only_accuracy*100:.2f}%)")
    
    improvement = final_accuracy - factor_only_accuracy
    print(f"  Difference improvement: {improvement:+.4f} ({improvement*100:+.2f}%)")
    
    # === CONFIDENCE ANALYSIS ===
    high_conf_mask = conf_prob > 0.65
    high_conf_pct = high_conf_mask.mean() * 100
    
    print(f"\n🎯 CONFIDENCE GATING ANALYSIS:")
    print(f"  High confidence (>0.65): {high_conf_pct:.1f}% of pixels")
    
    if high_conf_mask.sum() > 0:
        # Where confidence is high, difference corrections are applied
        diff_applied_correct = (liouville_pred[high_conf_mask] == liouville_gt[high_conf_mask]).mean()
        factor_would_be_correct = (factor_pred[high_conf_mask] == liouville_gt[high_conf_mask]).mean()
        
        print(f"  Accuracy with diff applied:  {diff_applied_correct:.4f}")
        print(f"  Accuracy if factor-only:     {factor_would_be_correct:.4f}")
        print(f"  Difference impact: {diff_applied_correct - factor_would_be_correct:+.4f}")
    
    # Where confidence is low, factor predictions are kept
    low_conf_mask = ~high_conf_mask
    if low_conf_mask.sum() > 0:
        factor_kept_correct = (liouville_pred[low_conf_mask] == liouville_gt[low_conf_mask]).mean()
        print(f"  Accuracy where factor kept:  {factor_kept_correct:.4f}")
    
    # === WHY >50% ANALYSIS ===
    print(f"\n🎯 WHY WE GET >50% ACCURACY:")
    
    # Check ground truth distributions
    factor_gt_dist = [(factor_gt == i).mean() for i in [0, 1]]
    liouville_gt_dist = [(liouville_gt == i).mean() for i in [0, 1]]
    
    print(f"  Factor ground truth:    {factor_gt_dist[0]:.3f} black, {factor_gt_dist[1]:.3f} white")
    print(f"  Liouville ground truth: {liouville_gt_dist[0]:.3f} black, {liouville_gt_dist[1]:.3f} white")
    
    # Check how often factor prediction matches liouville ground truth
    factor_liouville_match = (factor_pred == liouville_gt).mean()
    print(f"  Factor→Liouville match: {factor_liouville_match:.4f} ({factor_liouville_match*100:.2f}%)")
    
    # Show the key insight
    print(f"\n💡 KEY INSIGHT:")
    if factor_liouville_match > 0.5:
        print(f"  ✅ Factor predictions match Liouville ground truth {factor_liouville_match*100:.1f}% of the time!")
        print(f"  ✅ This is WHY we get >50% - the factor head is accidentally good at Liouville!")
        print(f"  ✅ The broken difference head can't destroy this completely.")
    else:
        print(f"  🤔 Factor predictions only match Liouville {factor_liouville_match*100:.1f}% of the time")
        print(f"  🤔 The >50% must come from some other mechanism...")
    
    # === DETAILED BREAKDOWN ===
    print(f"\n📋 DETAILED BREAKDOWN:")
    
    # Cases where factor prediction is correct for Liouville
    factor_correct_for_liouville = (factor_pred == liouville_gt)
    factor_correct_count = factor_correct_for_liouville.sum()
    
    # Cases where difference correction helps
    diff_helps = (liouville_pred == liouville_gt) & (factor_pred != liouville_gt)
    diff_helps_count = diff_helps.sum()
    
    # Cases where difference correction hurts
    diff_hurts = (liouville_pred != liouville_gt) & (factor_pred == liouville_gt)
    diff_hurts_count = diff_hurts.sum()
    
    print(f"  Factor correct for Liouville: {factor_correct_count:,} pixels ({factor_correct_count/len(factor_pred)*100:.1f}%)")
    print(f"  Difference helps:             {diff_helps_count:,} pixels ({diff_helps_count/len(factor_pred)*100:.1f}%)")
    print(f"  Difference hurts:             {diff_hurts_count:,} pixels ({diff_hurts_count/len(factor_pred)*100:.1f}%)")
    
    net_diff_contribution = diff_helps_count - diff_hurts_count
    print(f"  Net difference contribution:  {net_diff_contribution:+,} pixels ({net_diff_contribution/len(factor_pred)*100:+.1f}%)")

if __name__ == '__main__':
    analyze_component_contributions()

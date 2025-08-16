"""
Visualization utilities for analyzing Ulam spirals and Liouville patterns.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.colors import LinearSegmentedColormap
import argparse
from ulam_spiral import UlamSpiral
import os


def create_spiral_visualizations(spiral_size: int = 1025, save_dir: str = 'visualizations'):
    """Create comprehensive visualizations of the Ulam spirals."""
    
    os.makedirs(save_dir, exist_ok=True)
    
    # Initialize spiral
    print("Generating Ulam spiral...")
    spiral = UlamSpiral(spiral_size)
    
    # Generate data
    factor_ulam = spiral.generate_factor_ulam()
    liouville_ulam = spiral.generate_liouville_ulam()
    difference = spiral.generate_difference()
    
    # 1. Factor Ulam visualization
    print("Creating Factor Ulam visualization...")
    fig, ax = plt.subplots(figsize=(12, 12))
    im = ax.imshow(factor_ulam, cmap='binary_r', interpolation='nearest')
    ax.set_title('Factor Ulam (Black = divisible by prime ≤ 29)', fontsize=14)
    ax.axis('off')
    
    # Add ring boundaries
    for radius_ratio in [0.7, 0.85]:
        circle = patches.Circle((spiral.center, spiral.center), 
                               radius_ratio * spiral.center,
                               fill=False, edgecolor='red', linewidth=2, alpha=0.5)
        ax.add_patch(circle)
    
    # Add legend for rings
    ax.text(0.02, 0.98, 'Red circles: Training (inner) / Validation (middle) / Test (outer)',
           transform=ax.transAxes, fontsize=10, verticalalignment='top',
           bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'factor_ulam.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    # 2. Liouville Ulam visualization
    print("Creating Liouville Ulam visualization...")
    fig, ax = plt.subplots(figsize=(12, 12))
    im = ax.imshow(liouville_ulam, cmap='binary_r', interpolation='nearest')
    ax.set_title('Liouville Ulam (Black = λ(n) = -1, White = λ(n) = +1)', fontsize=14)
    ax.axis('off')
    
    # Add ring boundaries
    for radius_ratio in [0.7, 0.85]:
        circle = patches.Circle((spiral.center, spiral.center), 
                               radius_ratio * spiral.center,
                               fill=False, edgecolor='red', linewidth=2, alpha=0.5)
        ax.add_patch(circle)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'liouville_ulam.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    # 3. Difference visualization with custom colormap
    print("Creating Difference visualization...")
    # Create custom colormap: -1 (black), 0 (red), +1 (white)
    colors = ['black', 'red', 'white']
    n_bins = 3
    cmap = LinearSegmentedColormap.from_list('difference', colors, N=n_bins)
    
    fig, ax = plt.subplots(figsize=(12, 12))
    im = ax.imshow(difference, cmap=cmap, vmin=-1, vmax=1, interpolation='nearest')
    ax.set_title('Difference D = L - F (Black=-1, Red=0, White=+1)', fontsize=14)
    ax.axis('off')
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, ticks=[-1, 0, 1])
    cbar.ax.set_yticklabels(['-1 (L<F)', '0 (L=F)', '+1 (L>F)'])
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'difference.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    # 4. Modular features visualization
    print("Creating modular features visualization...")
    primes = [3, 5, 7, 11]
    fig, axes = plt.subplots(2, 2, figsize=(12, 12))
    
    for i, p in enumerate(primes):
        ax = axes[i // 2, i % 2]
        phase = 2 * np.pi * spiral.spiral_map / p
        modular_feature = np.sin(phase)
        
        im = ax.imshow(modular_feature, cmap='RdBu_r', vmin=-1, vmax=1, interpolation='nearest')
        ax.set_title(f'sin(2π·n/{p}) - Modular clock for prime {p}', fontsize=12)
        ax.axis('off')
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'modular_features.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    # 5. Statistics visualization
    print("Creating statistics visualization...")
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Compute statistics by radius
    r = spiral.geometric_features['r']
    max_r = r.max()
    num_bins = 50
    radius_bins = np.linspace(0, max_r, num_bins)
    
    liouville_mean_by_radius = []
    factor_mean_by_radius = []
    diff_nonzero_by_radius = []
    
    for i in range(len(radius_bins) - 1):
        mask = (r >= radius_bins[i]) & (r < radius_bins[i+1])
        if mask.sum() > 0:
            liouville_mean_by_radius.append(liouville_ulam[mask].mean())
            factor_mean_by_radius.append(factor_ulam[mask].mean())
            diff_nonzero_by_radius.append((difference[mask] != 0).mean())
        else:
            liouville_mean_by_radius.append(0.5)
            factor_mean_by_radius.append(0.5)
            diff_nonzero_by_radius.append(0)
    
    # Plot statistics
    radius_centers = (radius_bins[:-1] + radius_bins[1:]) / 2
    
    axes[0, 0].plot(radius_centers, liouville_mean_by_radius, 'b-', linewidth=2)
    axes[0, 0].axhline(y=0.5, color='r', linestyle='--', alpha=0.5)
    axes[0, 0].set_xlabel('Radius')
    axes[0, 0].set_ylabel('Mean Liouville value')
    axes[0, 0].set_title('Liouville function by radius')
    axes[0, 0].grid(True, alpha=0.3)
    
    axes[0, 1].plot(radius_centers, factor_mean_by_radius, 'g-', linewidth=2)
    axes[0, 1].axhline(y=0.5, color='r', linestyle='--', alpha=0.5)
    axes[0, 1].set_xlabel('Radius')
    axes[0, 1].set_ylabel('Mean Factor value')
    axes[0, 1].set_title('Factor indicator by radius')
    axes[0, 1].grid(True, alpha=0.3)
    
    axes[1, 0].plot(radius_centers, diff_nonzero_by_radius, 'm-', linewidth=2)
    axes[1, 0].set_xlabel('Radius')
    axes[1, 0].set_ylabel('Fraction of D ≠ 0')
    axes[1, 0].set_title('Sparsity of difference signal')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Histogram of difference values - create separate bars for each value
    diff_flat = difference.flatten()
    values, counts = np.unique(diff_flat, return_counts=True)
    frequencies = counts / len(diff_flat)
    
    # Create bar chart instead of histogram for categorical data
    bar_colors = {-1: 'black', 0: 'red', 1: 'lightgray'}
    colors = [bar_colors.get(v, 'gray') for v in values]
    
    axes[1, 1].bar(values, frequencies, width=0.8, color=colors, edgecolor='black')
    axes[1, 1].set_xlabel('Difference value')
    axes[1, 1].set_ylabel('Frequency')
    axes[1, 1].set_title('Distribution of D = L - F')
    axes[1, 1].set_xticks([-1, 0, 1])
    axes[1, 1].set_xlim(-1.5, 1.5)
    axes[1, 1].grid(True, alpha=0.3)
    
    # Add statistics text
    total_pixels = spiral_size * spiral_size
    num_diff_neg = (difference == -1).sum()
    num_diff_zero = (difference == 0).sum()
    num_diff_pos = (difference == 1).sum()
    
    stats_text = f"Total pixels: {total_pixels:,}\n"
    stats_text += f"D = -1: {num_diff_neg:,} ({100*num_diff_neg/total_pixels:.1f}%)\n"
    stats_text += f"D = 0: {num_diff_zero:,} ({100*num_diff_zero/total_pixels:.1f}%)\n"
    stats_text += f"D = +1: {num_diff_pos:,} ({100*num_diff_pos/total_pixels:.1f}%)"
    
    axes[1, 1].text(0.55, 0.95, stats_text, transform=axes[1, 1].transAxes,
                   fontsize=10, verticalalignment='top',
                   bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'statistics.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    # 6. Comparison visualization
    print("Creating comparison visualization...")
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # Zoom into a smaller region for better visibility
    zoom_size = 200
    center = spiral_size // 2
    start = center - zoom_size // 2
    end = center + zoom_size // 2
    
    # Factor Ulam zoom
    axes[0].imshow(factor_ulam[start:end, start:end], cmap='binary_r', interpolation='nearest')
    axes[0].set_title('Factor Ulam (zoomed)', fontsize=12)
    axes[0].axis('off')
    
    # Liouville Ulam zoom
    axes[1].imshow(liouville_ulam[start:end, start:end], cmap='binary_r', interpolation='nearest')
    axes[1].set_title('Liouville Ulam (zoomed)', fontsize=12)
    axes[1].axis('off')
    
    # Difference zoom
    axes[2].imshow(difference[start:end, start:end], cmap=cmap, vmin=-1, vmax=1, interpolation='nearest')
    axes[2].set_title('Difference (zoomed)', fontsize=12)
    axes[2].axis('off')
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'comparison_zoom.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"\nVisualization complete! Files saved to {save_dir}/")
    print("\nGenerated files:")
    print("  - factor_ulam.png: Factor indicator spiral")
    print("  - liouville_ulam.png: Liouville function spiral")
    print("  - difference.png: Difference D = L - F")
    print("  - modular_features.png: Sample modular clock features")
    print("  - statistics.png: Statistical analysis")
    print("  - comparison_zoom.png: Zoomed comparison")


def main():
    parser = argparse.ArgumentParser(description='Visualize Ulam spirals and Liouville patterns')
    parser.add_argument('--size', type=int, default=1025, help='Size of Ulam spiral')
    parser.add_argument('--save-dir', type=str, default='visualizations', 
                       help='Directory to save visualizations')
    
    args = parser.parse_args()
    
    create_spiral_visualizations(args.size, args.save_dir)


if __name__ == '__main__':
    main() 
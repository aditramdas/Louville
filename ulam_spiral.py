"""
Ulam spiral generation and visualization utilities.
"""

import numpy as np
import torch
from typing import Tuple, Optional, Dict
import matplotlib.pyplot as plt
from number_theory import get_number_theory


class UlamSpiral:
    """Generate and manipulate Ulam spirals."""
    
    def __init__(self, size: int = 1025, center_value: int = 1):
        """
        Initialize Ulam spiral.
        
        Args:
            size: Size of the square spiral (should be odd for centered spiral)
            center_value: Starting value at the center of the spiral
        """
        assert size % 2 == 1, "Size should be odd for centered spiral"
        self.size = size
        self.center_value = center_value
        self.center = size // 2
        
        # Create spiral map: pixel -> integer
        self.spiral_map = self._generate_spiral_map()
        
        # Precompute geometric features
        self.geometric_features = self._compute_geometric_features()
        
        # Number theory utilities
        self.nt = get_number_theory(center_value + size * size)
        
    def _generate_spiral_map(self) -> np.ndarray:
        """Generate the Ulam spiral mapping."""
        spiral = np.zeros((self.size, self.size), dtype=np.int32)
        
        # Start from center
        x, y = self.center, self.center
        n = self.center_value
        spiral[y, x] = n
        n += 1
        
        # Spiral outward: right, up, left, down
        dx = [1, 0, -1, 0]
        dy = [0, -1, 0, 1]
        
        steps = 1
        direction = 0
        
        while n <= self.center_value + self.size * self.size:
            for _ in range(2):  # Two sides per step size
                for _ in range(steps):
                    if n > self.center_value + self.size * self.size:
                        break
                    x += dx[direction]
                    y += dy[direction]
                    if 0 <= x < self.size and 0 <= y < self.size:
                        spiral[y, x] = n
                    n += 1
                direction = (direction + 1) % 4
                if n > self.center_value + self.size * self.size:
                    break
            steps += 1
            
        return spiral
    
    def _compute_geometric_features(self) -> Dict[str, np.ndarray]:
        """Compute geometric features for each pixel."""
        features = {}
        
        # Create coordinate grids
        y_grid, x_grid = np.meshgrid(
            np.arange(self.size), 
            np.arange(self.size), 
            indexing='ij'
        )
        
        # Normalize to [-1, 1]
        features['x'] = (x_grid - self.center) / self.center
        features['y'] = (y_grid - self.center) / self.center
        
        # Radius and angle
        features['r'] = np.sqrt(features['x']**2 + features['y']**2)
        features['theta'] = np.arctan2(features['y'], features['x'])
        
        # Additional features
        features['sin_theta'] = np.sin(features['theta'])
        features['cos_theta'] = np.cos(features['theta'])
        features['log_r'] = np.log1p(features['r'])
        
        return features
    
    def compute_modular_features(self, primes: list = None) -> np.ndarray:
        """
        Compute modular clock features for given primes.
        
        Args:
            primes: List of primes to use (default: primes up to 29)
            
        Returns:
            Array of shape (2*len(primes), size, size) with sin/cos features
        """
        if primes is None:
            primes = [3, 5, 7, 11, 13, 17, 19, 23, 29]
            
        features = []
        for p in primes:
            # sin(2π·n/p) and cos(2π·n/p)
            phase = 2 * np.pi * self.spiral_map / p
            features.append(np.sin(phase))
            features.append(np.cos(phase))
            
        return np.stack(features, axis=0)
    
    def generate_factor_ulam(self, bound: int = 29) -> np.ndarray:
        """
        Generate Factor Ulam: F(n) = 0 if n divisible by prime <= bound, else 1.
        """
        factor_ulam = np.zeros((self.size, self.size), dtype=np.float32)
        
        for y in range(self.size):
            for x in range(self.size):
                n = self.spiral_map[y, x]
                if n > 0:
                    factor_ulam[y, x] = self.nt.factor_indicator(n, bound)
                    
        return factor_ulam
    
    def generate_liouville_ulam(self) -> np.ndarray:
        """
        Generate Liouville Ulam: map λ(n)=+1 -> 1, λ(n)=-1 -> 0.
        """
        liouville_ulam = np.zeros((self.size, self.size), dtype=np.float32)
        
        for y in range(self.size):
            for x in range(self.size):
                n = self.spiral_map[y, x]
                if n > 0:
                    lambda_n = self.nt.liouville(n)
                    liouville_ulam[y, x] = 1 if lambda_n == 1 else 0
                    
        return liouville_ulam
    
    def generate_difference(self, bound: int = 29) -> np.ndarray:
        """
        Generate Difference: D = L - F ∈ {-1, 0, +1}.
        """
        difference = np.zeros((self.size, self.size), dtype=np.float32)
        
        for y in range(self.size):
            for x in range(self.size):
                n = self.spiral_map[y, x]
                if n > 0:
                    difference[y, x] = self.nt.compute_difference(n, bound)
                    
        return difference
    
    def get_ring_mask(self, inner_radius_ratio: float, outer_radius_ratio: float) -> np.ndarray:
        """
        Get boolean mask for pixels within a ring defined by radius ratios.
        
        Args:
            inner_radius_ratio: Inner radius as fraction of max radius (0-1)
            outer_radius_ratio: Outer radius as fraction of max radius (0-1)
            
        Returns:
            Boolean mask of shape (size, size)
        """
        r = self.geometric_features['r']
        max_r = r.max()
        return (r >= inner_radius_ratio * max_r) & (r <= outer_radius_ratio * max_r)
    
    def visualize(self, data: np.ndarray, title: str = "", cmap: str = 'binary', 
                  mask: Optional[np.ndarray] = None):
        """Visualize spiral data."""
        fig, ax = plt.subplots(figsize=(10, 10))
        
        display_data = data.copy()
        if mask is not None:
            # Highlight masked region
            display_data = np.ma.masked_where(mask, display_data)
            
        im = ax.imshow(display_data, cmap=cmap, interpolation='nearest')
        
        if mask is not None:
            # Show mask boundary
            ax.imshow(mask, cmap='Reds', alpha=0.3, interpolation='nearest')
            
        ax.set_title(title)
        ax.axis('off')
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        plt.tight_layout()
        return fig
    
    def get_all_features(self, primes: list = None) -> torch.Tensor:
        """
        Get all features stacked as tensor.
        
        Returns:
            Tensor of shape (C, H, W) where C = 8 + 2*len(primes)
        """
        if primes is None:
            primes = [3, 5, 7, 11, 13, 17, 19, 23, 29]
            
        features = []
        
        # Geometric features (6 channels)
        for key in ['x', 'y', 'r', 'sin_theta', 'cos_theta', 'log_r']:
            features.append(self.geometric_features[key])
            
        # Modular features (2*len(primes) channels)
        modular = self.compute_modular_features(primes)
        for i in range(modular.shape[0]):
            features.append(modular[i])
            
        return torch.tensor(np.stack(features, axis=0), dtype=torch.float32) 
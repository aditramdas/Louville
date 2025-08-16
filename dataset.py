"""
Dataset class for Liouville function prediction with various masking strategies.
"""

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
import numpy as np
from typing import Dict, Tuple, Optional, List
from ulam_spiral import UlamSpiral


class MaskGenerator:
    """Generate various types of masks for training."""
    
    def __init__(self, size: int = 1025):
        self.size = size
        
    def generate_rectangular_mask(self, min_size: int, max_size: int) -> np.ndarray:
        """Generate a random rectangular mask."""
        mask = np.zeros((self.size, self.size), dtype=bool)
        
        h = np.random.randint(min_size, max_size + 1)
        w = np.random.randint(min_size, max_size + 1)
        
        y = np.random.randint(0, max(1, self.size - h))
        x = np.random.randint(0, max(1, self.size - w))
        
        mask[y:y+h, x:x+w] = True
        return mask
    
    def generate_strip_mask(self, orientation: str = 'horizontal', 
                           thickness: int = 3) -> np.ndarray:
        """Generate a thin strip mask (for row/column prediction)."""
        mask = np.zeros((self.size, self.size), dtype=bool)
        
        if orientation == 'horizontal':
            # Long thin horizontal strip
            h = thickness
            w = np.random.randint(self.size // 2, self.size)
            y = np.random.randint(0, max(1, self.size - h))
            x = np.random.randint(0, max(1, self.size - w))
            mask[y:y+h, x:x+w] = True
        else:
            # Long thin vertical strip
            h = np.random.randint(self.size // 2, self.size)
            w = thickness
            y = np.random.randint(0, max(1, self.size - h))
            x = np.random.randint(0, max(1, self.size - w))
            mask[y:y+h, x:x+w] = True
            
        return mask
    
    def generate_scattered_mask(self, density: float = 0.15) -> np.ndarray:
        """Generate scattered random mask."""
        return np.random.random((self.size, self.size)) < density
    
    def generate_mixed_mask(self, mask_config: Dict[str, float]) -> np.ndarray:
        """
        Generate mask based on configured probabilities.
        
        Args:
            mask_config: Dict with mask types and their probabilities
                e.g., {'small_rect': 0.4, 'large_rect': 0.3, 'strip': 0.3}
        """
        rand = np.random.random()
        cumsum = 0
        
        for mask_type, prob in mask_config.items():
            cumsum += prob
            if rand < cumsum:
                if mask_type == 'small_rect':
                    return self.generate_rectangular_mask(20, 100)
                elif mask_type == 'medium_rect':
                    return self.generate_rectangular_mask(100, 200)
                elif mask_type == 'large_rect':
                    return self.generate_rectangular_mask(200, 400)
                elif mask_type == 'strip_h':
                    return self.generate_strip_mask('horizontal', 
                                                   np.random.randint(2, 6))
                elif mask_type == 'strip_v':
                    return self.generate_strip_mask('vertical', 
                                                   np.random.randint(2, 6))
                elif mask_type == 'scattered':
                    return self.generate_scattered_mask(np.random.uniform(0.1, 0.25))
                    
        # Default to small rectangle
        return self.generate_rectangular_mask(20, 100)


class LiouvilleDataset(Dataset):
    """Dataset for Liouville function prediction."""
    
    def __init__(self, 
                 spiral_size: int = 1025,
                 stage: str = 'factor',  # 'factor' or 'difference'
                 mask_config: Optional[Dict[str, float]] = None,
                 train_ring: Tuple[float, float] = (0.0, 0.7),
                 primes: Optional[List[int]] = None,
                 prime_bound: int = 29,
                 augment: bool = True):
        """
        Initialize dataset.
        
        Args:
            spiral_size: Size of Ulam spiral
            stage: Training stage ('factor' or 'difference')
            mask_config: Mask type probabilities
            train_ring: (inner_ratio, outer_ratio) for training region
            primes: List of primes for modular features
            prime_bound: Bound for factor indicator
            augment: Whether to apply data augmentation
        """
        self.spiral_size = spiral_size
        self.stage = stage
        self.train_ring = train_ring
        self.augment = augment
        self.prime_bound = prime_bound
        
        # Default mask configuration
        if mask_config is None:
            mask_config = {
                'small_rect': 0.40,
                'large_rect': 0.30,
                'strip_h': 0.15,
                'strip_v': 0.15
            }
        self.mask_config = mask_config
        
        # Initialize spiral
        self.spiral = UlamSpiral(spiral_size)
        self.mask_gen = MaskGenerator(spiral_size)
        
        # Precompute data
        self.factor_ulam = self.spiral.generate_factor_ulam(prime_bound)
        self.liouville_ulam = self.spiral.generate_liouville_ulam()
        self.difference = self.spiral.generate_difference(prime_bound)
        
        # Get features
        self.features = self.spiral.get_all_features(primes)
        
        # Get ring mask for training region
        self.train_ring_mask = self.spiral.get_ring_mask(*train_ring)
        
    def __len__(self):
        # Virtual dataset - generate samples on the fly
        return 1000  # Samples per epoch
    
    def __getitem__(self, idx) -> Dict[str, torch.Tensor]:
        """Get a training sample."""
        
        # Generate mask
        hole_mask = self.mask_gen.generate_mixed_mask(self.mask_config)
        
        # Convert to tensors
        hole_mask_tensor = torch.tensor(hole_mask, dtype=torch.float32)
        train_mask_tensor = torch.tensor(self.train_ring_mask, dtype=torch.float32)
        
        if self.stage == 'factor':
            # Stage 1: Factor prediction
            image = torch.tensor(self.factor_ulam, dtype=torch.float32).unsqueeze(0)
            
            # Mask the image
            masked_image = image * (1 - hole_mask_tensor.unsqueeze(0))
            
            # Stack inputs: [masked_image, mask, features]
            inputs = torch.cat([
                masked_image,
                hole_mask_tensor.unsqueeze(0),
                self.features
            ], dim=0)
            
            targets = {
                'factor': image.squeeze(0),
                'liouville': torch.tensor(self.liouville_ulam, dtype=torch.float32),
                'difference': torch.tensor(self.difference, dtype=torch.float32)
            }
            
        else:  # stage == 'difference'
            # Stage 2: Difference prediction
            # Map difference to [0, 1]: -1→0.0, 0→0.5, +1→1.0
            diff_normalized = (self.difference + 1) / 2.0
            image = torch.tensor(diff_normalized, dtype=torch.float32).unsqueeze(0)
            
            # Mask the image
            masked_image = image * (1 - hole_mask_tensor.unsqueeze(0))
            
            # Stack inputs
            inputs = torch.cat([
                masked_image,
                hole_mask_tensor.unsqueeze(0),
                self.features
            ], dim=0)
            
            # For difference, we need binary targets where D != 0
            # D = +1 -> target = 1, D = -1 -> target = 0
            diff_targets = torch.zeros_like(torch.tensor(self.difference))
            diff_targets[self.difference == 1] = 1.0
            diff_targets[self.difference == -1] = 0.0
            
            targets = {
                'factor': torch.tensor(self.factor_ulam, dtype=torch.float32),
                'difference': diff_targets,
                'difference_mask': torch.tensor(self.difference != 0, dtype=torch.float32),
                'liouville': torch.tensor(self.liouville_ulam, dtype=torch.float32)
            }
        
        # Apply augmentation if enabled
        if self.augment and np.random.random() < 0.5:
            # Random rotation (90 degree increments)
            k = np.random.randint(0, 4)
            if k > 0:
                inputs = torch.rot90(inputs, k, dims=[1, 2])
                for key in targets:
                    if targets[key].dim() == 2:
                        targets[key] = torch.rot90(targets[key], k, dims=[0, 1])
                hole_mask_tensor = torch.rot90(hole_mask_tensor, k, dims=[0, 1])
                train_mask_tensor = torch.rot90(train_mask_tensor, k, dims=[0, 1])
        
        return {
            'inputs': inputs,
            'targets': targets,
            'hole_mask': hole_mask_tensor,
            'train_mask': train_mask_tensor
        }


def create_dataloaders(batch_size: int = 4,
                       num_workers: int = 2,
                       stage: str = 'factor',
                       mask_config: Optional[Dict] = None):
    """Create train/val/test dataloaders."""
    
    # Training dataset (inner rings)
    train_dataset = LiouvilleDataset(
        stage=stage,
        mask_config=mask_config,
        train_ring=(0.0, 0.7),
        augment=True
    )
    
    # Validation dataset (middle ring)
    val_dataset = LiouvilleDataset(
        stage=stage,
        mask_config=mask_config,
        train_ring=(0.7, 0.85),
        augment=False
    )
    
    # Test dataset (outer ring + different spiral)
    test_dataset = LiouvilleDataset(
        stage=stage,
        mask_config=mask_config,
        train_ring=(0.85, 1.0),
        augment=False
    )
    
    train_loader = torch.utils.data.DataLoader(
        train_dataset, 
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader, test_loader 
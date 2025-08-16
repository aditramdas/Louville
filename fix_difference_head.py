"""
Script to fix the difference head architecture for 3-class prediction.
"""

import torch
import torch.nn as nn
from models import UNetWithHeads
import argparse

class FixedUNetWithHeads(UNetWithHeads):
    """Modified U-Net with 3-class difference head."""
    
    def __init__(self, input_channels, base_channels, num_classes=1):
        super().__init__(input_channels, base_channels, num_classes)
        
        # Replace the difference head with 3-class output
        self.difference_head = nn.Sequential(
            nn.Conv2d(base_channels, base_channels // 2, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels // 2, 3, 1)  # 3 classes: -1, 0, +1
        )
    
    def forward(self, x):
        # Use parent's encoder-decoder
        features = self.encoder(x)
        x = self.bottleneck(features[-1])
        x = self.decoder(x, features)
        
        # Multiple heads
        factor_out = self.factor_head(x)
        difference_out = self.difference_head(x)  # Now 3 classes
        confidence_out = self.confidence_head(x)
        
        return {
            'factor': factor_out,
            'difference': difference_out,  # Shape: [B, 3, H, W]
            'confidence': confidence_out
        }

def convert_checkpoint(old_checkpoint_path, new_checkpoint_path):
    """Convert old 2-class checkpoint to new 3-class format."""
    
    # Load old checkpoint
    checkpoint = torch.load(old_checkpoint_path, map_location='cpu')
    old_state_dict = checkpoint['model_state_dict']
    
    # Create new model
    new_model = FixedUNetWithHeads(26, 64)
    new_state_dict = new_model.state_dict()
    
    # Copy all weights except difference head
    for key in old_state_dict:
        if 'difference_head' not in key:
            if key in new_state_dict:
                new_state_dict[key] = old_state_dict[key]
                print(f"✓ Copied {key}")
            else:
                print(f"⚠ Skipped {key} (not in new model)")
    
    # Initialize new difference head randomly
    print("🔄 Initializing new 3-class difference head randomly")
    # (The new difference head weights are already randomly initialized)
    
    # Save new checkpoint
    new_checkpoint = {
        'model_state_dict': new_state_dict,
        'epoch': checkpoint.get('epoch', 0),
        'optimizer_state_dict': checkpoint.get('optimizer_state_dict'),
        'scheduler_state_dict': checkpoint.get('scheduler_state_dict'),
        'train_loss': checkpoint.get('train_loss'),
        'val_loss': checkpoint.get('val_loss'),
        'conversion_note': 'Converted from 2-class to 3-class difference head'
    }
    
    torch.save(new_checkpoint, new_checkpoint_path)
    print(f"✓ Saved converted checkpoint to {new_checkpoint_path}")
    
    return new_checkpoint_path

def create_fixed_model(input_channels=26, base_channels=64):
    """Create the fixed model with 3-class difference head."""
    return FixedUNetWithHeads(input_channels, base_channels)

def main():
    parser = argparse.ArgumentParser(description='Fix difference head architecture')
    parser.add_argument('--input-checkpoint', type=str, required=True, 
                       help='Path to existing checkpoint')
    parser.add_argument('--output-checkpoint', type=str, default='checkpoints/fixed_model.pth',
                       help='Path to save fixed checkpoint')
    
    args = parser.parse_args()
    
    print("🔧 Converting checkpoint to 3-class difference head...")
    
    try:
        new_checkpoint_path = convert_checkpoint(args.input_checkpoint, args.output_checkpoint)
        
        # Test loading the new model
        model = create_fixed_model()
        checkpoint = torch.load(new_checkpoint_path, map_location='cpu')
        model.load_state_dict(checkpoint['model_state_dict'])
        
        print("✅ Conversion successful!")
        print(f"   Input: {args.input_checkpoint}")
        print(f"   Output: {new_checkpoint_path}")
        print("\n📝 Next steps:")
        print("1. Retrain the difference head with 3-class labels")
        print("2. Use cross-entropy loss instead of BCE for difference head")
        print("3. Update inference logic to handle 3-class output")
        
        # Show model summary
        x = torch.randn(1, 26, 128, 128)
        with torch.no_grad():
            output = model(x)
            print(f"\n🔍 Model output shapes:")
            for key, tensor in output.items():
                print(f"   {key}: {list(tensor.shape)}")
        
    except Exception as e:
        print(f"❌ Error during conversion: {e}")
        return 1
    
    return 0

if __name__ == '__main__':
    exit(main()) 
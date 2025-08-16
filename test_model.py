# test_current_model.py
import torch
from models import create_model

model = create_model('unet', 26, 64)
x = torch.randn(1, 26, 128, 128)
output = model(x)

print("Current model architecture:")
print(f"Factor shape: {output['factor'].shape}")      
print(f"Difference shape: {output['difference'].shape}")  
print(f"Confidence shape: {output['confidence'].shape}")

if output['difference'].shape[1] == 3:
    print("✅ Architecture is CORRECT - 3-class difference head!")
else:
    print("❌ Architecture still broken")
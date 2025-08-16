"""
Check GPU memory and test model memory requirements.
"""

import torch
import gc
import os

def check_gpu():
    """Check GPU availability and memory."""
    print("="*50)
    print("GPU INFORMATION")
    print("="*50)
    
    if not torch.cuda.is_available():
        print("❌ CUDA is not available!")
        return
    
    # GPU info
    gpu_count = torch.cuda.device_count()
    print(f"✓ Number of GPUs: {gpu_count}")
    
    for i in range(gpu_count):
        props = torch.cuda.get_device_properties(i)
        print(f"\nGPU {i}: {props.name}")
        print(f"  Total Memory: {props.total_memory / 1e9:.2f} GB")
        
        # Current memory usage
        allocated = torch.cuda.memory_allocated(i) / 1e9
        reserved = torch.cuda.memory_reserved(i) / 1e9
        free = (props.total_memory - torch.cuda.memory_reserved(i)) / 1e9
        
        print(f"  Allocated: {allocated:.2f} GB")
        print(f"  Reserved: {reserved:.2f} GB")
        print(f"  Free: {free:.2f} GB")
    
    # Check if other processes are using GPU
    print("\n" + "="*50)
    print("MEMORY USAGE BY PROCESS")
    print("="*50)
    
    try:
        import subprocess
        result = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits'], 
                              capture_output=True, text=True)
        if result.stdout:
            print("Other processes using GPU:")
            print(result.stdout)
        else:
            print("No other processes using GPU")
    except:
        print("Could not query nvidia-smi")
    
    # Test model memory requirements
    print("\n" + "="*50)
    print("TESTING MODEL MEMORY REQUIREMENTS")
    print("="*50)
    
    from models import create_model
    
    device = torch.device('cuda')
    
    # Clear cache
    torch.cuda.empty_cache()
    gc.collect()
    
    test_configs = [
        (1, 32),  # batch_size, base_channels
        (1, 48),
        (1, 64),
        (2, 64),
        (4, 64),
    ]
    
    for batch_size, base_channels in test_configs:
        torch.cuda.empty_cache()
        gc.collect()
        
        try:
            # Create model
            model = create_model('unet', 26, base_channels).to(device)
            
            # Create dummy input
            x = torch.randn(batch_size, 26, 1025, 1025).to(device)
            
            # Forward pass
            with torch.no_grad():
                _ = model(x)
            
            # Check memory
            allocated = torch.cuda.memory_allocated() / 1e9
            reserved = torch.cuda.memory_reserved() / 1e9
            
            print(f"\nBatch={batch_size}, Channels={base_channels}:")
            print(f"  ✓ Forward pass successful")
            print(f"  Memory allocated: {allocated:.2f} GB")
            print(f"  Memory reserved: {reserved:.2f} GB")
            
            # Clean up
            del model, x
            torch.cuda.empty_cache()
            
        except torch.cuda.OutOfMemoryError as e:
            print(f"\nBatch={batch_size}, Channels={base_channels}:")
            print(f"  ❌ Out of memory!")
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"\nBatch={batch_size}, Channels={base_channels}:")
            print(f"  ❌ Error: {e}")
            torch.cuda.empty_cache()
    
    # Recommendations
    print("\n" + "="*50)
    print("RECOMMENDATIONS")
    print("="*50)
    
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        total_memory = props.total_memory / 1e9
        
        if total_memory >= 24:
            print("✓ You have a 24GB+ GPU. You should be able to run:")
            print("  - Batch size 4-8 with base_channels=64")
            print("  - Batch size 2-4 with base_channels=80")
        elif total_memory >= 16:
            print("✓ You have a 16GB GPU. You should be able to run:")
            print("  - Batch size 4 with base_channels=64")
            print("  - Batch size 2 with base_channels=80")
        elif total_memory >= 8:
            print("⚠ You have an 8GB GPU. Recommended settings:")
            print("  - Batch size 2 with base_channels=64")
            print("  - Batch size 1 with base_channels=80")
        else:
            print("⚠ Limited GPU memory. Recommended settings:")
            print("  - Batch size 1 with base_channels=48")
            print("  - Consider using mixed precision training")

if __name__ == '__main__':
    check_gpu() 
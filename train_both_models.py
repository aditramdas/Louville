#!/usr/bin/env python3
"""
Script to train both Factor and Difference models sequentially.
"""

import os
import subprocess
import argparse
import time


def run_command(command, description):
    """Run a command and handle errors."""
    print(f"\n{'='*60}")
    print(f"🚀 {description}")
    print(f"{'='*60}")
    print(f"Command: {command}")
    
    start_time = time.time()
    
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print("✅ Command completed successfully!")
        print(f"⏱️  Time taken: {time.time() - start_time:.2f} seconds")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Command failed with exit code {e.returncode}")
        print(f"Error output: {e.stderr}")
        return False


def main():
    parser = argparse.ArgumentParser(description='Train both Factor and Difference models')
    parser.add_argument('--factor-epochs', type=int, default=20, help='Epochs for Factor training')
    parser.add_argument('--difference-epochs', type=int, default=20, help='Epochs for Difference training')
    parser.add_argument('--batch-size', type=int, default=4, help='Batch size for training')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--base-channels', type=int, default=64, help='Base channels')
    parser.add_argument('--device', type=str, default='cuda', help='Device to use')
    parser.add_argument('--mixed-precision', action='store_true', help='Use mixed precision')
    parser.add_argument('--gradient-accumulation', type=int, default=1, help='Gradient accumulation steps')
    parser.add_argument('--use-wandb', action='store_true', help='Use Weights & Biases')
    parser.add_argument('--checkpoint-dir', type=str, default='checkpoints', help='Checkpoint directory')
    
    args = parser.parse_args()
    
    print("🎯 Training Both Models Sequentially")
    print(f"📁 Checkpoint directory: {args.checkpoint_dir}")
    print(f"🔧 Base channels: {args.base_channels}")
    print(f"📊 Batch size: {args.batch_size}")
    print(f"📈 Learning rate: {args.lr}")
    print(f"⚡ Mixed precision: {args.mixed_precision}")
    print(f"🔄 Gradient accumulation: {args.gradient_accumulation}")
    
    # Create checkpoint directory
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    
    # Build commands
    factor_cmd = f"python train_factor_only.py " \
                 f"--epochs {args.factor_epochs} " \
                 f"--batch-size {args.batch_size} " \
                 f"--lr {args.lr} " \
                 f"--base-channels {args.base_channels} " \
                 f"--device {args.device} " \
                 f"--checkpoint-dir {args.checkpoint_dir}"
    
    if args.mixed_precision:
        factor_cmd += " --mixed-precision"
    
    if args.gradient_accumulation > 1:
        factor_cmd += f" --gradient-accumulation {args.gradient_accumulation}"
    
    if args.use_wandb:
        factor_cmd += " --use-wandb"
    
    difference_cmd = f"python train_difference_only.py " \
                    f"--epochs {args.difference_epochs} " \
                    f"--batch-size {args.batch_size} " \
                    f"--lr {args.lr} " \
                    f"--base-channels {args.base_channels} " \
                    f"--device {args.device} " \
                    f"--checkpoint-dir {args.checkpoint_dir}"
    
    if args.mixed_precision:
        difference_cmd += " --mixed-precision"
    
    if args.gradient_accumulation > 1:
        difference_cmd += f" --gradient-accumulation {args.gradient_accumulation}"
    
    if args.use_wandb:
        difference_cmd += " --use-wandb"
    
    # Train Factor model first
    print(f"\n🎯 Step 1: Training Factor Model ({args.factor_epochs} epochs)")
    factor_success = run_command(factor_cmd, "Training Factor Model")
    
    if not factor_success:
        print("❌ Factor training failed! Stopping.")
        return
    
    # Train Difference model second
    print(f"\n🎯 Step 2: Training Difference Model ({args.difference_epochs} epochs)")
    difference_success = run_command(difference_cmd, "Training Difference Model")
    
    if not difference_success:
        print("❌ Difference training failed! Stopping.")
        return
    
    # Both models trained successfully
    print(f"\n🎉 Both models trained successfully!")
    print(f"📁 Checkpoints saved in: {args.checkpoint_dir}")
    
    # List available checkpoints
    print(f"\n📋 Available checkpoints:")
    factor_checkpoints = [f for f in os.listdir(args.checkpoint_dir) if f.startswith('factor_')]
    difference_checkpoints = [f for f in os.listdir(args.checkpoint_dir) if f.startswith('difference_')]
    
    if factor_checkpoints:
        print(f"   Factor: {', '.join(sorted(factor_checkpoints))}")
    
    if difference_checkpoints:
        print(f"   Difference: {', '.join(sorted(difference_checkpoints))}")
    
    # Suggest next steps
    print(f"\n🚀 Next steps:")
    print(f"   1. Test combined model:")
    print(f"      python combine_predictions.py --factor-checkpoint checkpoints/factor_best.pth --difference-checkpoint checkpoints/difference_best.pth --visualize")
    print(f"   2. Evaluate individual models:")
    print(f"      python factor_only_inference.py --checkpoint checkpoints/factor_best.pth")
    print(f"      python check_difference_performance.py --checkpoint checkpoints/difference_best.pth")
    
    print(f"\n✅ Training sequence completed!")


if __name__ == '__main__':
    main()

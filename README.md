# Liouville Function Prediction using Visual Patterns

This implementation predicts the Liouville function values by leveraging visual patterns in Ulam spirals. The approach transforms the seemingly random Liouville sequence into 2D spatial patterns where neural networks can find structure.

## Key Innovation

The system uses a decomposition strategy:

- **Factor Ulam (F)**: Predictable pattern based on divisibility by small primes
- **Difference (D = L - F)**: Residual signal that captures remaining patterns
- **Confidence Gating**: Learns when to trust the difference prediction

By combining these components with modular arithmetic features (sin/cos of n/p for small primes), the model can achieve >50% accuracy on the Liouville function.

## Installation

```bash
# Install dependencies
pip install -r requirements.txt

# Optional: Install and setup Weights & Biases for experiment tracking
pip install wandb
wandb login
```

## Quick Start

### 1. Visualize the Spirals

```bash
python visualize.py --size 1025 --save-dir visualizations
```

This creates visualizations of:

- Factor Ulam spiral (divisibility patterns)
- Liouville Ulam spiral (target function)
- Difference spiral (residual signal)
- Modular features (periodic patterns)
- Statistical analysis

### 2. Train the Model

```bash
# Basic training
python train.py --batch-size 4 --epochs-stage1 20 --epochs-stage2 30

# With Weights & Biases logging
python train.py --batch-size 4 --epochs-stage1 20 --epochs-stage2 30 --use-wandb

# Memory-optimized training (for GPUs with memory issues)
python train_optimized.py --batch-size 2 --gradient-accumulation 2 --mixed-precision

# Check GPU memory before training
python check_gpu.py
```

The training follows a two-stage approach:

- **Stage 1**: Pretrain Factor head (easier task)
- **Stage 2**: Fine-tune Difference + Confidence heads (harder task)

Training parameters:

- `--batch-size`: Batch size (default: 4, reduce if OOM)
- `--epochs-stage1`: Epochs for Factor pretraining (default: 20)
- `--epochs-stage2`: Epochs for Difference fine-tuning (default: 30)
- `--lr-stage1`: Learning rate for stage 1 (default: 2e-4)
- `--lr-stage2`: Learning rate for stage 2 (default: 5e-5)
- `--base-channels`: Base channels for U-Net (default: 64)

### 3. Evaluate the Model

```bash
python inference.py --checkpoint checkpoints/difference_epoch_best.pth \
                   --num-samples 100 --visualize
```

This will:

- Evaluate accuracy on test set (outer ring, 85-100% radius)
- Compute Wilson confidence intervals
- Create prediction visualizations
- Report whether >50% accuracy is achieved

## Architecture

### U-Net with Three Heads

```
Input: [masked_image, mask, geometric_features, modular_features]
  ↓
U-Net Encoder (3 downsample blocks)
  ↓
Dilated Bottleneck (larger receptive field)
  ↓
U-Net Decoder (3 upsample blocks + skip connections)
  ↓
Three Heads:
  - Factor Head → P(divisible by prime ≤ 29)
  - Difference Head → P(L ≠ F | D ≠ 0)
  - Confidence Head → P(Difference prediction is correct)
```

### Features (26 channels total)

- **Image**: Masked Factor or Difference image (1 channel)
- **Mask**: Hole indicator (1 channel)
- **Geometric**: x, y, r, sin(θ), cos(θ), log(r) (6 channels)
- **Modular**: sin(2π·n/p), cos(2π·n/p) for p ∈ {3,5,7,11,13,17,19,23,29} (18 channels)

## Key Components

### Files

- `number_theory.py`: Liouville function and prime factorization
- `ulam_spiral.py`: Spiral generation and feature extraction
- `dataset.py`: Data loading with various masking strategies
- `models.py`: U-Net architecture with three prediction heads
- `train.py`: Two-stage training pipeline
- `inference.py`: Evaluation and visualization
- `visualize.py`: Spiral visualization utilities

### Masking Strategies

- **Small rectangles** (40%): 20-100 pixels
- **Large rectangles** (30%): 200-400 pixels
- **Horizontal strips** (15%): Thin, long masks
- **Vertical strips** (15%): Thin, tall masks

### Training Strategy

1. **Pretrain Factor head**: Learn to continue divisibility patterns
2. **Fine-tune all heads**: Learn residual patterns with confidence gating
3. **Ring-based splits**: Train on inner 70%, validate on 70-85%, test on 85-100%

## Memory Optimization for 24GB GPUs

If you're having memory issues even with a 24GB GPU, use these techniques:

### 1. Check GPU Memory Usage

```bash
python check_gpu.py
```

This will show:

- Current GPU memory usage
- Other processes using GPU
- Maximum batch size your GPU can handle

### 2. Use Mixed Precision Training

```bash
# Reduces memory usage by ~40-50%
python train_optimized.py --batch-size 4 --mixed-precision
```

### 3. Gradient Accumulation

```bash
# Simulates batch_size=8 using batch_size=2
python train_optimized.py --batch-size 2 --gradient-accumulation 4 --mixed-precision
```

### 4. Memory-Efficient Settings by GPU Size

**24GB GPU (RTX 3090/4090, A5000):**

```bash
# Option 1: Large batch with mixed precision
python train_optimized.py --batch-size 8 --mixed-precision --base-channels 64

# Option 2: Larger model with smaller batch
python train_optimized.py --batch-size 4 --mixed-precision --base-channels 80
```

**16GB GPU (RTX 4080, V100):**

```bash
python train_optimized.py --batch-size 4 --mixed-precision --base-channels 64
```

**12GB GPU (RTX 3060, 4070):**

```bash
python train_optimized.py --batch-size 2 --gradient-accumulation 2 --mixed-precision
```

**8GB GPU (RTX 3060 Ti, 2070):**

```bash
python train_optimized.py --batch-size 1 --gradient-accumulation 4 --mixed-precision --base-channels 48
```

### 5. Clear GPU Memory

If another process is using GPU memory:

```bash
# Check what's using memory
nvidia-smi

# Kill specific process
kill -9 <PID>

# Or restart GPU (Linux)
sudo nvidia-smi --gpu-reset
```

### 6. Reduce Data Loader Workers

```bash
# Reduces CPU→GPU transfer overhead
python train_optimized.py --num-workers 0 --batch-size 4 --mixed-precision
```

## Hyperparameter Tuning

If the model doesn't achieve >50% accuracy, try:

### For Better Difference Learning

- Increase focal loss gamma: `--focal-gamma 2.5`
- Reduce learning rate: `--lr-stage2 3e-5`
- More epochs: `--epochs-stage2 50`

### For Better Pattern Recognition

- Increase model capacity: `--base-channels 80`
- Add more primes to modular features (edit `dataset.py`)
- Use Vision Transformer instead of U-Net (future work)

### For Row-Mode Prediction

- Increase strip mask proportion in `dataset.py`
- Use thicker strips (3-5 pixels)
- Add halo context around target rows

## Experiment Tracking with Weights & Biases

The project includes comprehensive W&B integration for experiment tracking:

### Basic Usage

```bash
# Train with W&B logging
python train.py --use-wandb

# Custom project name
python train.py --use-wandb --wandb-project my-experiments
```

### What Gets Logged

- **Metrics**: Loss curves for all three heads, accuracies, learning rates
- **Images**: Sample predictions with masks, confidence maps, error maps
- **Model**: Architecture, gradients, weights (logged every 100 steps)
- **Artifacts**: Final model checkpoint saved to W&B
- **System**: GPU memory, utilization, training speed

### Hyperparameter Sweeps

Run automated hyperparameter optimization:

```bash
# Create sweep
wandb sweep wandb_config.yaml

# Run agents (can run multiple in parallel)
wandb agent YOUR_USERNAME/liouville-prediction/SWEEP_ID
```

The sweep will automatically explore:

- Model capacity (base_channels)
- Learning rates
- Batch sizes
- Training duration
- Loss function parameters

### Viewing Results

1. Visit https://wandb.ai/YOUR_USERNAME/liouville-prediction
2. Compare runs with parallel coordinates
3. Analyze which hyperparameters matter most
4. Download best model artifacts

## Expected Results

With proper training, you should see:

- **Factor accuracy**: 85-90% (continues lines well)
- **Difference accuracy**: 50-55% on strips/small rectangles
- **Final Liouville accuracy**: 50.6-51.2% with 99% CI excluding 50%

## Theory

The approach works because:

1. **Ulam spirals** transform 1D sequences into 2D patterns where number-theoretic properties become spatial structures
2. **Modular features** capture periodic patterns that correlate with prime factorization
3. **Confidence gating** allows the model to selectively use the harder Difference prediction only when confident
4. **Spatial inpainting** leverages local correlations that exist in the visual representation

## Citation

Based on the approach described in the article about predicting the Liouville function using visual patterns in Ulam spirals. The key insight is that while the Liouville function appears random in 1D, it exhibits learnable patterns when visualized as a 2D spiral with appropriate feature engineering.

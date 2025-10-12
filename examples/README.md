# CS336 Assignment 1 - Training Script Usage

This directory contains example scripts for training Transformer language models using the CS336 Assignment 1 implementation.

## Overview

The main training script (`cs336_basics/train/train.py`) provides a comprehensive training framework that includes:

- **Configurable hyperparameters** via command-line arguments
- **Memory-efficient data loading** using `np.memmap` for large datasets
- **Checkpoint management** with automatic saving and resuming
- **Comprehensive logging** to console and Weights & Biases
- **Validation evaluation** with configurable intervals
- **Learning rate scheduling** with cosine annealing and warmup
- **Gradient clipping** for training stability

## Quick Start

### Basic Training

```bash
# Train a small model for experimentation
python -m cs336_basics.train.train \
    --d-model 256 \
    --num-layers 6 \
    --batch-size 16 \
    --max-iters 5000
```

### Using Example Scripts

```bash
# Make scripts executable
chmod +x examples/*.sh

# Train small model
./examples/train_small_model.sh

# Train medium model  
./examples/train_medium_model.sh

# Resume training from checkpoint
./examples/resume_training.sh
```

## Configuration Options

### Model Architecture
- `--vocab-size`: Vocabulary size (default: 32000)
- `--context-length`: Maximum sequence length (default: 1024)
- `--d-model`: Model dimension (default: 768)
- `--num-layers`: Number of transformer layers (default: 12)
- `--num-heads`: Number of attention heads (default: 12)
- `--d-ff`: Feedforward network dimension (default: 3072)
- `--rope-theta`: RoPE theta parameter (default: 10000.0)

### Training Parameters
- `--batch-size`: Training batch size (default: 8)
- `--max-iters`: Maximum training iterations (default: 10000)
- `--learning-rate`: Peak learning rate (default: 3e-4)
- `--min-learning-rate`: Minimum learning rate (default: 3e-5)
- `--warmup-iters`: Learning rate warmup iterations (default: 1000)
- `--cosine-cycle-iters`: Cosine schedule cycle length (default: 8000)
- `--weight-decay`: AdamW weight decay (default: 0.1)
- `--beta1`: AdamW beta1 parameter (default: 0.9)
- `--beta2`: AdamW beta2 parameter (default: 0.95)
- `--grad-clip`: Gradient clipping norm (default: 1.0)

### Data Configuration
- `--train-data`: Path to training data (.npy file)
- `--val-data`: Path to validation data (.npy file)

### Logging and Checkpointing
- `--log-interval`: Log training metrics every N iterations (default: 100)
- `--eval-interval`: Evaluate on validation set every N iterations (default: 500)
- `--eval-iters`: Number of validation batches to evaluate (default: 50)
- `--checkpoint-interval`: Save checkpoint every N iterations (default: 1000)
- `--checkpoint-dir`: Directory to save checkpoints (default: "checkpoints")
- `--resume-from`: Resume training from specific checkpoint file

### Weights & Biases Integration
- `--use-wandb`: Enable Weights & Biases logging
- `--wandb-project`: W&B project name (default: "cs336-assignment1")
- `--wandb-run-name`: W&B run name (optional)
- `--no-wandb`: Explicitly disable W&B logging

### Hardware Configuration
- `--device`: Device to use (auto/cuda/cpu, default: auto)
- `--dtype`: Data type (float32/float16/bfloat16, default: float32)

## Data Preparation

The training script expects tokenized data in NumPy `.npy` format. The provided datasets in the `data/` directory are already in the correct format:

- `TinyStoriesV2-GPT4-train_encoded.npy` - Training data
- `TinyStoriesV2-GPT4-valid_encoded.npy` - Validation data

## Checkpoint Management

The script automatically saves checkpoints at regular intervals:

- `checkpoint_iter_XXXXXX.pt` - Regular checkpoints with iteration number
- `checkpoint_latest.pt` - Always contains the most recent checkpoint
- `checkpoint_final.pt` - Final checkpoint when training completes

To resume training from a checkpoint:

```bash
python -m cs336_basics.train.train \
    --resume-from checkpoints/checkpoint_latest.pt \
    # ... other parameters ...
```

## Monitoring Training

### Console Output
The script provides real-time training progress:

```
Iter   1000 | Loss: 3.2451 | LR: 2.85e-04 | 1250 tok/s
Iter   1500 | Validation Loss: 3.1892
```

### Weights & Biases
If enabled, metrics are automatically logged to W&B:
- Training loss
- Learning rate
- Tokens per second
- Validation loss
- Model configuration

## Example Configurations

### Small Model (Fast experimentation)
```bash
python -m cs336_basics.train.train \
    --d-model 256 --num-layers 6 --num-heads 8 \
    --batch-size 16 --context-length 512
```

### Medium Model (Balanced)  
```bash
python -m cs336_basics.train.train \
    --d-model 768 --num-layers 12 --num-heads 12 \
    --batch-size 8 --context-length 1024
```

### Large Model (Resource intensive)
```bash
python -m cs336_basics.train.train \
    --d-model 1024 --num-layers 24 --num-heads 16 \
    --batch-size 4 --context-length 2048
```

## Troubleshooting

### Memory Issues
- Reduce `--batch-size`
- Reduce `--context-length`  
- Use `--dtype float16` or `--dtype bfloat16`

### Slow Training
- Increase `--batch-size` if memory allows
- Ensure CUDA is available: `--device cuda`
- Use mixed precision: `--dtype bfloat16`

### Convergence Issues
- Adjust learning rate: `--learning-rate`
- Modify warmup period: `--warmup-iters`
- Check gradient clipping: `--grad-clip`

## Implementation Details

The training script integrates all components from CS336 Assignment 1:

- **Model**: `TransformerLM` with RoPE attention and SwiGLU activations
- **Optimizer**: Custom `AdamW` implementation
- **Loss**: Custom `cross_entropy` function
- **Data Loading**: Efficient batching with `data_loading` function
- **Checkpointing**: `save_checkpoint`/`load_checkpoint` functions
- **Learning Rate**: Cosine schedule with warmup via `lr_cosine_schedule`
- **Gradient Clipping**: `gradient_clipping` function

The script is designed to be production-ready with proper error handling, logging, and resumability for serious training runs.


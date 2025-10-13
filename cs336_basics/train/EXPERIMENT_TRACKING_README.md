# Experiment Tracking Infrastructure

This directory contains comprehensive experiment tracking infrastructure for CS336 Assignment 1, designed to help you track training runs, compare experiments, and maintain reproducible research practices.

## 🚀 Quick Start

### Basic Training with Experiment Tracking

```bash
python -m cs336_basics.train.train \
    --experiment-name "my_first_experiment" \
    --experiment-description "Testing baseline configuration" \
    --experiment-tags baseline small-model \
    --batch-size 8 \
    --max-iters 5000
```

### Analyzing Experiments

```bash
# List all experiments
python -m cs336_basics.experiment_analysis list

# Show detailed summary of an experiment
python -m cs336_basics.experiment_analysis summary my_first_experiment

# Compare multiple experiments
python -m cs336_basics.experiment_analysis compare experiment1 experiment2 experiment3
```

## 📁 File Structure

```
experiments/
├── experiment_registry.json          # Central registry of all experiments
├── my_first_experiment/              # Individual experiment directory
│   ├── config.json                   # Full configuration
│   ├── metrics.json                  # Training metrics over time
│   ├── summary.json                  # Experiment summary
│   └── loss_curves.png              # Automatically generated plots
└── experiment_comparison.png         # Comparison plots
```

## 🎯 Key Features

### 1. Comprehensive Metrics Tracking
- **Loss curves** vs training steps AND wallclock time
- **Learning rate schedules**
- **Training throughput** (tokens/second)
- **Gradient norms** for monitoring training stability
- **Custom metrics** support

### 2. Experiment Management
- **Auto-generated unique names** with timestamps
- **Tagging system** for organizing experiments
- **Experiment registry** with search and filtering
- **Status tracking** (running/completed/failed)

### 3. Visualization & Analysis
- **Automatic plot generation** for each experiment
- **Multi-experiment comparisons**
- **Interactive CLI** for experiment analysis
- **Jupyter notebook support** (import the classes directly)

### 4. Reproducibility
- **Complete configuration saving**
- **Environment metadata**
- **Automatic experiment documentation**
- **Integration with Weights & Biases** (optional)

## 🔧 Configuration Options

### Model Architecture
```bash
--d-model 768              # Model dimension
--num-layers 12            # Number of transformer layers
--num-heads 12             # Number of attention heads
--d-ff 3072               # Feedforward dimension
--context-length 1024      # Context window size
```

### Training Parameters
```bash
--batch-size 8             # Batch size
--learning-rate 3e-4       # Peak learning rate
--max-iters 10000         # Training iterations
--weight-decay 0.1         # AdamW weight decay
--grad-clip 1.0           # Gradient clipping norm
```

### Experiment Tracking
```bash
--experiment-name "exp1"                    # Experiment name
--experiment-description "Testing X"       # Description
--experiment-tags tag1 tag2               # Tags for organization
--log-dir experiments                      # Output directory
--use-wandb                               # Enable W&B logging
```

## 📊 Metrics Tracked

### Training Metrics (Every Log Interval)
- Training loss
- Learning rate
- Tokens per second
- Gradient norm
- Wallclock time
- Elapsed time

### Validation Metrics (Every Eval Interval)
- Validation loss
- Perplexity (calculated automatically)

### System Metrics
- Memory usage
- GPU utilization (if available)
- Training throughput

## 🎨 Visualization Examples

### Loss Curves
Automatically generated plots include:
- **Training/Validation Loss vs Steps**
- **Loss vs Wallclock Time** (crucial for comparing efficiency)
- **Learning Rate Schedule**
- **Training Throughput Over Time**

### Experiment Comparisons
Compare multiple experiments side-by-side:
- Overlay loss curves
- Compare convergence speeds
- Analyze training stability

## 🔍 Advanced Analysis

### Using the Python API

```python
from cs336_basics.train.experiment_tracking import ExperimentManager, MetricsLogger

# Load experiment manager
manager = ExperimentManager("experiments")

# List experiments with filtering
baseline_experiments = manager.list_experiments(tag_filter="baseline")
print(f"Found {len(baseline_experiments)} baseline experiments")

# Get experiment details
info = manager.get_experiment_info("my_experiment")
print(f"Experiment status: {info['status']}")

# Compare experiments
manager.compare_experiments(
    ["experiment1", "experiment2"], 
    save_path="my_comparison.png"
)
```

### Loading Metrics Data

```python
import json
from pathlib import Path

# Load metrics from an experiment
exp_dir = Path("experiments/my_experiment")
with open(exp_dir / "metrics.json", 'r') as f:
    metrics = json.load(f)

# Access training data
train_losses = [loss for loss in metrics['train_loss'] if loss is not None]
steps = [step for step in metrics['step'] if step is not None]
wallclock_times = [t for t in metrics['wallclock_time'] if t is not None]

# Create custom analyses
import matplotlib.pyplot as plt
plt.plot(steps, train_losses)
plt.xlabel('Training Steps')
plt.ylabel('Loss')
plt.title('Custom Loss Plot')
plt.show()
```

## 📋 Best Practices

### 1. Naming Conventions
- Use descriptive names: `baseline_small`, `lr_sweep_high`, `architecture_deep`
- Include key parameters: `d512_l8_lr3e4`
- Use timestamps for uniqueness (auto-generated if needed)

### 2. Documentation
- Always provide meaningful descriptions
- Use tags consistently: `baseline`, `optimization`, `architecture`, `debugging`
- Update the experiment log document (`experiment_log.md`)

### 3. Experiment Planning
- Start with baselines
- Change one thing at a time
- Document hypotheses and expectations
- Run multiple seeds for important results

### 4. Analysis Workflow
- Review loss curves after each experiment
- Compare with previous runs
- Document learnings immediately
- Use the comparison tool frequently

## 🚨 Troubleshooting

### Common Issues

**"Experiment name already exists"**
- Solution: Use unique names or let the system auto-generate timestamps

**"No metrics found"**
- Check if the experiment completed successfully
- Verify the experiment directory exists
- Look for errors in the training logs

**"Plots not generating"**
- Ensure matplotlib is installed
- Check that experiments have sufficient data points
- Verify write permissions in the log directory

**"W&B not logging"**
- Install wandb: `pip install wandb`
- Run `wandb login` to authenticate
- Use `--use-wandb` flag when training

### Performance Tips
- Use appropriate log intervals (not too frequent)
- Clean up old experiments periodically
- Use tags to organize experiments effectively
- Leverage the comparison tools for efficient analysis

## 🎓 Example Experiment Workflow

```bash
# 1. Run baseline experiment
python -m cs336_basics.train.train \
    --experiment-name "baseline_small" \
    --experiment-tags baseline small \
    --d-model 256 --num-layers 6 \
    --max-iters 5000

# 2. Scale up model size
python -m cs336_basics.train.train \
    --experiment-name "baseline_medium" \
    --experiment-tags baseline medium \
    --d-model 512 --num-layers 8 \
    --max-iters 5000

# 3. Try different learning rate
python -m cs336_basics.train.train \
    --experiment-name "lr_6e4_medium" \
    --experiment-tags optimization medium \
    --d-model 512 --num-layers 8 \
    --learning-rate 6e-4 \
    --max-iters 5000

# 4. Compare all experiments
python -m cs336_basics.experiment_analysis compare \
    baseline_small baseline_medium lr_6e4_medium

# 5. Analyze best performing experiment
python -m cs336_basics.experiment_analysis summary baseline_medium
```

This infrastructure helps ensure reproducible, well-documented research that makes it easy to track progress and share results with collaborators.

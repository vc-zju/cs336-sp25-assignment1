# CS336 Assignment 1 - Experiment Log

This document tracks all experiments conducted for the CS336 Assignment 1 Transformer Language Model training. Each experiment should be documented with its motivation, configuration, results, and learnings.

## Experiment Template

When starting a new experiment, copy the template below and fill in the details:

```markdown
### Experiment: [experiment_name]

**Date**: [YYYY-MM-DD]
**Status**: [Running/Completed/Failed]
**Tags**: [baseline, architecture, optimization, debugging, etc.]

**Motivation**: 
What hypothesis are you testing? What do you expect to learn?

**Configuration**:
- Model: d_model=[X], num_layers=[Y], num_heads=[Z], d_ff=[W]
- Training: batch_size=[X], learning_rate=[Y], max_iters=[Z]
- Data: [dataset description]
- Other key parameters: [any special settings]

**Results**:
- Final train loss: [X]
- Final validation loss: [Y]
- Training time: [X hours]
- Tokens/second: [X]
- Key observations: [any notable behaviors during training]

**Analysis**:
- Did the results match expectations?
- What worked well?
- What didn't work?
- Next steps or follow-up experiments?

**Files**:
- Checkpoint: `checkpoints/[experiment_name]/`
- Logs: `experiments/[experiment_name]/`
- Plots: `experiments/[experiment_name]/loss_curves.png`
```

---

## Experiment History

### Experiment: baseline_small_20241013_140000

**Date**: 2024-10-13
**Status**: Template
**Tags**: baseline, small-model

**Motivation**: 
Establish a baseline performance with a small model to validate the training pipeline and get initial performance estimates.

**Configuration**:
- Model: d_model=256, num_layers=6, num_heads=8, d_ff=1024
- Training: batch_size=16, learning_rate=3e-4, max_iters=5000
- Data: TinyStoriesV2-GPT4 (train/valid split)
- Context length: 512
- Optimizer: AdamW with cosine schedule

**Results**:
- Final train loss: [To be filled]
- Final validation loss: [To be filled]
- Training time: [To be filled]
- Tokens/second: [To be filled]
- Key observations: [To be filled]

**Analysis**:
[To be filled after experiment completion]

**Files**:
- Checkpoint: `checkpoints/baseline_small_20241013_140000/`
- Logs: `experiments/baseline_small_20241013_140000/`
- Plots: `experiments/baseline_small_20241013_140000/loss_curves.png`

---

### Experiment: baseline_medium_20241013_150000

**Date**: 2024-10-13
**Status**: Template
**Tags**: baseline, medium-model

**Motivation**: 
Scale up from the small baseline to see performance gains with increased model capacity.

**Configuration**:
- Model: d_model=512, num_layers=8, num_heads=8, d_ff=2048
- Training: batch_size=8, learning_rate=3e-4, max_iters=10000
- Data: TinyStoriesV2-GPT4 (train/valid split)
- Context length: 1024
- Optimizer: AdamW with cosine schedule

**Results**:
[To be filled]

**Analysis**:
[To be filled]

**Files**:
- Checkpoint: `checkpoints/baseline_medium_20241013_150000/`
- Logs: `experiments/baseline_medium_20241013_150000/`

---

### Experiment: lr_sweep_high_20241013_160000

**Date**: 2024-10-13
**Status**: Template
**Tags**: hyperparameter-tuning, learning-rate

**Motivation**: 
Test higher learning rates to see if we can achieve faster convergence without stability issues.

**Configuration**:
- Model: d_model=512, num_layers=8, num_heads=8, d_ff=2048
- Training: batch_size=8, learning_rate=6e-4, max_iters=10000
- Data: TinyStoriesV2-GPT4 (train/valid split)
- Context length: 1024
- Optimizer: AdamW with cosine schedule

**Results**:
[To be filled]

**Analysis**:
[To be filled]

**Files**:
- Checkpoint: `checkpoints/lr_sweep_high_20241013_160000/`
- Logs: `experiments/lr_sweep_high_20241013_160000/`

---

### Experiment: architecture_deep_20241013_170000

**Date**: 2024-10-13
**Status**: Template
**Tags**: architecture, depth

**Motivation**: 
Test deeper architecture to understand the effect of depth on model performance and training dynamics.

**Configuration**:
- Model: d_model=512, num_layers=16, num_heads=8, d_ff=2048
- Training: batch_size=4, learning_rate=3e-4, max_iters=10000
- Data: TinyStoriesV2-GPT4 (train/valid split)
- Context length: 1024
- Optimizer: AdamW with cosine schedule

**Results**:
[To be filled]

**Analysis**:
[To be filled]

**Files**:
- Checkpoint: `checkpoints/architecture_deep_20241013_170000/`
- Logs: `experiments/architecture_deep_20241013_170000/`

---

## Experiment Analysis Summary

### Key Findings
[To be filled as experiments are completed]

### Best Configurations
[To be filled as experiments are completed]

### Failed Experiments and Lessons
[Document what didn't work and why]

### Future Experiments
[Ideas for follow-up experiments based on current results]

---

## Experiment Tracking Best Practices

1. **Consistent Naming**: Use descriptive names with timestamps
2. **Clear Motivation**: Always document why you're running an experiment
3. **Reproducibility**: Include all configuration details
4. **Prompt Documentation**: Fill in results immediately after completion
5. **Comparative Analysis**: Compare results with previous experiments
6. **Failure Documentation**: Failed experiments are valuable - document them!

## Useful Commands

### Running Experiments
```bash
# Basic training run
python -m cs336_basics.train.train \
    --experiment-name "my_experiment" \
    --experiment-description "Testing something interesting" \
    --experiment-tags baseline optimization \
    --batch-size 8 \
    --max-iters 5000 \
    --d-model 512 \
    --num-layers 8

# Resume from checkpoint
python -m cs336_basics.train.train \
    --resume-from checkpoints/checkpoint_latest.pt \
    --experiment-name "my_experiment_continued"

# With wandb logging
python -m cs336_basics.train.train \
    --experiment-name "wandb_experiment" \
    --use-wandb \
    --wandb-project "cs336-experiments"
```

### Experiment Analysis
```python
# Compare multiple experiments
from cs336_basics.train.experiment_tracking import ExperimentManager

manager = ExperimentManager("experiments")
experiments = ["experiment1", "experiment2", "experiment3"]
manager.compare_experiments(experiments, "comparison.png")

# List all experiments
all_experiments = manager.list_experiments()
print(f"Total experiments: {len(all_experiments)}")

# Filter by tags
baseline_experiments = manager.list_experiments(tag_filter="baseline")
```

### Plotting Results
The experiment tracking system automatically generates:
- Loss curves vs training steps
- Loss curves vs wallclock time  
- Learning rate schedules
- Training throughput plots

Additional custom plots can be created by loading the metrics JSON files.

#!/usr/bin/env python3
"""
CS336 Assignment 1 - Main Training Script

This script trains a Transformer language model using all the components implemented
in the assignment. It provides configurable hyperparameters, memory-efficient
data loading, checkpointing, and comprehensive logging with experiment tracking.
"""

import argparse
import os
from typing import Optional, Tuple
import time

import numpy as np
import torch
from tqdm import tqdm

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    print("Warning: wandb not available. Logging to console only.")

from cs336_basics.blocks import TransformerLM
from cs336_basics.optimizer import AdamW
from cs336_basics.functions import (
    data_loading,
    cross_entropy,
    lr_cosine_schedule,
    gradient_clipping,
    save_checkpoint,
    load_checkpoint,
)
from cs336_basics.train.experiment_tracking import MetricsLogger, ExperimentManager


class TrainingConfig:
    """Configuration class for training hyperparameters."""

    def __init__(self):
        # Model hyperparameters
        self.vocab_size: int = 10000
        self.context_length: int = 256
        self.d_model: int = 512
        self.num_layers: int = 4
        self.num_heads: int = 16
        self.d_ff: int = 1344
        self.rope_theta: float = 10000.0

        # Training hyperparameters
        self.batch_size: int = 128 
        self.max_iters: int = 10000
        self.learning_rate: float = 1e-3 
        self.min_learning_rate: float = 1e-4
        self.warmup_iters: int = 2000
        self.cosine_cycle_iters: int = 8000
        self.weight_decay: float = 0.01 
        self.beta1: float = 0.9
        self.beta2: float = 0.999
        self.grad_clip: float = 1.0

        # Data paths
        self.train_data_path: str = "data/TinyStoriesV2-GPT4-train_encoded.npy"
        self.val_data_path: str = "data/TinyStoriesV2-GPT4-valid_encoded.npy"

        # Logging and checkpointing
        self.log_interval: int = 100
        self.eval_interval: int = 500
        self.eval_iters: int = 50
        self.checkpoint_interval: int = 1000
        self.checkpoint_dir: str = "checkpoints"

        # Device and precision
        self.device: str = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype: str = "float32"

        # Model compilation
        self.compile_model: bool = True

        # Weights & Biases
        self.use_wandb: bool = True
        self.wandb_project: str = "cs336-assignment1"
        self.wandb_run_name: Optional[str] = None

        # Experiment tracking
        self.experiment_name: Optional[str] = None
        self.experiment_description: str = ""
        self.experiment_tags: list = []
        self.log_dir: str = "experiments"

        # Profiling
        self.enable_profiling: bool = False
        self.profile_interval: int = 100


def parse_args() -> TrainingConfig:
    """Parse command line arguments and return training configuration."""
    parser = argparse.ArgumentParser(description="Train Transformer Language Model")

    # Model architecture
    model_group = parser.add_argument_group("Model Architecture")
    model_group.add_argument("--vocab-size", type=int, default=32000, help="Vocabulary size")
    model_group.add_argument("--context-length", type=int, default=1024, help="Context length")
    model_group.add_argument("--d-model", type=int, default=768, help="Model dimension")
    model_group.add_argument("--num-layers", type=int, default=12, help="Number of layers")
    model_group.add_argument("--num-heads", type=int, default=12, help="Number of attention heads")
    model_group.add_argument("--d-ff", type=int, default=3072, help="Feedforward dimension")
    model_group.add_argument("--rope-theta", type=float, default=10000.0, help="RoPE theta parameter")

    # Training parameters
    train_group = parser.add_argument_group("Training Parameters")
    train_group.add_argument("--batch-size", type=int, default=8, help="Batch size")
    train_group.add_argument("--max-iters", type=int, default=10000, help="Maximum iterations")
    train_group.add_argument("--learning-rate", type=float, default=3e-4, help="Peak learning rate")
    train_group.add_argument("--min-learning-rate", type=float, default=3e-5, help="Minimum learning rate")
    train_group.add_argument("--warmup-iters", type=int, default=1000, help="Warmup iterations")
    train_group.add_argument("--cosine-cycle-iters", type=int, default=8000, help="Cosine schedule cycle iterations")
    train_group.add_argument("--weight-decay", type=float, default=0.1, help="Weight decay")
    train_group.add_argument("--beta1", type=float, default=0.9, help="Adam beta1")
    train_group.add_argument("--beta2", type=float, default=0.95, help="Adam beta2")
    train_group.add_argument("--grad-clip", type=float, default=1.0, help="Gradient clipping norm")

    # Data paths
    data_group = parser.add_argument_group("Data Paths")
    data_group.add_argument("--train-data", type=str, default="data/TinyStoriesV2-GPT4-train_encoded.npy",
                           help="Path to training data (.npy file)")
    data_group.add_argument("--val-data", type=str, default="data/TinyStoriesV2-GPT4-valid_encoded.npy",
                           help="Path to validation data (.npy file)")

    # Logging and checkpointing
    log_group = parser.add_argument_group("Logging and Checkpointing")
    log_group.add_argument("--log-interval", type=int, default=100, help="Log every N iterations")
    log_group.add_argument("--eval-interval", type=int, default=500, help="Evaluate every N iterations")
    log_group.add_argument("--eval-iters", type=int, default=50, help="Number of validation batches")
    log_group.add_argument("--checkpoint-interval", type=int, default=1000, help="Checkpoint every N iterations")
    log_group.add_argument("--checkpoint-dir", type=str, default="checkpoints", help="Checkpoint directory")
    log_group.add_argument("--resume-from", type=str, help="Resume training from checkpoint")

    # Device and precision
    device_group = parser.add_argument_group("Device and Precision")
    device_group.add_argument("--device", type=str, default="auto",
                             choices=["auto", "cuda", "cpu"], help="Device to use")
    device_group.add_argument("--dtype", type=str, default="float32",
                             choices=["float32", "float16", "bfloat16"], help="Data type")
    device_group.add_argument("--compile", action="store_true", default=True, help="Use torch.compile for acceleration")
    device_group.add_argument("--no-compile", action="store_true", help="Disable torch.compile")

    # Weights & Biases
    wandb_group = parser.add_argument_group("Weights & Biases")
    wandb_group.add_argument("--use-wandb", action="store_true", help="Use Weights & Biases logging")
    wandb_group.add_argument("--wandb-project", type=str, default="cs336-assignment1", help="wandb project name")
    wandb_group.add_argument("--wandb-run-name", type=str, help="wandb run name")
    wandb_group.add_argument("--no-wandb", action="store_true", help="Disable Weights & Biases logging")

    # Experiment tracking
    experiment_group = parser.add_argument_group("Experiment Tracking")
    experiment_group.add_argument("--experiment-name", type=str, help="Name for this experiment")
    experiment_group.add_argument("--experiment-description", type=str, default="", help="Description of the experiment")
    experiment_group.add_argument("--experiment-tags", type=str, nargs="*", default=[], help="Tags for the experiment")
    experiment_group.add_argument("--log-dir", type=str, default="experiments", help="Directory for experiment logs")

    # Profiling
    profiling_group = parser.add_argument_group("Profiling")
    profiling_group.add_argument("--enable-profiling", action="store_true", help="Enable detailed step-by-step profiling")
    profiling_group.add_argument("--profile-interval", type=int, default=100, help="Profile every N iterations")

    args = parser.parse_args()

    # Create config object
    config = TrainingConfig()

    # Update config with parsed arguments
    config.vocab_size = args.vocab_size
    config.context_length = args.context_length
    config.d_model = args.d_model
    config.num_layers = args.num_layers
    config.num_heads = args.num_heads
    config.d_ff = args.d_ff
    config.rope_theta = args.rope_theta

    config.batch_size = args.batch_size
    config.max_iters = args.max_iters
    config.learning_rate = args.learning_rate
    config.min_learning_rate = args.min_learning_rate
    config.warmup_iters = args.warmup_iters
    config.cosine_cycle_iters = args.cosine_cycle_iters
    config.weight_decay = args.weight_decay
    config.beta1 = args.beta1
    config.beta2 = args.beta2
    config.grad_clip = args.grad_clip

    config.train_data_path = args.train_data
    config.val_data_path = args.val_data

    config.log_interval = args.log_interval
    config.eval_interval = args.eval_interval
    config.eval_iters = args.eval_iters
    config.checkpoint_interval = args.checkpoint_interval
    config.checkpoint_dir = args.checkpoint_dir

    if args.device == "auto":
        config.device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        config.device = args.device
    config.dtype = args.dtype
    config.compile_model = args.compile and not args.no_compile

    config.use_wandb = args.use_wandb and not args.no_wandb and WANDB_AVAILABLE
    config.wandb_project = args.wandb_project
    config.wandb_run_name = args.wandb_run_name

    config.experiment_name = args.experiment_name
    config.experiment_description = args.experiment_description
    config.experiment_tags = args.experiment_tags
    config.log_dir = args.log_dir

    config.enable_profiling = args.enable_profiling
    config.profile_interval = args.profile_interval

    return config, args.resume_from


def setup_experiment_tracking(config: TrainingConfig) -> Tuple[MetricsLogger, ExperimentManager]:
    """Set up experiment tracking infrastructure."""
    # Initialize experiment manager
    exp_manager = ExperimentManager(config.log_dir)

    # Generate experiment name if not provided
    if config.experiment_name is None:
        import datetime
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        config.experiment_name = f"transformer_lm_{timestamp}"

    # Create experiment
    experiment_name = exp_manager.create_experiment(
        name=config.experiment_name,
        config=vars(config),
        description=config.experiment_description,
        tags=config.experiment_tags
    )
    config.experiment_name = experiment_name  # Use the unique name generated by manager

    # Initialize metrics logger
    metrics_logger = MetricsLogger(
        log_dir=config.log_dir,
        experiment_name=experiment_name,
        config=vars(config),
        use_wandb=config.use_wandb,
        wandb_project=config.wandb_project
    )

    return metrics_logger, exp_manager


def load_datasets(config: TrainingConfig) -> Tuple[np.ndarray, np.ndarray]:
    """Load training and validation datasets using memory mapping."""
    print(f"Loading training data from {config.train_data_path}")
    train_data = np.load(config.train_data_path, mmap_mode='r')
    print(f"Training data shape: {train_data.shape}")

    print(f"Loading validation data from {config.val_data_path}")
    val_data = np.load(config.val_data_path, mmap_mode='r')
    print(f"Validation data shape: {val_data.shape}")

    return train_data, val_data


def create_model(config: TrainingConfig) -> TransformerLM:
    """Create and initialize the transformer model."""
    # Convert string dtype to torch dtype
    if config.dtype == "float16":
        dtype = torch.float16
    elif config.dtype == "bfloat16":
        dtype = torch.bfloat16
    else:
        dtype = torch.float32

    device = torch.device(config.device)

    model = TransformerLM(
        vocab_size=config.vocab_size,
        context_length=config.context_length,
        d_model=config.d_model,
        num_layers=config.num_layers,
        num_heads=config.num_heads,
        d_ff=config.d_ff,
        rope_theta=config.rope_theta,
        device=device,
        dtype=dtype,
    )

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"Model created with {total_params:,} total parameters ({trainable_params:,} trainable)")

    # Optionally compile the model for acceleration
    if config.compile_model:
        print("🚀 Compiling model with torch.compile...")
        print("⏳ Note: First forward pass will be slower due to compilation")
        compiled_model = torch.compile(model)
        print("✅ Model compilation prepared")
        return compiled_model
    else:
        print("⚡ Using uncompiled model (faster startup, no compilation overhead)")
        return model


def create_optimizer(model: TransformerLM, config: TrainingConfig) -> AdamW:
    """Create optimizer with proper parameter groups."""
    # Separate parameters that should and shouldn't have weight decay
    decay_params = []
    no_decay_params = []

    for name, param in model.named_parameters():
        if param.requires_grad:
            # Don't apply weight decay to bias terms and layer norms
            if "bias" in name or "norm" in name:
                no_decay_params.append(param)
            else:
                decay_params.append(param)

    param_groups = [
        {"params": decay_params, "weight_decay": config.weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0}
    ]

    optimizer = AdamW(
        param_groups,
        lr=config.learning_rate,
        betas=(config.beta1, config.beta2),
        weight_decay=config.weight_decay,  # Default, overridden by param groups
    )

    print(f"Optimizer created with {len(decay_params)} decay params, {len(no_decay_params)} no-decay params")

    return optimizer


@torch.no_grad()
def evaluate_model(model: TransformerLM, val_data: np.ndarray, config: TrainingConfig) -> float:
    """Evaluate the model on validation data."""
    model.eval()
    total_loss = 0.0
    num_batches = 0

    for _ in range(config.eval_iters):
        inputs, targets = data_loading(val_data, config.batch_size, config.context_length, config.device)
        logits = model(inputs)
        loss = cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        total_loss += loss.item()
        num_batches += 1

    model.train()
    return total_loss / num_batches


def train_step(model: TransformerLM, optimizer: AdamW, train_data: np.ndarray,
               config: TrainingConfig, iteration: int) -> Tuple[float, float, float]:
    """Perform one training step."""
    # Get batch
    inputs, targets = data_loading(train_data, config.batch_size, config.context_length, config.device)

    # Forward pass
    logits = model(inputs)
    loss = cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))

    # Backward pass
    optimizer.zero_grad()
    loss.backward()

    # Calculate gradient norm before clipping
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float('inf')).item()

    # Gradient clipping
    gradient_clipping(model.parameters(), config.grad_clip)

    # Update learning rate
    lr = lr_cosine_schedule(
        iteration,
        config.learning_rate,
        config.min_learning_rate,
        config.warmup_iters,
        config.cosine_cycle_iters
    )
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr

    # Optimizer step
    optimizer.step()

    return loss.item(), lr, grad_norm


def train_step_profiled(model: TransformerLM, optimizer: AdamW, train_data: np.ndarray,
                       config: TrainingConfig, iteration: int, profile_interval: int = 100) -> Tuple[float, float, float]:
    """Perform one training step with detailed profiling."""
    profile_this_step = (iteration % profile_interval == 0)
    
    if profile_this_step:
        if torch.cuda.is_available():
            torch.cuda.synchronize()  # Ensure accurate GPU timing
        
        # Timing dictionary
        timings = {}
        
        # Total step timing
        step_start = time.perf_counter()
    
    # 1. Data loading
    if profile_this_step:
        data_start = time.perf_counter()
    
    inputs, targets = data_loading(train_data, config.batch_size, config.context_length, config.device)
    
    if profile_this_step:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        timings['data_loading'] = (time.perf_counter() - data_start) * 1000  # ms

    # 2. Forward pass
    if profile_this_step:
        forward_start = time.perf_counter()
    
    logits = model(inputs)
    
    if profile_this_step:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        timings['forward_pass'] = (time.perf_counter() - forward_start) * 1000  # ms

    # 3. Loss calculation
    if profile_this_step:
        loss_start = time.perf_counter()
    
    loss = cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
    
    if profile_this_step:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        timings['loss_calculation'] = (time.perf_counter() - loss_start) * 1000  # ms

    # 4. Backward pass preparation
    if profile_this_step:
        backward_prep_start = time.perf_counter()
    
    optimizer.zero_grad()
    
    if profile_this_step:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        timings['zero_grad'] = (time.perf_counter() - backward_prep_start) * 1000  # ms

    # 5. Backward pass
    if profile_this_step:
        backward_start = time.perf_counter()
    
    loss.backward()
    
    if profile_this_step:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        timings['backward_pass'] = (time.perf_counter() - backward_start) * 1000  # ms

    # 6. Gradient norm calculation
    if profile_this_step:
        grad_norm_start = time.perf_counter()
    
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float('inf')).item()
    
    if profile_this_step:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        timings['grad_norm_calc'] = (time.perf_counter() - grad_norm_start) * 1000  # ms

    # 7. Gradient clipping
    if profile_this_step:
        grad_clip_start = time.perf_counter()
    
    gradient_clipping(model.parameters(), config.grad_clip)
    
    if profile_this_step:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        timings['gradient_clipping'] = (time.perf_counter() - grad_clip_start) * 1000  # ms

    # 8. Learning rate update
    if profile_this_step:
        lr_update_start = time.perf_counter()
    
    lr = lr_cosine_schedule(
        iteration,
        config.learning_rate,
        config.min_learning_rate,
        config.warmup_iters,
        config.cosine_cycle_iters
    )
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr
    
    if profile_this_step:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        timings['lr_update'] = (time.perf_counter() - lr_update_start) * 1000  # ms

    # 9. Optimizer step
    if profile_this_step:
        optim_step_start = time.perf_counter()
    
    optimizer.step()
    
    if profile_this_step:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        timings['optimizer_step'] = (time.perf_counter() - optim_step_start) * 1000  # ms
        
        # Total timing
        timings['total_step'] = (time.perf_counter() - step_start) * 1000  # ms
        
        # Print detailed profiling information
        print(f"\n🔍 Profiling Results for Iteration {iteration}:")
        print("=" * 60)
        
        # Sort by time (descending)
        sorted_timings = sorted(timings.items(), key=lambda x: x[1], reverse=True)
        
        for operation, time_ms in sorted_timings:
            percentage = (time_ms / timings['total_step']) * 100 if timings['total_step'] > 0 else 0
            print(f"{operation:<20}: {time_ms:6.2f}ms ({percentage:5.1f}%)")
        
        print("=" * 60)
        
        # Memory usage if CUDA
        if torch.cuda.is_available():
            memory_allocated = torch.cuda.memory_allocated() / 1024**3  # GB
            memory_reserved = torch.cuda.memory_reserved() / 1024**3  # GB
            print(f"GPU Memory - Allocated: {memory_allocated:.2f}GB, Reserved: {memory_reserved:.2f}GB")
            print("=" * 60)

    return loss.item(), lr, grad_norm


def main():
    """Main training function."""
    print("CS336 Assignment 1 - Transformer Language Model Training")
    print("=" * 60)

    # Parse arguments and setup
    config, resume_from = parse_args()

    # Create experiment-specific checkpoint directory to avoid conflicts
    experiment_checkpoint_dir = os.path.join(config.checkpoint_dir, config.experiment_name)
    os.makedirs(experiment_checkpoint_dir, exist_ok=True)
    
    # Update config to use experiment-specific directory
    config.checkpoint_dir = experiment_checkpoint_dir

    # Setup experiment tracking
    metrics_logger, exp_manager = setup_experiment_tracking(config)

    # Load data
    train_data, val_data = load_datasets(config)

    # use TensorFloat32 tensor cores for better performance
    torch.set_float32_matmul_precision("high")

    # Create model and optimizer
    model = create_model(config)
    optimizer = create_optimizer(model, config)

    # Resume from checkpoint if specified
    start_iter = 0
    if resume_from:
        print(f"Resuming training from {resume_from}")
        # Handle both absolute paths and relative paths within experiment directory
        if not os.path.isabs(resume_from) and not os.path.exists(resume_from):
            # Try to find the checkpoint within the experiment directory
            potential_path = os.path.join(config.checkpoint_dir, resume_from)
            if os.path.exists(potential_path):
                resume_from = potential_path
        start_iter = load_checkpoint(resume_from, model, optimizer)
        print(f"Resumed from iteration {start_iter}")

    print(f"Starting training from iteration {start_iter}")
    print(f"Training on device: {config.device}")
    if config.enable_profiling:
        print(f"🔍 Profiling enabled - will profile every {config.profile_interval} iterations")
    else:
        print("⚡ Profiling disabled (use --enable-profiling to enable)")
    print("=" * 60)

    # Training loop
    model.train()
    running_loss = 0.0
    start_time = time.time()

    try:
        for iteration in tqdm(range(start_iter, config.max_iters), desc="Training"):
            # Training step
            if config.enable_profiling:
                loss, lr, grad_norm = train_step_profiled(model, optimizer, train_data, config, iteration, config.profile_interval)
            else:
                loss, lr, grad_norm = train_step(model, optimizer, train_data, config, iteration)
            running_loss += loss

            # Logging
            if (iteration + 1) % config.log_interval == 0:
                avg_loss = running_loss / config.log_interval
                elapsed = time.time() - start_time
                tokens_per_sec = (config.batch_size * config.context_length * config.log_interval) / elapsed

                print(f"Iter {iteration+1:6d} | Loss: {avg_loss:.4f} | LR: {lr:.2e} | {tokens_per_sec:.0f} tok/s | Grad: {grad_norm:.2f}")

                # Log to metrics logger
                metrics_logger.log_step(
                    step=iteration + 1,
                    train_loss=avg_loss,
                    learning_rate=lr,
                    tokens_per_second=tokens_per_sec,
                    gradient_norm=grad_norm
                )

                running_loss = 0.0
                start_time = time.time()

            # Evaluation
            if (iteration + 1) % config.eval_interval == 0:
                val_loss = evaluate_model(model, val_data, config)

                print(f"Iter {iteration+1:6d} | Validation Loss: {val_loss:.4f}")

                # Log validation loss
                metrics_logger.log_step(
                    step=iteration + 1,
                    val_loss=val_loss
                )

            # Checkpointing
            if (iteration + 1) % config.checkpoint_interval == 0:
                checkpoint_path = os.path.join(
                    config.checkpoint_dir,
                    f"checkpoint_iter_{iteration+1:06d}.pt"
                )
                save_checkpoint(model, optimizer, iteration + 1, checkpoint_path)
                print(f"Saved checkpoint: {checkpoint_path}")

                # Also save as latest
                latest_path = os.path.join(config.checkpoint_dir, "checkpoint_latest.pt")
                save_checkpoint(model, optimizer, iteration + 1, latest_path)

    except KeyboardInterrupt:
        print("\nTraining interrupted by user")

    # Final checkpoint
    final_checkpoint_path = os.path.join(config.checkpoint_dir, "checkpoint_final.pt")
    save_checkpoint(model, optimizer, iteration + 1, final_checkpoint_path)
    print(f"Saved final checkpoint: {final_checkpoint_path}")

    # Final evaluation
    final_val_loss = evaluate_model(model, val_data, config)
    print(f"Final validation loss: {final_val_loss:.4f}")

    # Log final metrics and finalize experiment
    metrics_logger.log_step(
        step=iteration + 1,
        val_loss=final_val_loss,
        final_evaluation=True
    )

    # Mark experiment as completed
    exp_manager.mark_completed(config.experiment_name)

    # Finalize experiment tracking (saves metrics, creates plots, etc.)
    metrics_logger.finalize()

    print("Training completed!")
    print(f"Experiment '{config.experiment_name}' logged to: {config.log_dir}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
CS336 Assignment 1 - Experiment Tracking Infrastructure

This module provides comprehensive experiment tracking capabilities including:
- Metrics logging with wallclock time tracking
- Experiment management and organization
- Loss curve visualization
- Detailed experiment logging and reproducibility
"""

import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import warnings

import matplotlib.pyplot as plt
import numpy as np
import torch

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    warnings.warn("wandb not available. Some features will be disabled.")


class MetricsLogger:
    """Comprehensive metrics logger with wallclock time tracking."""
    
    def __init__(
        self,
        log_dir: str,
        experiment_name: str,
        config: Dict[str, Any],
        use_wandb: bool = True,
        wandb_project: str = "cs336-experiments",
    ):
        self.log_dir = Path(log_dir)
        self.experiment_name = experiment_name
        self.config = config
        self.use_wandb = use_wandb and WANDB_AVAILABLE
        
        # Create experiment directory
        self.experiment_dir = self.log_dir / experiment_name
        self.experiment_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize tracking variables
        self.start_time = time.time()
        self.step_times = []
        self.metrics_history = {
            'train_loss': [],
            'val_loss': [],
            'learning_rate': [],
            'tokens_per_second': [],
            'gradient_norm': [],
            'step': [],
            'wallclock_time': [],
            'elapsed_time': []
        }
        
        # Save experiment config
        self._save_config()
        
        # Initialize wandb if requested
        if self.use_wandb:
            self._init_wandb(wandb_project)
        
        print(f"Experiment tracking initialized: {experiment_name}")
        print(f"Log directory: {self.experiment_dir}")

    def _save_config(self):
        """Save experiment configuration to file."""
        config_path = self.experiment_dir / "config.json"
        config_with_meta = {
            **self.config,
            "experiment_name": self.experiment_name,
            "start_time": datetime.now().isoformat(),
            "log_dir": str(self.experiment_dir)
        }
        
        with open(config_path, 'w') as f:
            json.dump(config_with_meta, f, indent=2, default=str)

    def _init_wandb(self, project: str):
        """Initialize Weights & Biases logging."""
        try:
            wandb.init(
                project=project,
                name=self.experiment_name,
                config=self.config,
                dir=str(self.experiment_dir)
            )
            print("Initialized Weights & Biases logging")
        except Exception as e:
            print(f"Warning: Failed to initialize wandb: {e}")
            self.use_wandb = False

    def log_step(
        self,
        step: int,
        train_loss: Optional[float] = None,
        val_loss: Optional[float] = None,
        learning_rate: Optional[float] = None,
        tokens_per_second: Optional[float] = None,
        gradient_norm: Optional[float] = None,
        **kwargs
    ):
        """Log metrics for a training step."""
        current_time = time.time()
        elapsed_time = current_time - self.start_time
        
        # Record core metrics
        self.metrics_history['step'].append(step)
        self.metrics_history['wallclock_time'].append(current_time)
        self.metrics_history['elapsed_time'].append(elapsed_time)
        
        # Create log dictionary
        log_dict = {
            'step': step,
            'wallclock_time': current_time,
            'elapsed_time': elapsed_time,
        }
        
        # Add optional metrics
        if train_loss is not None:
            self.metrics_history['train_loss'].append(train_loss)
            log_dict['train_loss'] = train_loss
        else:
            self.metrics_history['train_loss'].append(None)
        
        if val_loss is not None:
            self.metrics_history['val_loss'].append(val_loss)
            log_dict['val_loss'] = val_loss
        else:
            self.metrics_history['val_loss'].append(None)
        
        if learning_rate is not None:
            self.metrics_history['learning_rate'].append(learning_rate)
            log_dict['learning_rate'] = learning_rate
        else:
            self.metrics_history['learning_rate'].append(None)
        
        if tokens_per_second is not None:
            self.metrics_history['tokens_per_second'].append(tokens_per_second)
            log_dict['tokens_per_second'] = tokens_per_second
        else:
            self.metrics_history['tokens_per_second'].append(None)
        
        if gradient_norm is not None:
            self.metrics_history['gradient_norm'].append(gradient_norm)
            log_dict['gradient_norm'] = gradient_norm
        else:
            self.metrics_history['gradient_norm'].append(None)
        
        # Add any additional metrics
        for key, value in kwargs.items():
            log_dict[key] = value
            if key not in self.metrics_history:
                # Pad with None for previous steps
                self.metrics_history[key] = [None] * (len(self.metrics_history['step']) - 1)
            self.metrics_history[key].append(value)
        
        # Log to wandb if available
        if self.use_wandb:
            wandb.log(log_dict, step=step)
        
        # Save metrics to file periodically
        if step % 100 == 0:  # Save every 100 steps
            self._save_metrics()

    def _save_metrics(self):
        """Save metrics history to file."""
        metrics_path = self.experiment_dir / "metrics.json"
        with open(metrics_path, 'w') as f:
            json.dump(self.metrics_history, f, indent=2, default=str)

    def plot_loss_curves(self, save_path: Optional[str] = None):
        """Plot loss curves vs steps and wallclock time."""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle(f'Training Metrics - {self.experiment_name}', fontsize=16)
        
        steps = [s for s in self.metrics_history['step'] if s is not None]
        elapsed_times = [t for t in self.metrics_history['elapsed_time'] if t is not None]
        
        # Convert elapsed times to hours
        elapsed_hours = [t / 3600 for t in elapsed_times]
        
        # Loss vs Steps
        train_losses = [loss for loss in self.metrics_history['train_loss'] if loss is not None]
        val_losses = [loss for loss in self.metrics_history['val_loss'] if loss is not None]
        
        if train_losses:
            train_steps = [steps[i] for i, loss in enumerate(self.metrics_history['train_loss']) if loss is not None]
            axes[0, 0].plot(train_steps, train_losses, 'b-', label='Train Loss', alpha=0.8)
        
        if val_losses:
            val_steps = [steps[i] for i, loss in enumerate(self.metrics_history['val_loss']) if loss is not None]
            axes[0, 0].plot(val_steps, val_losses, 'r-', label='Val Loss', alpha=0.8)
        
        axes[0, 0].set_xlabel('Steps')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].set_title('Loss vs Steps')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Loss vs Wallclock Time
        if train_losses:
            train_times = [elapsed_hours[i] for i, loss in enumerate(self.metrics_history['train_loss']) if loss is not None]
            axes[0, 1].plot(train_times, train_losses, 'b-', label='Train Loss', alpha=0.8)
        
        if val_losses:
            val_times = [elapsed_hours[i] for i, loss in enumerate(self.metrics_history['val_loss']) if loss is not None]
            axes[0, 1].plot(val_times, val_losses, 'r-', label='Val Loss', alpha=0.8)
        
        axes[0, 1].set_xlabel('Wallclock Time (hours)')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].set_title('Loss vs Wallclock Time')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Learning Rate Schedule
        learning_rates = [lr for lr in self.metrics_history['learning_rate'] if lr is not None]
        if learning_rates:
            lr_steps = [steps[i] for i, lr in enumerate(self.metrics_history['learning_rate']) if lr is not None]
            axes[1, 0].plot(lr_steps, learning_rates, 'g-', alpha=0.8)
            axes[1, 0].set_xlabel('Steps')
            axes[1, 0].set_ylabel('Learning Rate')
            axes[1, 0].set_title('Learning Rate Schedule')
            axes[1, 0].set_yscale('log')
            axes[1, 0].grid(True, alpha=0.3)
        
        # Throughput
        throughputs = [tps for tps in self.metrics_history['tokens_per_second'] if tps is not None]
        if throughputs:
            tps_steps = [steps[i] for i, tps in enumerate(self.metrics_history['tokens_per_second']) if tps is not None]
            axes[1, 1].plot(tps_steps, throughputs, 'm-', alpha=0.8)
            axes[1, 1].set_xlabel('Steps')
            axes[1, 1].set_ylabel('Tokens/Second')
            axes[1, 1].set_title('Training Throughput')
            axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path is None:
            save_path = self.experiment_dir / "loss_curves.png"
        
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Loss curves saved to: {save_path}")

    def finalize(self):
        """Finalize experiment logging."""
        # Save final metrics
        self._save_metrics()
        
        # Generate loss curves
        self.plot_loss_curves()
        
        # Create experiment summary
        self._create_summary()
        
        # Close wandb if used
        if self.use_wandb:
            wandb.finish()
        
        print(f"Experiment '{self.experiment_name}' finalized")

    def _create_summary(self):
        """Create experiment summary."""
        summary = {
            "experiment_name": self.experiment_name,
            "config": self.config,
            "start_time": datetime.fromtimestamp(self.start_time).isoformat(),
            "end_time": datetime.now().isoformat(),
            "total_duration_hours": (time.time() - self.start_time) / 3600,
            "total_steps": len([s for s in self.metrics_history['step'] if s is not None]),
        }
        
        # Add final metrics if available
        train_losses = [loss for loss in self.metrics_history['train_loss'] if loss is not None]
        val_losses = [loss for loss in self.metrics_history['val_loss'] if loss is not None]
        
        if train_losses:
            summary["final_train_loss"] = train_losses[-1]
            summary["min_train_loss"] = min(train_losses)
        
        if val_losses:
            summary["final_val_loss"] = val_losses[-1]
            summary["min_val_loss"] = min(val_losses)
        
        # Save summary
        summary_path = self.experiment_dir / "summary.json"
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2, default=str)


class ExperimentManager:
    """Manage multiple experiments and comparisons."""
    
    def __init__(self, base_log_dir: str = "experiments"):
        self.base_log_dir = Path(base_log_dir)
        self.base_log_dir.mkdir(parents=True, exist_ok=True)
        
        # Create experiment registry
        self.registry_path = self.base_log_dir / "experiment_registry.json"
        self.registry = self._load_registry()

    def _load_registry(self) -> Dict[str, Any]:
        """Load experiment registry."""
        if self.registry_path.exists():
            with open(self.registry_path, 'r') as f:
                return json.load(f)
        return {}

    def _save_registry(self):
        """Save experiment registry."""
        with open(self.registry_path, 'w') as f:
            json.dump(self.registry, f, indent=2, default=str)

    def create_experiment(
        self,
        name: str,
        config: Dict[str, Any],
        description: str = "",
        tags: List[str] = None
    ) -> str:
        """Create a new experiment with auto-generated name if needed."""
        if tags is None:
            tags = []
        
        # Generate unique name if needed
        if name in self.registry:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            unique_name = f"{name}_{timestamp}"
            print(f"Experiment '{name}' exists. Using unique name: '{unique_name}'")
            name = unique_name
        
        # Register experiment
        self.registry[name] = {
            "description": description,
            "tags": tags,
            "config": config,
            "created_at": datetime.now().isoformat(),
            "status": "running"
        }
        self._save_registry()
        
        return name

    def list_experiments(self, tag_filter: Optional[str] = None) -> List[str]:
        """List all experiments, optionally filtered by tag."""
        experiments = []
        for name, info in self.registry.items():
            if tag_filter is None or tag_filter in info.get("tags", []):
                experiments.append(name)
        return sorted(experiments)

    def get_experiment_info(self, name: str) -> Dict[str, Any]:
        """Get information about an experiment."""
        if name not in self.registry:
            raise ValueError(f"Experiment '{name}' not found")
        return self.registry[name]

    def mark_completed(self, name: str):
        """Mark an experiment as completed."""
        if name in self.registry:
            self.registry[name]["status"] = "completed"
            self.registry[name]["completed_at"] = datetime.now().isoformat()
            self._save_registry()

    def compare_experiments(self, experiment_names: List[str], save_path: Optional[str] = None):
        """Compare multiple experiments."""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Experiment Comparison', fontsize=16)
        
        colors = plt.cm.tab10(np.linspace(0, 1, len(experiment_names)))
        
        for i, exp_name in enumerate(experiment_names):
            exp_dir = self.base_log_dir / exp_name
            metrics_path = exp_dir / "metrics.json"
            
            if not metrics_path.exists():
                print(f"Warning: No metrics found for experiment '{exp_name}'")
                continue
            
            with open(metrics_path, 'r') as f:
                metrics = json.load(f)
            
            # Extract data
            steps = [s for s in metrics['step'] if s is not None]
            train_losses = [loss for loss in metrics['train_loss'] if loss is not None]
            val_losses = [loss for loss in metrics['val_loss'] if loss is not None]
            elapsed_times = [t / 3600 for t in metrics['elapsed_time'] if t is not None]  # Convert to hours
            
            color = colors[i]
            
            # Train loss vs steps
            if train_losses:
                train_steps = [steps[j] for j, loss in enumerate(metrics['train_loss']) if loss is not None]
                axes[0, 0].plot(train_steps, train_losses, color=color, label=f'{exp_name} (train)', alpha=0.8)
            
            # Val loss vs steps
            if val_losses:
                val_steps = [steps[j] for j, loss in enumerate(metrics['val_loss']) if loss is not None]
                axes[0, 1].plot(val_steps, val_losses, color=color, label=f'{exp_name} (val)', alpha=0.8, linestyle='--')
            
            # Loss vs wallclock time
            if train_losses:
                train_times = [elapsed_times[j] for j, loss in enumerate(metrics['train_loss']) if loss is not None]
                axes[1, 0].plot(train_times, train_losses, color=color, label=f'{exp_name} (train)', alpha=0.8)
            
            if val_losses:
                val_times = [elapsed_times[j] for j, loss in enumerate(metrics['val_loss']) if loss is not None]
                axes[1, 1].plot(val_times, val_losses, color=color, label=f'{exp_name} (val)', alpha=0.8, linestyle='--')
        
        # Configure subplots
        axes[0, 0].set_xlabel('Steps')
        axes[0, 0].set_ylabel('Train Loss')
        axes[0, 0].set_title('Training Loss vs Steps')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        axes[0, 1].set_xlabel('Steps')
        axes[0, 1].set_ylabel('Validation Loss')
        axes[0, 1].set_title('Validation Loss vs Steps')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        axes[1, 0].set_xlabel('Wallclock Time (hours)')
        axes[1, 0].set_ylabel('Train Loss')
        axes[1, 0].set_title('Training Loss vs Wallclock Time')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        axes[1, 1].set_xlabel('Wallclock Time (hours)')
        axes[1, 1].set_ylabel('Validation Loss')
        axes[1, 1].set_title('Validation Loss vs Wallclock Time')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path is None:
            save_path = self.base_log_dir / "experiment_comparison.png"
        
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Experiment comparison saved to: {save_path}")

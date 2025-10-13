#!/usr/bin/env python3
"""
CS336 Assignment 1 - Experiment Analysis Utilities

This script provides utilities for analyzing and comparing experiments.
"""

import argparse
import json
from pathlib import Path
from typing import List, Optional

from cs336_basics.train.experiment_tracking import ExperimentManager


def list_experiments(log_dir: str, tag_filter: Optional[str] = None):
    """List all experiments with their details."""
    manager = ExperimentManager(log_dir)
    experiments = manager.list_experiments(tag_filter)
    
    print(f"Found {len(experiments)} experiments:")
    print("-" * 80)
    
    for exp_name in experiments:
        try:
            info = manager.get_experiment_info(exp_name)
            status = info.get("status", "unknown")
            tags = ", ".join(info.get("tags", []))
            description = info.get("description", "No description")
            created = info.get("created_at", "Unknown")
            
            print(f"Name: {exp_name}")
            print(f"Status: {status}")
            print(f"Tags: {tags}")
            print(f"Description: {description}")
            print(f"Created: {created}")
            print("-" * 40)
        except Exception as e:
            print(f"Error reading experiment {exp_name}: {e}")


def compare_experiments(log_dir: str, experiment_names: List[str], output_path: Optional[str] = None):
    """Compare multiple experiments and generate comparison plots."""
    manager = ExperimentManager(log_dir)
    
    print(f"Comparing experiments: {', '.join(experiment_names)}")
    
    if output_path is None:
        output_path = Path(log_dir) / "experiment_comparison.png"
    
    manager.compare_experiments(experiment_names, output_path)
    print(f"Comparison plot saved to: {output_path}")


def experiment_summary(log_dir: str, experiment_name: str):
    """Print detailed summary of a single experiment."""
    manager = ExperimentManager(log_dir)
    
    try:
        info = manager.get_experiment_info(experiment_name)
        exp_dir = Path(log_dir) / experiment_name
        
        print(f"Experiment: {experiment_name}")
        print("=" * 60)
        
        # Basic info
        print(f"Status: {info.get('status', 'unknown')}")
        print(f"Description: {info.get('description', 'No description')}")
        print(f"Tags: {', '.join(info.get('tags', []))}")
        print(f"Created: {info.get('created_at', 'Unknown')}")
        
        # Load summary if available
        summary_path = exp_dir / "summary.json"
        if summary_path.exists():
            with open(summary_path, 'r') as f:
                summary = json.load(f)
            
            print(f"\nTraining Summary:")
            print(f"- Total steps: {summary.get('total_steps', 'N/A')}")
            print(f"- Duration: {summary.get('total_duration_hours', 'N/A'):.2f} hours")
            print(f"- Final train loss: {summary.get('final_train_loss', 'N/A')}")
            print(f"- Final val loss: {summary.get('final_val_loss', 'N/A')}")
            print(f"- Min train loss: {summary.get('min_train_loss', 'N/A')}")
            print(f"- Min val loss: {summary.get('min_val_loss', 'N/A')}")
        
        # Load configuration
        config_path = exp_dir / "config.json"
        if config_path.exists():
            with open(config_path, 'r') as f:
                config = json.load(f)
            
            print(f"\nModel Configuration:")
            print(f"- d_model: {config.get('d_model', 'N/A')}")
            print(f"- num_layers: {config.get('num_layers', 'N/A')}")
            print(f"- num_heads: {config.get('num_heads', 'N/A')}")
            print(f"- d_ff: {config.get('d_ff', 'N/A')}")
            print(f"- context_length: {config.get('context_length', 'N/A')}")
            
            print(f"\nTraining Configuration:")
            print(f"- batch_size: {config.get('batch_size', 'N/A')}")
            print(f"- learning_rate: {config.get('learning_rate', 'N/A')}")
            print(f"- max_iters: {config.get('max_iters', 'N/A')}")
            print(f"- weight_decay: {config.get('weight_decay', 'N/A')}")
        
        # Check for plots
        plots_path = exp_dir / "loss_curves.png"
        if plots_path.exists():
            print(f"\nPlots available at: {plots_path}")
        
        # Check for metrics
        metrics_path = exp_dir / "metrics.json"
        if metrics_path.exists():
            print(f"Metrics available at: {metrics_path}")
            
    except Exception as e:
        print(f"Error reading experiment {experiment_name}: {e}")


def main():
    """Main function for experiment analysis CLI."""
    parser = argparse.ArgumentParser(description="Analyze CS336 Assignment 1 Experiments")
    parser.add_argument("--log-dir", type=str, default="experiments", help="Experiments directory")
    
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    # List experiments
    list_parser = subparsers.add_parser("list", help="List all experiments")
    list_parser.add_argument("--tag", type=str, help="Filter by tag")
    
    # Compare experiments
    compare_parser = subparsers.add_parser("compare", help="Compare multiple experiments")
    compare_parser.add_argument("experiments", nargs="+", help="Experiment names to compare")
    compare_parser.add_argument("--output", type=str, help="Output plot path")
    
    # Show experiment summary
    summary_parser = subparsers.add_parser("summary", help="Show experiment summary")
    summary_parser.add_argument("experiment", help="Experiment name")
    
    args = parser.parse_args()
    
    if args.command == "list":
        list_experiments(args.log_dir, args.tag)
    elif args.command == "compare":
        compare_experiments(args.log_dir, args.experiments, args.output)
    elif args.command == "summary":
        experiment_summary(args.log_dir, args.experiment)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()

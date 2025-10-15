#!/usr/bin/env python3
"""
Example script demonstrating the experiment tracking infrastructure.

This script runs a series of small experiments to demonstrate the
experiment tracking capabilities. It's designed to run quickly
for demonstration purposes.
"""

import subprocess
import sys
from pathlib import Path


def run_command(cmd, capture_output=False):
    """Run a command and handle errors."""
    print(f"Running: {' '.join(cmd)}")
    print("-" * 60)
    try:
        if capture_output:
            # For analysis commands, capture output to avoid clutter
            result = subprocess.run(cmd, check=True, capture_output=True, text=True)
            print(result.stdout)
            if result.stderr:
                print("Stderr:", result.stderr)
        else:
            # For training commands, show real-time output
            result = subprocess.run(cmd, check=True, text=True)

        print("-" * 60)
        print("✅ Success!")
        return True
    except subprocess.CalledProcessError as e:
        print("-" * 60)
        print(f"❌ Error: {e}")
        if capture_output:
            print(f"Stdout: {e.stdout}")
            print(f"Stderr: {e.stderr}")
        return False


def main():
    """Run example experiments."""
    print("CS336 Assignment 1 - Experiment Tracking Demo")
    print("=" * 50)
    print("This script will run several small experiments to demonstrate")
    print("the experiment tracking infrastructure.")
    print()

    # Check if we're in the right directory
    if not Path("cs336_basics").exists():
        print("Error: Please run this script from the assignment1-basics directory")
        sys.exit(1)

    experiments = [
        {
            "name": "demo_baseline_tiny",
            "description": "Tiny baseline model for demo",
            "tags": ["demo", "baseline", "tiny"],
            "config": {
                "--vocab-size": "10000",
                "--d-model": "512",
                "--num-layers": "4",
                "--num-heads": "16",
                "--d-ff": "1344",
                "--rope-theta": "10000.0",
                "--context-length": "256",
                "--batch-size": "128",
                "--max-iters": "10000",
                "--log-interval": "50",
                "--eval-interval": "100",
                "--learning-rate": "1e-3",
                "--min-learning-rate": "1e-4",
                "--warmup-iters": "2000",
                "--cosine-cycle-iters": "8000",
                "--weight-decay": "0.01",
                "--beta1": "0.9",
                "--beta2": "0.999",
                "--grad-clip": "1.0",
            }
        },
        {
            "name": "lr_1e-2_1e-3",
            "description": "Tiny baseline model for demo",
            "tags": ["demo", "baseline", "tiny"],
            "config": {
                "--vocab-size": "10000",
                "--d-model": "512",
                "--num-layers": "4",
                "--num-heads": "16",
                "--d-ff": "1344",
                "--rope-theta": "10000.0",
                "--context-length": "256",
                "--batch-size": "128",
                "--max-iters": "10000",
                "--log-interval": "50",
                "--eval-interval": "100",
                "--learning-rate": "1e-2",
                "--min-learning-rate": "1e-3",
                "--warmup-iters": "2000",
                "--cosine-cycle-iters": "8000",
                "--weight-decay": "0.01",
                "--beta1": "0.9",
                "--beta2": "0.999",
                "--grad-clip": "1.0",
                "--use-wandb": "true",
            }
        },
        {
            "name": "lr_1e-1_1e-2",
            "description": "Tiny baseline model for demo",
            "tags": ["demo", "baseline", "tiny"],
            "config": {
                "--vocab-size": "10000",
                "--d-model": "512",
                "--num-layers": "4",
                "--num-heads": "16",
                "--d-ff": "1344",
                "--rope-theta": "10000.0",
                "--context-length": "256",
                "--batch-size": "128",
                "--max-iters": "10000",
                "--log-interval": "50",
                "--eval-interval": "100",
                "--learning-rate": "1e-1",
                "--min-learning-rate": "1e-2",
                "--warmup-iters": "2000",
                "--cosine-cycle-iters": "8000",
                "--weight-decay": "0.01",
                "--beta1": "0.9",
                "--beta2": "0.999",
                "--grad-clip": "1.0",
                "--use-wandb": "true",
            }
        },
        {
            "name": "lr_1e-4_1e-5",
            "description": "Tiny baseline model for demo",
            "tags": ["demo", "baseline", "tiny"],
            "config": {
                "--vocab-size": "10000",
                "--d-model": "512",
                "--num-layers": "4",
                "--num-heads": "16",
                "--d-ff": "1344",
                "--rope-theta": "10000.0",
                "--context-length": "256",
                "--batch-size": "128",
                "--max-iters": "10000",
                "--log-interval": "50",
                "--eval-interval": "100",
                "--learning-rate": "1e-4",
                "--min-learning-rate": "1e-5",
                "--warmup-iters": "2000",
                "--cosine-cycle-iters": "8000",
                "--weight-decay": "0.01",
                "--beta1": "0.9",
                "--beta2": "0.999",
                "--grad-clip": "1.0",
                "--use-wandb": "true",
            }
        }
    ]

    print(f"Will run {len(experiments)} demonstration experiments...")
    print()

    successful_experiments = []

    for i, exp in enumerate(experiments, 1):
        print(f"Experiment {i}/{len(experiments)}: {exp['name']}")
        print(f"Description: {exp['description']}")
        print(f"Tags: {', '.join(exp['tags'])}")

        # Build command
        cmd = [
            sys.executable, "-m", "cs336_basics.train.train",
            "--experiment-name", exp["name"],
            "--experiment-description", exp["description"],
            "--experiment-tags"
        ] + exp["tags"]

        # Add configuration
        for key, value in exp["config"].items():
            cmd.extend([key, value])
        cmd.append("--use-wandb")

        # Run experiment
        if run_command(cmd):
            successful_experiments.append(exp["name"])

        print("-" * 40)

    print(f"\nCompleted! {len(successful_experiments)}/{len(experiments)} experiments successful.")

    if successful_experiments:
        print("\nNow demonstrating analysis tools...")

        # List experiments
        print("\n1. Listing all demo experiments:")
        run_command([
            sys.executable, "-m", "cs336_basics.train.experiment_analysis",
            "list", "--tag", "demo"
        ], capture_output=True)

        # Show summary of first experiment
        if successful_experiments:
            print(f"\n2. Showing summary of {successful_experiments[0]}:")
            run_command([
                sys.executable, "-m", "cs336_basics.train.experiment_analysis",
                "summary", successful_experiments[0]
            ], capture_output=True)

        # Compare experiments if we have multiple
        if len(successful_experiments) >= 2:
            print(f"\n3. Comparing experiments:")
            cmd = [
                sys.executable, "-m", "cs336_basics.train.experiment_analysis",
                "compare"
            ] + successful_experiments[:3]  # Compare up to 3 experiments
            run_command(cmd, capture_output=True)

            print(f"\nComparison plot saved to: experiments/experiment_comparison.png")

    print("\n" + "=" * 50)
    print("Demo complete! Check the following locations:")
    print("- Individual experiment logs: experiments/[experiment_name]/")
    print("- Loss curves: experiments/[experiment_name]/loss_curves.png")
    print("- Experiment comparison: experiments/experiment_comparison.png")
    print("- Experiment registry: experiments/experiment_registry.json")
    print("\nFor more details, see:")
    print("- experiment_log.md - for documenting your experiments")
    print("- EXPERIMENT_TRACKING_README.md - for full documentation")


if __name__ == "__main__":
    main()

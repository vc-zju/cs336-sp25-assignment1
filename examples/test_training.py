#!/usr/bin/env python3
"""
Quick test script to verify that the training setup works correctly.
This runs a very short training run with a tiny model to check that all components work together.
"""

import os
import sys
import tempfile
from pathlib import Path

# Add the parent directory to the path so we can import cs336_basics
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import torch

from cs336_basics.blocks import TransformerLM
from cs336_basics.optimizer import AdamW
from cs336_basics.functions import data_loading, cross_entropy, save_checkpoint, load_checkpoint


def create_dummy_data(size: int = 10000, vocab_size: int = 1000) -> np.ndarray:
    """Create dummy tokenized data for testing."""
    return np.random.randint(0, vocab_size, size=size, dtype=np.int32)


def test_training_components():
    """Test that all training components work together."""
    print("Testing CS336 Training Components")
    print("=" * 40)
    
    # Configuration
    vocab_size = 1000
    context_length = 128
    d_model = 128
    num_layers = 2
    num_heads = 4
    d_ff = 256
    batch_size = 4
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    print(f"Device: {device}")
    print(f"Model: {d_model}d, {num_layers}L, {num_heads}H")
    
    # Create model
    model = TransformerLM(
        vocab_size=vocab_size,
        context_length=context_length,
        d_model=d_model,
        num_layers=num_layers,
        num_heads=num_heads,
        d_ff=d_ff,
        rope_theta=10000.0,
        device=torch.device(device),
        dtype=torch.float32,
    )
    
    # Create optimizer
    optimizer = AdamW(model.parameters(), lr=1e-3, weight_decay=0.1)
    
    # Create dummy data
    train_data = create_dummy_data(size=5000, vocab_size=vocab_size)
    val_data = create_dummy_data(size=1000, vocab_size=vocab_size)
    
    print(f"Train data: {train_data.shape}")
    print(f"Val data: {val_data.shape}")
    
    # Test data loading
    inputs, targets = data_loading(train_data, batch_size, context_length, device)
    print(f"Batch shape: inputs={inputs.shape}, targets={targets.shape}")
    
    # Test forward pass
    model.train()
    logits = model(inputs)
    print(f"Logits shape: {logits.shape}")
    
    # Test loss computation
    loss = cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
    print(f"Initial loss: {loss.item():.4f}")
    
    # Test training step
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    print("✓ Training step completed")
    
    # Test checkpointing
    with tempfile.NamedTemporaryFile(suffix='.pt', delete=False) as tmp:
        checkpoint_path = tmp.name
        save_checkpoint(model, optimizer, 1, checkpoint_path)
        print(f"✓ Checkpoint saved to {checkpoint_path}")
        
        # Test loading
        iteration = load_checkpoint(checkpoint_path, model, optimizer)
        print(f"✓ Checkpoint loaded, iteration: {iteration}")
        
        # Cleanup
        os.unlink(checkpoint_path)
    
    # Test evaluation
    model.eval()
    with torch.no_grad():
        val_inputs, val_targets = data_loading(val_data, batch_size, context_length, device)
        val_logits = model(val_inputs)
        val_loss = cross_entropy(val_logits.view(-1, val_logits.size(-1)), val_targets.view(-1))
        print(f"✓ Validation loss: {val_loss.item():.4f}")
    
    print("\nAll components working correctly! 🎉")
    print("\nTo run full training:")
    print("python -m cs336_basics.train.train --help")


def test_mini_training_loop():
    """Run a mini training loop to verify everything works end-to-end."""
    print("\nRunning Mini Training Loop")
    print("=" * 30)
    
    # Minimal configuration
    config = {
        'vocab_size': 500,
        'context_length': 64,
        'd_model': 64,
        'num_layers': 2,
        'num_heads': 4,
        'd_ff': 128,
        'batch_size': 2,
        'device': "cuda" if torch.cuda.is_available() else "cpu",
        'learning_rate': 1e-3,
        'iterations': 10
    }
    
    # Create model and optimizer
    model = TransformerLM(
        vocab_size=config['vocab_size'],
        context_length=config['context_length'],
        d_model=config['d_model'],
        num_layers=config['num_layers'],
        num_heads=config['num_heads'],
        d_ff=config['d_ff'],
        rope_theta=10000.0,
        device=torch.device(config['device']),
        dtype=torch.float32,
    )
    
    optimizer = AdamW(model.parameters(), lr=config['learning_rate'])
    
    # Create data
    train_data = create_dummy_data(size=2000, vocab_size=config['vocab_size'])
    
    # Training loop
    model.train()
    for iteration in range(config['iterations']):
        # Get batch
        inputs, targets = data_loading(
            train_data, 
            config['batch_size'], 
            config['context_length'], 
            config['device']
        )
        
        # Forward and backward
        optimizer.zero_grad()
        logits = model(inputs)
        loss = cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        loss.backward()
        optimizer.step()
        
        if iteration % 5 == 0:
            print(f"Iteration {iteration:2d}: Loss = {loss.item():.4f}")
    
    print("✓ Mini training loop completed successfully!")


if __name__ == "__main__":
    test_training_components()
    test_mini_training_loop()

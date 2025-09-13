#!/usr/bin/env python3
"""
Utility script to load tokenized data saved as numpy uint16 arrays.
Usage example for loading the tokenized TinyStories data.
"""
import numpy as np
import os

def load_tokenized_data(filepath: str) -> np.ndarray:
    """
    Load tokenized data from numpy binary file.
    
    Args:
        filepath: Path to the .npy file containing tokenized data
        
    Returns:
        numpy array of token IDs as uint16
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File not found: {filepath}")
        
    tokens = np.load(filepath)
    print(f"Loaded {len(tokens):,} tokens from {os.path.basename(filepath)}")
    print(f"Array shape: {tokens.shape}")
    print(f"Data type: {tokens.dtype}")
    print(f"Memory usage: {tokens.nbytes / (1024*1024):.2f} MB")
    
    return tokens

def get_data_stats(tokens: np.ndarray) -> dict:
    """Get basic statistics about the tokenized data."""
    return {
        "total_tokens": len(tokens),
        "unique_tokens": len(np.unique(tokens)),
        "min_token_id": int(tokens.min()),
        "max_token_id": int(tokens.max()),
        "memory_mb": tokens.nbytes / (1024*1024)
    }

if __name__ == "__main__":
    # Example usage
    base_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Load validation data
    valid_path = os.path.join(base_dir, "data/TinyStoriesV2-GPT4-valid_encoded.npy")
    if os.path.exists(valid_path):
        valid_tokens = load_tokenized_data(valid_path)
        valid_stats = get_data_stats(valid_tokens)
        print(f"Validation stats: {valid_stats}")
        print(f"First 20 tokens: {valid_tokens[:20]}")
        print()
    
    # Load training data  
    train_path = os.path.join(base_dir, "data/TinyStoriesV2-GPT4-train_encoded.npy")
    if os.path.exists(train_path):
        train_tokens = load_tokenized_data(train_path)
        train_stats = get_data_stats(train_tokens)
        print(f"Training stats: {train_stats}")
        print(f"First 20 tokens: {train_tokens[:20]}")
        print()
        
    # Example: Create batches for training
    if 'train_tokens' in locals():
        batch_size = 512
        seq_length = 128
        
        # Calculate number of complete sequences
        num_sequences = len(train_tokens) // seq_length
        print(f"Can create {num_sequences:,} sequences of length {seq_length}")
        
        # Reshape into sequences (truncate remainder)
        truncated_length = num_sequences * seq_length
        sequences = train_tokens[:truncated_length].reshape(-1, seq_length)
        print(f"Reshaped to: {sequences.shape}")
        
        # Example batch
        num_batches = len(sequences) // batch_size
        print(f"Can create {num_batches:,} batches of size {batch_size}")
        
        if num_batches > 0:
            # First batch
            first_batch = sequences[:batch_size]
            print(f"First batch shape: {first_batch.shape}")
            print(f"First batch memory: {first_batch.nbytes / 1024:.1f} KB")

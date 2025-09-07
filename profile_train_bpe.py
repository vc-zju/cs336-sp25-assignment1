#!/usr/bin/env python3
"""
Simple script to profile train_bpe function
"""
from cs336_basics.train_bpe import train_bpe
from tests.common import FIXTURES_PATH

def main():
    input_path = FIXTURES_PATH / "corpus.en"
    vocab, merges = train_bpe(
        input_path=input_path,
        vocab_size=500,
        special_tokens=["<|endoftext|>"],
    )
    print(f"Trained BPE with vocab size: {len(vocab)}, merges: {len(merges)}")

if __name__ == "__main__":
    main()

import importlib.metadata

from .bpe import train_bpe, BPETokenizer

__version__ = importlib.metadata.version("cs336_basics")

__all__ = ["train_bpe", "BPETokenizer"]

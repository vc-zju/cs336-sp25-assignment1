import importlib.metadata

from .train_bpe import train_bpe
from .bpe_tokenizer import BPETokenizer

__version__ = importlib.metadata.version("cs336_basics")

__all__ = ["train_bpe", "BPETokenizer"]

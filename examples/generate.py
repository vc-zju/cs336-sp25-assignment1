import torch
import os

from cs336_basics.functions import generate_text
from cs336_basics.blocks import TransformerLM
from cs336_basics.bpe import BPETokenizer

if __name__ == "__main__":
    model = TransformerLM(vocab_size=10000, 
                          context_length=128,
                          d_model=512,
                          num_layers=4,
                          num_heads=16,
                          d_ff=1344,
                          rope_theta=10000,
                          device="cuda") 
    current_dir = os.path.dirname(os.path.abspath(__file__))
    all_dict: dict = torch.load(f"{current_dir}/../checkpoints/checkpoint_final.pt")
    try:
        model.load_state_dict(all_dict["model_state"])
    except Exception as e:
        # remove _orig_mod. prefix
        all_dict["model_state"] = {k.replace("_orig_mod.", ""): v for k, v in all_dict["model_state"].items()}
        model.load_state_dict(all_dict["model_state"])
    model.to("cuda")
    model.eval()
    vocab_filepath: str = os.path.join(current_dir, "../tinystory_train_vocab.txt")
    merges_filepath: str = os.path.join(current_dir, "../tinystory_train_merges.txt")
    special_tokens: list[str] = ["<|endoftext|>"]
    tiny_story_tokenizer: BPETokenizer = BPETokenizer.from_files(
        vocab_filepath, merges_filepath, special_tokens
    )
    text = generate_text(model, tiny_story_tokenizer, "Once upon a time, there was a pretty girl named Lily.", max_new_tokens=200)
    print(text)
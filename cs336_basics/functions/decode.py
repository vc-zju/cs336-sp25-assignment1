import torch
from typing import Optional

from cs336_basics.functions.softmax import softmax


def decode(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    max_new_tokens: int = 50,
    temperature: float = 1.0,
    top_p: float = 1.0,
    eos_token_id: Optional[int] = None,
    device: str = "cpu"
) -> torch.Tensor:
    """
    Generate text from a language model using various decoding strategies.
    
    Args:
        model: The transformer language model that outputs logits of shape (batch_size, sequence_length, vocab_size)
        input_ids: Input token IDs of shape (batch_size, sequence_length) - the prompt tokens
        max_new_tokens: Maximum number of new tokens to generate
        temperature: Temperature for scaling logits. Lower values make output more deterministic.
                    When temperature -> 0, it becomes greedy decoding (always pick the most likely token)
        top_p: Nucleus sampling threshold. Only sample from tokens whose cumulative probability >= top_p
        eos_token_id: End-of-sequence token ID. If generated, stop generation early
        device: Device to run generation on
        
    Returns:
        Generated token IDs of shape (batch_size, max_new_tokens), containing only the newly generated tokens
    """
    model.eval()
    
    # Move input to the correct device
    input_ids = input_ids.to(device)
    batch_size = input_ids.shape[0]
    
    # Store the context length from the model if available
    context_length = getattr(model, 'context_length', None)
    
    generated_tokens = []
    
    # Track which sequences have finished (generated EOS)
    finished_sequences = torch.zeros(batch_size, dtype=torch.bool, device=device)
    
    with torch.no_grad():
        for _ in range(max_new_tokens):
            # If all sequences are finished, stop generation
            if finished_sequences.all():
                break
                
            # Truncate input if it exceeds context length
            if context_length is not None and input_ids.shape[1] > context_length:
                current_input = input_ids[:, -context_length:]
            else:
                current_input = input_ids
            
            # Get model predictions - shape: (batch_size, sequence_length, vocab_size)
            logits = model(current_input)
            
            # Get logits for the next token (last position) - shape: (batch_size, vocab_size)
            next_token_logits = logits[:, -1, :]
            
            # Apply temperature scaling
            if temperature > 0:
                next_token_logits = next_token_logits / temperature
            else:
                # Temperature = 0 means greedy decoding
                next_token_ids = torch.argmax(next_token_logits, dim=-1, keepdim=True)
            
            if temperature > 0:
                # Apply top-p (nucleus) sampling
                if top_p < 1.0:
                    next_token_ids = _nucleus_sampling(next_token_logits, top_p)
                else:
                    # Standard sampling from full distribution
                    next_token_probs = softmax(next_token_logits, dim=-1)
                    next_token_ids = torch.multinomial(next_token_probs, num_samples=1)
            
            # For finished sequences, replace the generated token with EOS (or keep generating)
            if eos_token_id is not None:
                # Mark sequences that just generated EOS
                just_finished = (next_token_ids.squeeze(-1) == eos_token_id).to(device)
                finished_sequences = finished_sequences | just_finished
                
                # Optional: Replace tokens for already finished sequences with EOS
                # This ensures consistent behavior for finished sequences
                next_token_ids = torch.where(
                    finished_sequences.unsqueeze(-1), 
                    torch.full_like(next_token_ids, eos_token_id, device=device),
                    next_token_ids.to(device)
                )
            
            # Store generated token
            generated_tokens.append(next_token_ids)
            
            # Append to input sequence for next iteration
            input_ids = torch.cat([input_ids, next_token_ids], dim=-1)
    
    # Concatenate all generated tokens
    if generated_tokens:
        return torch.cat(generated_tokens, dim=-1)
    else:
        # Return empty tensor with correct shape if no tokens were generated
        return torch.empty((batch_size, 0), dtype=torch.long, device=device)


def _nucleus_sampling(logits: torch.Tensor, top_p: float) -> torch.Tensor:
    """
    Apply nucleus (top-p) sampling to logits.
    
    Args:
        logits: Logits tensor of shape (batch_size, vocab_size)
        top_p: Cumulative probability threshold
        
    Returns:
        Sampled token IDs of shape (batch_size, 1)
    """
    # Sort logits in descending order
    sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
    
    # Apply softmax to get probabilities
    sorted_probs = softmax(sorted_logits, dim=-1)
    
    # Calculate cumulative probabilities
    cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
    
    # Create mask for tokens to keep (cumulative prob <= top_p)
    # Always keep at least the first token (highest probability)
    mask = cumulative_probs <= top_p
    mask[..., 0] = True  # Always keep the most likely token
    
    # Zero out probabilities for tokens we don't want to sample from
    filtered_probs = torch.where(mask, sorted_probs, torch.zeros_like(sorted_probs))
    
    # Renormalize the filtered probabilities
    filtered_probs = filtered_probs / filtered_probs.sum(dim=-1, keepdim=True)
    
    # Sample from the filtered distribution
    sampled_sorted_indices = torch.multinomial(filtered_probs, num_samples=1)
    
    # Map back to original token IDs
    sampled_token_ids = sorted_indices.gather(-1, sampled_sorted_indices)
    
    return sampled_token_ids


def generate_text(
    model: torch.nn.Module,
    tokenizer,  # BPE tokenizer with encode/decode methods
    prompt: str,
    max_new_tokens: int = 50,
    temperature: float = 1.0,
    top_p: float = 1.0,
    device: str = "cpu"
) -> str:
    """
    Higher-level function to generate text from a string prompt.
    
    Args:
        model: The transformer language model
        tokenizer: Tokenizer with encode() and decode() methods, and eos_id attribute
        prompt: Input text prompt
        max_new_tokens: Maximum number of new tokens to generate
        temperature: Temperature for scaling logits
        top_p: Nucleus sampling threshold
        device: Device to run generation on
        
    Returns:
        Generated text string (prompt + generated tokens)
    """
    # Encode the prompt
    input_ids = torch.tensor(tokenizer.encode(prompt), device=device).unsqueeze(0)
    
    # Get EOS token ID from tokenizer if available
    eos_token_id_list = tokenizer.encode("<|endoftext|>")
    assert len(eos_token_id_list) == 1
    eos_token_id = eos_token_id_list[0]
    
    # Generate new tokens
    with torch.no_grad():
        generated_tokens = decode(
            model=model,
            input_ids=input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            eos_token_id=eos_token_id,
            device=device
        )
    
    # Combine original input with generated tokens
    full_sequence = torch.cat([input_ids, generated_tokens], dim=-1)
    
    # Decode back to text
    return tokenizer.decode(full_sequence.squeeze(0).tolist())

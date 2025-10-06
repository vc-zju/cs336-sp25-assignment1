Let us compute how much memory and compute running AdamW requires. Assume we are using
float32 for every tensor.
(a) How much peak memory does running AdamW require? Decompose your answer based on the
memory usage of the parameters, activations, gradients, and optimizer state. Express your answer
in terms of the batch_size and the model hyperparameters (vocab_size, context_length,
num_layers, d_model, num_heads). Assume d_ff = 4 × d_model.
For simplicity, when calculating memory usage of activations, consider only the following components:
- Embedding: batch_size * seq_len * d_model
- Transformer block: num_layers * batch_size * seq_len * (20 * d_model + 2 * seq_len * num_heads)
    - RMSNorm(s): batch_size * seq_len * d_model * 2
    - Multi-head self-attention sublayer: batch_size * seq_len * (5 * d_model + 2 * seq_len * num_heads)
        - QKV projections: batch_size * seq_len * 3 * d_model
        - Q⊤K matrix multiply: batch_size * seq_len * seq_len * num_heads
        - softmax: batch_size * seq_len * seq_len * num_heads
        - weighted sum of values: batch_size * seq_len * d_model
        - output projection: batch_size * seq_len * d_model
    - Position-wise feed-forward: batch_size * seq_len * 13 * d_model
        - W1 matrix multiply: batch_size * seq_len * 4 * d_model
        - SiLU: batch_size * seq_len * 4 * d_model
        - W3 matrix multiply: batch_size * seq_len * 4 * d_model
        - W2 matrix multiply: batch_size * seq_len * d_model
- final RMSNorm: batch_size * seq_len * d_model
- output embedding: batch_size * seq_len * vocab_size
- cross-entropy on logits: batch_size * seq_len * vocab_size

For weights size:
For embedding layer: 
- size: vocab_size * d_model 

For transformer blocks:
- one transformer block: 
    - attn: 
        - calc qkv: d_model * d_model * 3
        - calc output: d_model * d_model
    - ffn:
        - swiglu: 3 * d_model * d_ff
- all transformer blocks: num_layers * (4 * d_model * d_model + 3 * d_model * d_ff)

For output layer:
- size: d_model * vocab_size

Traniable parameters: 2 * vocab_size * d_model + num_layers * (4 * d_model * d_model + 3 * d_model * d_ff) = 2 * vocab_size * d_model + 16 * num_layers * d_model * d_model

Parameters: 2 * vocab_size * d_model + 16 * num_layers * d_model * d_model
gradients: 2 * vocab_size * d_model + 16 * num_layers * d_model * d_model
optimizer state: 4 * vocab_size * d_model + 32 * num_layers * d_model * d_model
activations: batch_size * seq_len * d_model + num_layers * batch_size * seq_len * (20 * d_model + 2 * seq_len * num_heads) + batch_size * seq_len * d_model + batch_size * seq_len * vocab_size * 2 = batch_size * seq_len * ((20 * num_layers + 2) * d_model + 2 * seq_len * num_heads * num_layers + 2 * vocab_size)
total: 8 * vocab_size * d_model + 64 * num_layers * d_model * d_model + batch_size * seq_len * ((20 * num_layers + 2) * d_model + 2 * seq_len * num_heads * num_layers + 2 * vocab_size)

(b) Instantiate your answer for a GPT-2 XL-shaped model to get an expression that only depends on the batch_size. What is the maximum batch size you can use and still fit within 80GB memory?

- vocab_size : 50,257
- context_length : 1,024
- num_layers : 48
- d_model : 1,600
- num_heads : 25
- d_ff : 6,400

total: 8 * vocab_size * d_model + 64 * num_layers * d_model * d_model + batch_size * seq_len * ((20 * num_layers + 2) * d_model + 2 * seq_len * num_heads * num_layers + 2 * vocab_size) = 8 * 50257 * 1600 + 64 * 48 * 1600 * 1600 + batch_size * 1024 * ((20 * 48 + 2) * 1600 + 2 * 1024 * 25 * 48 + 2 * 50257) = 8,507,609,600 + batch_size * 4,195,649,536
8,507,609,600 + batch_size * 4,195,649,536 = 80 * 1024 * 1024 * 1024 
batch_size = 18.44

(c) How many FLOPs does running one step of AdamW take?

12 * size

(d) Model FLOPs utilization (MFU) is defined as the ratio of observed throughput (tokens per second)
relative to the hardware’s theoretical peak FLOP throughput [Chowdhery et al., 2022]. An
NVIDIA A100 GPU has a theoretical peak of 19.5 teraFLOP/s for float32 operations. Assuming
you are able to get 50% MFU, how long would it take to train a GPT-2 XL for 400K steps and a
batch size of 1024 on a single A100? Following Kaplan et al. [2020] and Hoffmann et al. [2022],
assume that the backward pass has twice the FLOPs of the forward pass.

For embedding layer: 
- size: vocab_size * d_model 
- FLOPs: By index, don't consider this

For transformer blocks:
- one transformer block: 
    - attn: 
        - calc qkv: 
            - size: d_model * d_model * 3
            - FLOPs: batch_size * seq_len * d_model * d_model * 3 * 2
        - multihead attn
            - size: None
            - FLOPs: batch_size * num_heads * (seq_len * d_model / num_heads * seq_len + seq_len * seq_len * d_model / num_heads) * 2 = batch_size * (seq_len * d_model * seq_len + seq_len * seq_len * d_model) * 2 = batch_size * seq_len * d_model * seq_len * 4
        - calc output:
            - size: d_model * d_model
            - FLOPs: batch_size * seq_len * d_model * d_model * 2
    - ffn:
        - swiglu: 
            - size: 3 * d_model * d_ff
            - FLOPs: batch_size * seq_len * d_model * d_ff * 2 * 3
- all transformer blocks size: num_layers * (4 * d_model * d_model + 3 * d_model * d_ff)
- all transformer blocks FLOPs: num_layers * batch_size * seq_len * (6 * d_model * d_model + 2 * d_model * d_model + 6 * d_model * d_ff)

For output layer:
- size: d_model  * vocab_size
- FLOPs: batch_size * seq_len * d_model * vocab_size * 2

calc qkv: num_layers * batch_size * seq_len * d_model * d_model * 3 * 2 = 48 * 1 * 1024 * 1600 * 1600 * 3 * 2 = 754,974,720,000

multihead attn: num_layers * batch_size * seq_len * d_model * seq_len * 4 = 48 * 1 * 1024 * 1600 * 1024 * 4 = 322,122,547,200

calc output: num_layers * batch_size * seq_len * d_model * d_model * 2 = 48 * 1 * 1024 * 1600 * 1600 * 2 = 251,658,240,000

swiglu: num_layers * batch_size * seq_len * d_model * d_ff * 2 * 3 = 48 * 1 * 1024 * 1600 * 6400 * 2 * 3 = 3,019,898,880,000

output_layer: batch_size * seq_len * d_model * vocab_size * 2 = 1 * 1024 * 1600 * 50257 * 2 = 164,682,137,600

(754,974,720,000 + 322,122,547,200 + 251,658,240,000 + 3,019,898,880,000 + 164,682,137,600) * 1024 * 400,000 / (19.5 * 0.5 * (1024 ** 4)) = 172446039s = 1996d
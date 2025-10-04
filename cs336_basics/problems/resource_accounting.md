(a) Consider GPT-2 XL, which has the following configuration:
- vocab_size : 50,257
- context_length : 1,024
- num_layers : 48
- d_model : 1,600
- num_heads : 25
- d_ff : 6,400

Suppose we constructed our model using this configuration. How many trainable parameters
would our model have? Assuming each parameter is represented using single-precision floating
point, how much memory is required to just load this model?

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
- size: d_model  * vocab_size

Traniable parameters: 2 * vocab_size * d_model + num_layers * (4 * d_model * d_model + 3 * d_model * d_ff) = 2 * 50257 * 1600 + 48 * (4 * 1600 * 1600 + 3 * 1600 * 6400) = 2,126,902,400 ≈ 2e9

For fp16 parameter, this model loading need about 4G memory size.

(b) Identify the matrix multiplies required to complete a forward pass of our GPT-2 XL-shaped model. How many FLOPs do these matrix multiplies require in total? Assume that our input sequence has context_length tokens.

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

(c) Based on your analysis above, which parts of the model require the most FLOPs?

Apparently, swiglu require the most FLOPs

(d) Repeat your analysis with GPT-2 small (12 layers, 768 d_model, 12 heads), GPT-2 medium (24
layers, 1024 d_model, 16 heads), and GPT-2 large (36 layers, 1280 d_model, 20 heads). As the
model size increases, which parts of the Transformer LM take up proportionally more or less of
the total FLOPs?

For GPT-2 small (12 layers, 768 d_model, 12 heads)

calc qkv: num_layers * batch_size * seq_len * d_model * d_model * 3 * 2 = 12 * 1 * 1024 * 768 * 768 * 3 * 2 = 43,486,543,872

multihead attn: num_layers * batch_size * seq_len * d_model * seq_len * 4 = 12 * 1 * 1024 * 768 * 1024 * 4 = 38,654,705,664

calc output: num_layers * batch_size * seq_len * d_model * d_model * 2 = 12 * 1 * 1024 * 768 * 768 * 2 = 14,495,514,624

swiglu: num_layers * batch_size * seq_len * d_model * d_ff * 2 * 3 = 12 * 1 * 1024 * 768 * 4 * 768 * 2 * 3 = 173,946,175,488

output_layer: batch_size * seq_len * d_model * vocab_size * 2 = 1 * 1024 * 768 * 50257 * 2 = 79,047,426,048

For GPT-2 medium (24 layers, 1024 d_model, 16 heads)

calc qkv: num_layers * batch_size * seq_len * d_model * d_model * 3 * 2 = 24 * 1 * 1024 * 1024 * 1024 * 3 * 2 = 154,618,822,656

multihead attn: num_layers * batch_size * seq_len * d_model * seq_len * 4 = 24 * 1 * 1024 * 1024 * 1024 * 4 = 103,079,215,104

calc output: num_layers * batch_size * seq_len * d_model * d_model * 2 = 24 * 1 * 1024 * 1024 * 1024 * 2 = 51,539,607,552

swiglu: num_layers * batch_size * seq_len * d_model * d_ff * 2 * 3 = 24 * 1 * 1024 * 1024 * 4096 * 2 * 3 = 618,475,290,624

output_layer: batch_size * seq_len * d_model * vocab_size * 2 = 1 * 1024 * 1024 * 50257 * 2 = 105,396,568,064

For GPT-2 large (36 layers, 1280 d_model, 20 heads)

calc qkv: num_layers * batch_size * seq_len * d_model * d_model * 3 * 2 = 36 * 1 * 1024 * 1280 * 1280 * 3 * 2 = 362,387,865,600

multihead attn: num_layers * batch_size * seq_len * d_model * seq_len * 4 = 36 * 1 * 1024 * 1280 * 1024 * 4 = 193,273,528,320

calc output: num_layers * batch_size * seq_len * d_model * d_model * 2 = 36 * 1 * 1024 * 1280 * 1280 * 2 = 120,795,955,200

swiglu: num_layers * batch_size * seq_len * d_model * d_ff * 2 * 3 = 36 * 1 * 1024 * 1280 * 5120 * 2 * 3 = 1,449,551,462,400

output_layer: batch_size * seq_len * d_model * vocab_size * 2 = 1 * 1024 * 1280 * 50257 * 2 = 131,745,710,080

(e) Take GPT-2 XL and increase the context length to 16,384. How does the total FLOPs for one
forward pass change? How do the relative contribution of FLOPs of the model components
change?

calc qkv: num_layers * batch_size * seq_len * d_model * d_model * 3 * 2 = 48 * 1 * 16384 * 1600 * 1600 * 3 * 2 = 12,079,595,520,000

multihead attn: num_layers * batch_size * seq_len * d_model * seq_len * 4 = 48 * 1 * 16384 * 1600 * 16384 * 4 = 82,463,372,083,200

calc output: num_layers * batch_size * seq_len * d_model * d_model * 2 = 48 * 1 * 16384 * 1600 * 1600 * 2 = 4,026,531,840,000

swiglu: num_layers * batch_size * seq_len * d_model * d_ff * 2 * 3 = 48 * 1 * 16384 * 1600 * 6400 * 2 * 3 = 48,318,382,080,000

output_layer: batch_size * seq_len * d_model * vocab_size * 2 = 1 * 16384 * 1600 * 50257 * 2 = 2,634,914,201,600

Undoubtly, multihead attn part will take up more FLOPs ratio as context length increases
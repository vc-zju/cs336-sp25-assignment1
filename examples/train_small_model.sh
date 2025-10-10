#!/bin/bash
# Example training script for a small model suitable for experimentation

python -m cs336_basics.train.train \
    --vocab-size 32000 \
    --context-length 512 \
    --d-model 256 \
    --num-layers 6 \
    --num-heads 8 \
    --d-ff 1024 \
    --batch-size 16 \
    --max-iters 5000 \
    --learning-rate 5e-4 \
    --min-learning-rate 5e-5 \
    --warmup-iters 500 \
    --cosine-cycle-iters 4000 \
    --weight-decay 0.1 \
    --grad-clip 1.0 \
    --log-interval 50 \
    --eval-interval 250 \
    --checkpoint-interval 500 \
    --checkpoint-dir checkpoints/small_model \
    --use-wandb \
    --wandb-project cs336-small-model \
    --wandb-run-name small-model-experiment

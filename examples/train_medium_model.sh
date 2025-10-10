#!/bin/bash
# Example training script for a medium-sized model

python -m cs336_basics.train.train \
    --vocab-size 32000 \
    --context-length 1024 \
    --d-model 768 \
    --num-layers 12 \
    --num-heads 12 \
    --d-ff 3072 \
    --batch-size 8 \
    --max-iters 10000 \
    --learning-rate 3e-4 \
    --min-learning-rate 3e-5 \
    --warmup-iters 1000 \
    --cosine-cycle-iters 8000 \
    --weight-decay 0.1 \
    --beta1 0.9 \
    --beta2 0.95 \
    --grad-clip 1.0 \
    --log-interval 100 \
    --eval-interval 500 \
    --checkpoint-interval 1000 \
    --checkpoint-dir checkpoints/medium_model \
    --use-wandb \
    --wandb-project cs336-medium-model

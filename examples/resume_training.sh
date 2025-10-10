#!/bin/bash
# Example script for resuming training from a checkpoint

python -m cs336_basics.train.train \
    --vocab-size 32000 \
    --context-length 1024 \
    --d-model 768 \
    --num-layers 12 \
    --num-heads 12 \
    --d-ff 3072 \
    --batch-size 8 \
    --max-iters 20000 \
    --learning-rate 3e-4 \
    --min-learning-rate 3e-5 \
    --warmup-iters 1000 \
    --cosine-cycle-iters 16000 \
    --checkpoint-dir checkpoints/medium_model \
    --resume-from checkpoints/medium_model/checkpoint_latest.pt \
    --use-wandb \
    --wandb-project cs336-resumed-training

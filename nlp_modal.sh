#!/bin/bash

# Config for permanent storage

# Configuration parameters
DATASET="markov_chain"              # Dataset type: "markov_chain" or "anchor"
NUM_SAMPLES="400000"            # 400000 * 30 (Epochs) / 1000 (batch_size) = 12000 steps
BATCH_SIZE="1000"
SEQ_LENGTH="10"
VOCAB_SIZE="201"
D_MODEL="128"
D_K="128"
D_V="128"
D_FF="640"
INIT_LR="1e-2"
BETA_1="0.9"
BETA_2="0.999"
WEIGHT_DECAY="0.0"

GPU="T4"
# Load from `.env` file if it exists
if [ -f ".env" ]; then
    WANDB_KEY=$(grep "^WANDB_KEY=" .env | cut -d '=' -f2- | tr -d '"'\')
fi

# Execute Modal command
WANDB_KEY="$WANDB_KEY" DATASET="$DATASET" MODAL_GPU="$GPU" BATCH_SIZE="$BATCH_SIZE" INIT_LR="$INIT_LR" BETA_1="$BETA_1" python -m modal run --detach remote_task_nlp.py \
    --num-samples="$NUM_SAMPLES" \
    --batch-size="$BATCH_SIZE" \
    --seq-length="$SEQ_LENGTH" \
    --vocab-size="$VOCAB_SIZE" \
    --d-model="$D_MODEL" \
    --d-k="$D_K" \
    --d-v="$D_V" \
    --d-ff="$D_FF" \
    --init-lr="$INIT_LR" \
    --beta-1="$BETA_1" \
    --beta-2="$BETA_2" \
    --weight-decay="$WEIGHT_DECAY"
#!/bin/bash

# Config for permanent storage

# Configuration parameters
DATASET="anchor"              # Dataset type: "markov_chain" or "anchor"
NUM_SAMPLES="400000"            # 400000 * 30 (Epochs) / 1000 (batch_size) = 12000 steps
BATCH_SIZE="1000"
SEQ_LENGTH="10"
NUM_ANCHORS="5"
VOCAB_SIZE="201"
D_MODEL="640"
D_K="640"
D_V="640"
D_FF="1280"
INIT_LR="1e-4"

GPU="T4"
# Load from `.env` file if it exists
if [ -f ".env" ]; then
    WANDB_KEY=$(grep "^WANDB_KEY=" .env | cut -d '=' -f2- | tr -d '"'\')
fi

# Execute Modal command
WANDB_KEY="$WANDB_KEY" DATASET="$DATASET" MODAL_GPU="$GPU" NUM_SAMPLES="$NUM_SAMPLES" INIT_LR="$INIT_LR" python -m modal run --detach remote_task_nlp.py \
    --num-samples="$NUM_SAMPLES" \
    --batch-size="$BATCH_SIZE" \
    --seq-length="$SEQ_LENGTH" \
    --num-anchors="$NUM_ANCHORS" \
    --vocab-size="$VOCAB_SIZE" \
    --d-model="$D_MODEL" \
    --d-k="$D_K" \
    --d-v="$D_V" \
    --d-ff="$D_FF" \
    --init-lr="$INIT_LR"
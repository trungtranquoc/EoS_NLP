#!/bin/bash

# Config for permanent storage

# Configuration parameters
DATASET="markov_chain"              # Dataset type: "markov_chain" or "anchor"
NUM_SAMPLES="50000"
BATCH_SIZE="1000"
SEQ_LENGTH="20"
NUM_ANCHORS="4"
VOCAB_SIZE="100"
D_MODEL="128"
D_K="128"
D_V="128"
D_FF="256"
ETD="1e-3"
PEAK_LR="1e-3"

GPU="A100"
# Load from `.env` file if it exists
if [ -f ".env" ]; then
    WANDB_KEY=$(grep "^WANDB_KEY=" .env | cut -d '=' -f2- | tr -d '"'\')
fi

# Execute Modal command
WANDB_KEY="$WANDB_KEY" DATASET="$DATASET" MODAL_GPU="$GPU" NUM_SAMPLES="$NUM_SAMPLES" python -m modal run --detach running_modal.py \
    --num-samples="$NUM_SAMPLES" \
    --batch-size="$BATCH_SIZE" \
    --seq-length="$SEQ_LENGTH" \
    --num-anchors="$NUM_ANCHORS" \
    --vocab-size="$VOCAB_SIZE" \
    --d-model="$D_MODEL" \
    --d-k="$D_K" \
    --d-v="$D_V" \
    --d-ff="$D_FF" \
    --peak-lr="$PEAK_LR" \
    --etd="$ETD"
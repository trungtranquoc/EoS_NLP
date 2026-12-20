#!/bin/bash

# Config for permanent storage

# Configuration parameters
NUM_SAMPLES="100000"            # 400000 * 30 (Epochs) / 1000 (batch_size) = 12000 steps
BATCH_SIZE="2000"
SEQ_LENGTH="19"
VOCAB_SIZE="4"
D_MODEL="256"
BETA="0.8"
PI_1="0.75"

EPOCHS="100"  # Number of epochs to train
INIT_LR="1.5e-4"
T_MAX="200"
WEIGHT_DECAY="0"
WARMUP_MULT="15"
WARMUP_EPOCHS="10"   # Constant Learning Rate
# BETA_1="0.9"
# BETA_2="0.999"

GPU="A10G"
# Load from `.env` file if it exists
if [ -f ".env" ]; then
    WANDB_KEY=$(grep "^WANDB_KEY=" .env | cut -d '=' -f2- | tr -d '"'\')
fi

# Execute Modal command
WANDB_KEY="$WANDB_KEY" DATASET="$DATASET" MODAL_GPU="$GPU" NUM_SAMPLES="$NUM_SAMPLES" python -m modal run --detach dilution_task.py \
    --num-samples="$NUM_SAMPLES" \
    --batch-size="$BATCH_SIZE" \
    --seq-length="$SEQ_LENGTH" \
    --vocab-size="$VOCAB_SIZE" \
    --d-model="$D_MODEL" \
    --init-lr="$INIT_LR" \
    --pi-1="$PI_1" \
    --beta="$BETA" \
    --t-max-epochs="$T_MAX" \
    --weight-decay="$WEIGHT_DECAY" \
    --warmup-mult="$WARMUP_MULT" \
    --warmup-epochs="$WARMUP_EPOCHS" \
    --epochs="$EPOCHS" \

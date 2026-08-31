#!/bin/bash

# Configuration parameters
DATASET="cifar10"              # Dataset type: "markov_chain" or "anchor"
NUM_SAMPLES="50000"
BATCH_SIZE="1000"
IN_CHANNELS="3"
IMG_SIZE="32"
PATCH_SIZE="4"
D_MODEL="128"
D_K="128"
D_V="128"
D_FF="256"
NUM_CLASSES="10"
ETD="1e-3"
PEAK_LR="1e-3"

GPU="L4"

# Load from `.env` file if it exists
if [ -f ".env" ]; then
    WANDB_KEY=$(grep "^WANDB_KEY=" .env | cut -d '=' -f2- | tr -d '"'\')
fi

# Execute Modal command
WANDB_KEY="$WANDB_KEY" DATASET="$DATASET" MODAL_GPU="$GPU" python -m modal run --detach remote_task_vision.py \
    # --num-samples="$NUM_SAMPLES" \
    --batch-size="$BATCH_SIZE" \
    --in-channels="$IN_CHANNELS" \
    --img-size="$IMG_SIZE" \
    --patch-size="$PATCH_SIZE" \
    --d-model="$D_MODEL" \
    --d-k="$D_K" \
    --d-v="$D_V" \
    --d-ff="$D_FF" \
    --peak-lr="$PEAK_LR" \
    --etd="$ETD"
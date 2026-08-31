from collections import defaultdict
from pathlib import Path
import modal
import os

MODAL_GPU = os.environ.get("MODAL_GPU", "T4")  # Default to T4 if not set
DATASET = os.environ.get("DATASET", "markov_chain")  # Default to markov_chain if not set

# 1. Define the pinned dependencies list
requirements = [
    "numpy>=1.22.4,<2.0.0",            # Bumped for native Python 3.10 wheels
    "tqdm", "wandb", "scipy"
]

# 2. Configure the Image & Persistent Storage
dataset_volume = modal.Volume.from_name("dataset-volume", create_if_missing=True)

pytorch_image = modal.Image.debian_slim(python_version="3.10").pip_install(
        "torch>=2.2.0",
        "torchvision", 
        "torchaudio",
        extra_index_url="https://download.pytorch.org/whl/cu113",
        extra_options="-q"
    ).env({"DATASETS_FOLDER": "/working/datasets"})

pytorch_image = pytorch_image.pip_install(*requirements, extra_options="-q")

# Upload the local directories to the remote environment
CURRENT_DIR = Path(__file__).parent
uploaded_dirs = ["data", "src", "utils"]
for dir in uploaded_dirs:
    pytorch_image = pytorch_image.add_local_dir(
        local_path=str(CURRENT_DIR / dir),
        remote_path=f"/root/{dir}"
    )

app = modal.App(f"transformer-vision-EoS-{DATASET}")

@app.function(
    image=pytorch_image,
    gpu=MODAL_GPU,
    cpu=1,
    memory=16 * 1024,  # 16 GB
    timeout=6 * 3600,  # 6 hours
    volumes={"/working/datasets": dataset_volume}, # Maps the volume to the environment path
    # secrets=[modal.Secret.from_name("my-env")]
)
def run_pytorch_pipeline(dataset, batch_size, in_channels, img_size, patch_size, 
                 d_model, d_k, d_v, d_ff, num_classes, peak_lr=1.5e-4, etd=1e-3, wandb_key: str = ""):
    import torch
    import sys
    import os
    import random
    import time
    import wandb
    import torch.optim as optim
    import torch.nn as nn
    from tqdm import tqdm

    import calendar
    from datetime import datetime

    wandb.login(key=wandb_key)
    wandb.init(project=f"{dataset}-condensation", name=f"vision_{dataset}_{calendar.month_abbr[datetime.now().month]}_{datetime.now().day}", config={
        "batch_size": batch_size,
        "in_channels": in_channels,
        "img_size": img_size,
        "patch_size": patch_size,
        "d_model": d_model,
        "d_k": d_k,
        "d_v": d_v,
        "d_ff": d_ff,
        "peak_lr": peak_lr,
        "etd": etd
    })

    sys.path.append("/root")
    sys.path.append("/root/src")

    from torch.utils.data import TensorDataset, DataLoader
    from data.cifar_10 import load_cifar_10
    from src.vision_classification_transformer import ImageClassificationTransformer
    from utils.scheduler import get_lr_multiplier
    from utils.observation import get_condense_condition1_modified, get_condense_condition2_modified, get_smoothed_rank
    from utils.hessian_value import get_hessian_eigenvalues

    torch.cuda.set_device(0)  # Set the device to GPU 0
    if torch.cuda.is_available():
        torch.set_default_device('cuda')

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    print("Current device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")

    transformer = ImageClassificationTransformer(in_channels, img_size, patch_size, d_model, d_k, d_v, d_ff, num_classes).to(device)
    # print("Network device:", next(transformer.parameters()).device)

    print(f"Training Transformer model for {dataset} | Transformer-based Image Classification function with setup:")

    print(f"\td_model: {d_model}, d_k: {d_k}, d_v: {d_v}, d_ff: {d_ff}, etd: {etd}")
    print(f"\tNumber of parameters in the model: {sum(p.numel() for p in transformer.parameters() if p.requires_grad)}")
    print(f"Running on device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")

    print("2 / learning rate:", 2 / peak_lr)

    criterion = nn.CrossEntropyLoss(ignore_index=0)
    optimizer = optim.AdamW(transformer.parameters(), lr=peak_lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0)
    scheduler = optim.lr_scheduler.LambdaLR(
        optimizer, 
        lr_lambda=lambda epoch: get_lr_multiplier(epoch, warmup_epochs=10, warmup_mult=15.0, total_epochs=30)
    )

    # Load data
    if dataset == "cifar10":
        train_dataset, test_dataset = load_cifar_10()
    
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size,  # Typically 1,000 for this synthetic experiment
        shuffle=True,           # Shuffle to break sequential dependency every epoch
        pin_memory=False,        # Speeds up Host-to-Device (CPU-to-GPU) transfer
        drop_last=False,
        generator=torch.Generator(device=device)
    )

    transformer.train()
    epochs = 30
    # pbar = tqdm(range(epochs), desc=f"Training epoch", unit="epoch")
    pbar = range(epochs)

    for epoch in pbar:
        running_loss = 0.0
        num_batches = 0

        current_lr = scheduler.get_last_lr()
        epoch_pbar = tqdm(enumerate(train_loader), desc=f"Epoch {epoch+1}/{epochs}", unit="batch", total=len(train_loader), leave=False)

        for batch_idx, (batch_seqs, batch_labels) in epoch_pbar:
            optimizer.zero_grad()
            logits = transformer(batch_seqs.to(device))
            loss = criterion(logits, batch_labels)
            loss.backward()

            # Gradient clipping to prevent exploding gradients
            torch.nn.utils.clip_grad_norm_(transformer.parameters(), max_norm=1.0)

            optimizer.step()
            scheduler.step()

            running_loss += loss.item()
            num_batches += 1
    
            if batch_idx % 20 == 0:  # Log every 20 batches
                ffn_params = [p for p in transformer.feed_forward_layer.parameters() if p.requires_grad]
                attention_params = [p for p in transformer.attention_layer.parameters() if p.requires_grad]

                full_sharpness = get_hessian_eigenvalues(transformer, criterion, train_loader, neigs=1, physical_batch_size=batch_size)[0]
                ffn_sharpness = get_hessian_eigenvalues(transformer, criterion, train_loader, neigs=1, physical_batch_size=batch_size, trainable_params=ffn_params)[0]
                attention_sharpness = get_hessian_eigenvalues(transformer, criterion, train_loader, neigs=1, physical_batch_size=batch_size, trainable_params=attention_params)[0]

                wandb.log({"loss": loss.item(), "full_sharpness": full_sharpness.item(), "ffn_sharpness": ffn_sharpness.item(), "attention_sharpness": attention_sharpness.item()})
                epoch_pbar.set_postfix({"loss": loss.item(), "full_sharpness": full_sharpness.item(), "ffn_sharpness": ffn_sharpness.item(), "attention_sharpness": attention_sharpness.item()})

        avg_loss = running_loss / num_batches

        wandb.log({"avg_loss": avg_loss, "lr": current_lr[0]})

    wandb.finish()

@app.local_entrypoint()
def main(dataset: str=DATASET, batch_size: int = 1000, in_channels: int = 3, img_size: int = 32, patch_size: int = 4, 
                 d_model: int = 128, d_k: int = 128, d_v: int = 128, d_ff: int = 256, 
                 num_classes: int = 10, peak_lr: float = 1e-3, etd: float = 1e-3):
    wandb_key = os.environ.get("WANDB_KEY", "")
    # print(f"Running with WANDB_KEY: {wandb_key}")

    run_pytorch_pipeline.remote(dataset, batch_size, in_channels, img_size, patch_size, d_model, d_k, d_v, d_ff, num_classes, peak_lr, etd, wandb_key)
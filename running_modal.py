from collections import defaultdict
from pathlib import Path
import modal
import os

MODAL_GPU = os.environ.get("MODAL_GPU", "T4")  # Default to T4 if not set
DATASET = os.environ.get("DATASET", "markov_chain")  # Default to markov_chain if not set
NUM_SAMPLES = int(os.environ.get("NUM_SAMPLES", "400000"))  # Default to 400000 if not set

# Get the absolute path to the directory containing this current file
CURRENT_DIR = Path(__file__).parent

# 1. Define the pinned dependencies list
requirements = [
    "numpy>=1.22.4,<2.0.0",            # Bumped for native Python 3.10 wheels
    "tqdm", "wandb", "scipy"
]

# 2. Configure the Image
pytorch_image = modal.Image.debian_slim(python_version="3.10").pip_install(
        "torch>=2.2.0",
        "torchvision", 
        "torchaudio",
        extra_index_url="https://download.pytorch.org/whl/cu113",
        extra_options="-q"
    )

pytorch_image = pytorch_image.pip_install(*requirements, extra_options="-q")

uploaded_dirs = ["data", "src", "utils"]
for dir in uploaded_dirs:
    pytorch_image = pytorch_image.add_local_dir(
        local_path=str(CURRENT_DIR / dir),
        remote_path=f"/root/{dir}"
    )

app = modal.App(f"transformer-condensation-{DATASET}-{NUM_SAMPLES}")

@app.function(
    image=pytorch_image,
    gpu=MODAL_GPU,
    cpu=1,
    memory=16 * 1024,  # 16 GB
    timeout=6 * 3600,  # 6 hours
    # secrets=[modal.Secret.from_name("my-env")]
)
def run_pytorch_pipeline(dataset, num_samples, batch_size, seq_length, vocab_size, 
         d_model, d_k, d_v, d_ff, peak_lr=1.5e-4, etd=1e-3, num_anchors=5, wandb_key: str = ""):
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
    wandb.init(project=f"{dataset}-condensation", name=f"{calendar.month_abbr[datetime.now().month]}_{datetime.now().day}", config={
        "num_samples": num_samples,
        "batch_size": batch_size,
        "seq_length": seq_length,
        "vocab_size": vocab_size,
        "d_model": d_model,
        "d_k": d_k,
        "d_v": d_v,
        "d_ff": d_ff,
        "peak_lr": peak_lr,
        "etd": etd
    })

    sys.path.append("/root")

    from torch.utils.data import TensorDataset, DataLoader
    from data.anchor_data import generate_anchor_dataset
    from src.transformer_binary_single_layer import TokenPredictionModel
    from utils.scheduler import get_lr_multiplier
    from utils.observation import get_condense_condition1_modified, get_condense_condition2_modified, get_smoothed_rank
    from utils.hessian_value import get_hessian_eigenvalues

    torch.cuda.set_device(0)  # Set the device to GPU 0
    if torch.cuda.is_available():
        torch.set_default_device('cuda')

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    print("Current device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")

    transformer = TokenPredictionModel(d_model, vocab_size*2+1, seq_length, d_k, d_v, d_ff, etd=1e-3).to(device)
    # print("Network device:", next(transformer.parameters()).device)

    print("Training Transformer model for Anchor function with setup:")
    print(f"\tnum_samples: {num_samples}, seq_length: {seq_length}, num_anchors: {num_anchors}, vocab_size: {vocab_size} (in output layer: {vocab_size*2+1})")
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
    if dataset == "anchor":
        dataset = generate_anchor_dataset(num_samples=num_samples, seq_length=seq_length, num_anchors=num_anchors, vocabulary_size=vocab_size)
    elif dataset == "markov_chain":
        from data.markov_chain import get_markov_chain_data
        dataset = get_markov_chain_data(num_samples=num_samples, seq_len=seq_length, vocab_size=vocab_size, beta=0.2)
    
    train_loader = DataLoader(
        dataset, batch_size=batch_size,  # Typically 1,000 for this synthetic experiment
        shuffle=True,           # Shuffle to break sequential dependency every epoch
        pin_memory=False,        # Speeds up Host-to-Device (CPU-to-GPU) transfer
        drop_last=False,
        generator=torch.Generator(device='cuda')
    )

    transformer.train()
    epochs = 30
    # pbar = tqdm(range(epochs), desc=f"Training epoch", unit="epoch")
    pbar = range(epochs)

    module_names = ['attention_layer.W_q.weight', 'attention_layer.W_k.weight', 'attention_layer.W_v.weight', 
                    'feed_forward_layer.ffn_1.weight', 'feed_forward_layer.ffn_2.weight', 
                    'projection_layer.weight', 'input_embedding.weight']

    for epoch in pbar:
        running_loss = 0.0
        num_batches = 0

        current_lr = scheduler.get_last_lr()
        epoch_pbar = tqdm(enumerate(train_loader), desc=f"Epoch {epoch+1}/{epochs}", unit="batch", total=len(train_loader), leave=False)

        for batch_idx, (batch_seqs, batch_labels) in epoch_pbar:
            optimizer.zero_grad()
            output = transformer(batch_seqs.to(device))
            loss = criterion(output, batch_labels.contiguous().view(-1).to(device))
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
        wandb.log({"condense_cond_num1": get_condense_condition1_modified(model=transformer),
                   "condense_cond_num2": get_condense_condition2_modified(model=transformer)})
        for name, param in transformer.named_parameters():    
            wandb.log({f"{name}_norm": param.data.norm(2).item()})
            if name in module_names:
                wandb.log({f"{name}_smoothed_rank": get_smoothed_rank(param.data)})

        wandb.log({"avg_loss": avg_loss, "lr": current_lr[0]})

    wandb.finish()

@app.local_entrypoint()
def main(dataset: str=DATASET, num_samples: int = 400000, batch_size: int = 1000, seq_length: int = 10, vocab_size: int = 100, 
         d_model: int = 640, d_k: int = 640, d_v: int = 640, d_ff: int = 1280, peak_lr: float = 1.5e-3, etd: float = 1e-3, num_anchors: int=5):
    wandb_key = os.environ.get("WANDB_KEY", "")
    # print(f"Running with WANDB_KEY: {wandb_key}")

    run_pytorch_pipeline.remote(dataset, num_samples, batch_size, seq_length, vocab_size, d_model, d_k, d_v, d_ff, peak_lr, etd, num_anchors, wandb_key)
from collections import defaultdict
from pathlib import Path
import modal
import os
import copy

from utils.hessian_value import get_adam_preconditioner


MODAL_GPU = os.environ.get("MODAL_GPU", "T4")  # Default to T4 if not set
DATASET = os.environ.get("DATASET", "markov_chain")  # Default to markov_chain if not set
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "1000"))  # Default to 1000 if not set
INIT_LR = float(os.environ.get("INIT_LR", "1e-5"))  # Default to 1e-5 if not set
BETA_1 = float(os.environ.get("BETA_1", "0.9"))  # Default to 0.9 if not set

# Get the absolute path to the directory containing this current file
CURRENT_DIR = Path(__file__).parent

# 1. Define the pinned dependencies list
requirements = [
    "numpy>=1.22.4,<2.0.0",            # Bumped for native Python 3.10 wheels
    "tqdm", "wandb", "scipy", "matplotlib"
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

app = modal.App(f"condensation-{DATASET}-#{BATCH_SIZE}_LR {INIT_LR}_No Schedule_BETA {BETA_1}")

@app.function(
    image=pytorch_image,
    gpu=MODAL_GPU,
    cpu=2,
    memory=32 * 1024,  # 32 GB
    timeout=8 * 3600,  # 8 hours
    
    # secrets=[modal.Secret.from_name("my-env")]
)
def run_pytorch_pipeline(dataset, num_samples, batch_size, seq_length, vocab_size, d_model, d_k, d_v, d_ff, 
                         warmup_epochs=10, warmup_mult=15, t_max_epochs=200, init_lr=1e-5, wandb_key: str = "", 
                         beta_1: float = 0.9, beta_2: float = 0.999, weight_decay: float = 0.0, total_global_steps: int = 12000):
    import torch
    import sys
    import os
    import random
    import time
    import wandb
    import torch.optim as optim
    import torch.nn as nn
    from tqdm import tqdm
    import numpy as np

    import calendar
    from datetime import datetime
    
    epochs = total_global_steps // (num_samples // batch_size)  # Calculate epochs based on total global steps

    wandb.login(key=wandb_key)
    wandb.init(project=f"condensation-eos", name=f"{calendar.month_abbr[datetime.now().month]}_{datetime.now().day}_{dataset}_{batch_size}_{init_lr}_{beta_1}", config={
        "num_samples": num_samples, "batch_size": batch_size,
        "seq_length": seq_length, "vocab_size": vocab_size,
        "d_model": d_model, "d_k": d_k, "d_v": d_v, "d_ff": d_ff,
        "beta_1": beta_1, "beta_2": beta_2, "weight_decay": weight_decay,
        "init_lr": init_lr, "epochs": epochs,
    })

    sys.path.append("/root")
    sys.path.append("/root/src")
    sys.path.append("/root/utils")
    sys.path.append("/root/data")

    from torch.utils.data import TensorDataset, DataLoader
    from data import sample_markov_data, sample_anchor_data
    from one_layer_transformer import OneLayerTransformer
    from utils.scheduler import get_optimizer, get_scheduler
    from utils.observation import get_condense_condition1_modified, get_condense_condition2_modified, get_smoothed_rank
    from utils.wandb_track import wandb_observation
    from utils.criterion import CrossEntropyLoss
    from utils.wandb_track import wandb_observation_sharpness

    # Reset default tensor creation to CPU
    torch.set_default_device("cpu")
    
    # Device configuration
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    
    if device.type == "cuda":
        torch.cuda.set_device(device)
    print("Current device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")

    # 1. Load dataset
    if dataset == 'anchor':
        sequences, labels = sample_anchor_data(num_samples=num_samples, seq_len=seq_length, synonym=2)
    elif dataset == 'markov_chain':
        sequences, labels = sample_markov_data(num_samples=num_samples, seq_len=seq_length, num_states=vocab_size, beta=0.1, pi_1=0.5)

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')        
    sequences = torch.as_tensor(sequences, dtype=torch.long, device="cpu")
    labels = torch.as_tensor(labels, dtype=torch.long, device="cpu")
    train_dataset = TensorDataset(sequences, labels)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, pin_memory=(device.type == "cuda"), num_workers=0)
    
    # 2. Get the abridged sample size for HVP (sharpness tracking)
    num_batches = len(train_loader)
    print(f"Number of batches in the training dataset: {num_batches} | Total training epochs: {epochs} | Total global steps: {total_global_steps}")

    # Fast abridged tensor subset for HVP (sharpness tracking)
    num_samples = len(sequences)
    abridged_sample_size = int(num_samples * 0.05)
    
    subset_indices = torch.as_tensor(np.random.choice(num_samples, abridged_sample_size, replace=False), dtype=torch.long)
    
    abridged_sequence_set = sequences[subset_indices]
    abridged_label_set = labels[subset_indices]

    print(f"Number of abridged samples for HVP: {len(abridged_sequence_set)}")
    
    # 3. Get the model, optimizer, scheduler, and criterion
    transformer = OneLayerTransformer(vocab_size=vocab_size, embedding_dim=d_model, d_k=d_k, d_v=d_v, d_fc=d_ff).to(device)
    optimizer = get_optimizer(transformer, betas=(beta_1, beta_2), lr=init_lr, weight_decay=weight_decay)
    scheduler = get_scheduler(optimizer, len(train_loader), warmup_epochs=warmup_epochs, warmup_mult=warmup_mult, t_max_epochs=t_max_epochs)
    criterion = CrossEntropyLoss()
    
    print("Current device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
    print("Training Transformer model for Anchor function with setup:")
    print(f"\td_model: {d_model}, d_k: {d_k}, d_v: {d_v}, d_ff: {d_ff}")
    print(f"\tNumber of parameters in the model: {sum(p.numel() for p in transformer.parameters() if p.requires_grad)}")
    print(f"Running on device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    
    transformer.train()
    pbar = tqdm(range(epochs), desc=f"Training epoch", unit="epoch")

    module_names = ['attention.W_q.weight', 'attention.W_k.weight', 'attention.W_v.weight', 'fc1.weight', 'fc2.weight']
    global_step = 0
    global_epoch = 0
    
    for epoch in range(epochs):
        running_loss = 0.0
        
        pbar = tqdm(train_loader, desc=f"Epoch 0", unit="batch") if epoch == 0 else train_loader

        for inputs, targets in pbar:
            optimizer.zero_grad()
            outputs = transformer(inputs.to(device))
            loss = criterion(outputs, targets.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(transformer.parameters(), max_norm=1.0)  # Gradient clipping
            old_state = {name: value.detach().clone() for name, value in transformer.state_dict().items()}

            lr = optimizer.param_groups[0]["lr"]
            running_loss += loss.item() / num_batches

            wandb.log({
                "batch_loss": loss.item(), "global_step": global_step, "global_epoch": global_epoch
            })
            
            optimizer.step()
            # scheduler.step()

            # Only compute every 25 epochs step
            if global_step % 25 == 0:
                print(f"\n{'=' * 75}")
                print(f" Step: {global_step:05d} / {total_global_steps} | Train Loss: {loss.item():.6f}")
                print(f"{'-' * 75}")
                print(f"{'Metric':<20} {'Q':>10} {'K':>10} {'V':>10} {'fc1':>10} {'fc2':>10}")
                print(f"{'-' * 75}")
                
                observation_dict = wandb_observation(transformer, old_state, module_names, criterion, train_loader, batch_size)
                print(
                    f"{'Effective rank':<20} "
                    f"{observation_dict['attention.W_q.weight_effective_rank']:>10.4f} {observation_dict['attention.W_k.weight_effective_rank']:>10.4f} {observation_dict['attention.W_v.weight_effective_rank']:>10.4f} "
                    f"{observation_dict['fc1.weight_effective_rank']:>10.4f} {observation_dict['fc2.weight_effective_rank']:>10.4f}"
                )
                print(
                    f"{'Norm':<20} "
                    f"{observation_dict['attention.W_q.weight_norm']:>10.4f} {observation_dict['attention.W_k.weight_norm']:>10.4f} {observation_dict['attention.W_v.weight_norm']:>10.4f} "
                    f"{observation_dict['fc1.weight_norm']:>10.4f} {observation_dict['fc2.weight_norm']:>10.4f}"
                )
                print(
                    f"{'Norm change':<20} "
                    f"{observation_dict['attention.W_q.weight_update_norm']:>10.4f} {observation_dict['attention.W_k.weight_update_norm']:>10.4f} {observation_dict['attention.W_v.weight_update_norm']:>10.4f} "
                    f"{observation_dict['fc1.weight_update_norm']:>10.4f} {observation_dict['fc2.weight_update_norm']:>10.4f}"
                )
                
                observation_dict["global_step"] = global_step
                observation_dict["global_epoch"] = global_epoch
                
                wandb.log(observation_dict)

                if global_step % 50 == 0:
                    # Compute sharpness
                    # observation_dict = wandb_observation_sharpness(transformer, criterion, optimizer, abridged_sequence_set.to(device), abridged_label_set.to(device), batch_size)
                    full_sharpness = wandb_observation_sharpness(transformer, criterion, optimizer, 
                                            abridged_sequence_set.to(device), abridged_label_set.to(device), use_preconditioner=True)
                    
                    ffn_params = [p for p in transformer.fc1.parameters() if p.requires_grad] + [p for p in transformer.fc2.parameters() if p.requires_grad]
                    ffn_sharpness = wandb_observation_sharpness(transformer, criterion, optimizer, 
                                            abridged_sequence_set.to(device), abridged_label_set.to(device), ffn_params, use_preconditioner=True)

                    v_params = [p for p in transformer.attention.W_v.parameters()]
                    q_params = [p for p in transformer.attention.W_q.parameters()]
                    k_params = [p for p in transformer.attention.W_k.parameters()]
                    v_sharpness = wandb_observation_sharpness(transformer, criterion, optimizer, abridged_sequence_set.to(device), abridged_label_set.to(device), 
                                                v_params, use_preconditioner=True)
                    qk_sharpness = wandb_observation_sharpness(transformer, criterion, optimizer, abridged_sequence_set.to(device), abridged_label_set.to(device), 
                                                q_params + k_params, use_preconditioner=True)
                    attention_sharpness = wandb_observation_sharpness(transformer, criterion, optimizer, abridged_sequence_set.to(device), abridged_label_set.to(device), 
                                                v_params + q_params + k_params, use_preconditioner=True)

                    stable_sharpness_threshold = (2 - 2*beta_1) / lr

                    print(
                        f"{'Sharpness':<20} {full_sharpness:>10.4f}"
                    )
                    print(f"{'FFN Sharpness':<20} {ffn_sharpness:>10.4f}")
                    print(f"{'Attention Sharpness':<20} {attention_sharpness:>10.4f}")
                    print(f"{'V Sharpness':<20} {v_sharpness:>10.4f}")
                    print(f"{'QK Sharpness':<20} {qk_sharpness:>10.4f}")
                    print(f"{'Stable sharpness':<20} {stable_sharpness_threshold:>10.4f}")

                    wandb.log({
                        "full_sharpness": full_sharpness, 
                        "ffn_sharpness": ffn_sharpness,
                        "attention_sharpness": attention_sharpness,
                        "v_sharpness": v_sharpness,
                        "qk_sharpness": qk_sharpness,
                        "stable_sharpness": stable_sharpness_threshold,
                        "global_step": global_step, "global_epoch": global_epoch
                    })

            global_step += 1
            global_epoch += 1 / num_batches    # keep track of accumulated number of epoch

        wandb.log({"epoch_loss": running_loss, "global_step": global_step, "global_epoch": global_epoch})
        
    wandb.finish()

@app.local_entrypoint()
def main(dataset: str=DATASET, num_samples: int = 400000, batch_size: int = 1000, seq_length: int = 10, vocab_size: int = 20, 
         d_model: int = 128, d_k: int = 128, d_v: int = 128, d_ff: int = 640, init_lr: float = 1.5e-3, beta_1: float = 0.9, beta_2: float = 0.999, weight_decay: float = 0.0):
    wandb_key = os.environ.get("WANDB_KEY", "")
    run_pytorch_pipeline.spawn(dataset, num_samples, batch_size, seq_length, vocab_size, d_model, d_k, d_v, d_ff, init_lr=init_lr, 
                               beta_1=beta_1, beta_2=beta_2, weight_decay=weight_decay, wandb_key=wandb_key)
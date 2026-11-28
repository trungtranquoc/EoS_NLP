from collections import defaultdict
from pathlib import Path
import modal
import os
import copy

from utils.hessian_value import get_adam_preconditioner


MODAL_GPU = os.environ.get("MODAL_GPU", "T4")  # Default to T4 if not set
DATASET = os.environ.get("DATASET", "markov_chain")  # Default to markov_chain if not set
NUM_SAMPLES = int(os.environ.get("NUM_SAMPLES", "400000"))  # Default to 400000 if not set
INIT_LR = float(os.environ.get("INIT_LR", "1e-5"))  # Default to 1e-5 if not set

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

app = modal.App(f"transformer-condensation-Conditioned EoS-{DATASET}-{NUM_SAMPLES}-LR {INIT_LR}")

@app.function(
    image=pytorch_image,
    gpu=MODAL_GPU,
    cpu=1,
    memory=16 * 1024,  # 16 GB
    timeout=8 * 3600,  # 8 hours
    
    # secrets=[modal.Secret.from_name("my-env")]
)
def run_pytorch_pipeline(dataset, num_samples, batch_size, seq_length, vocab_size, 
         d_model, d_k, d_v, d_ff, warmup_epochs=10, warmup_mult=15, t_max_epochs=200, init_lr=1e-5, epochs=30, num_anchors=5, wandb_key: str = ""):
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
        "num_samples": num_samples, "batch_size": batch_size,
        "seq_length": seq_length, "vocab_size": vocab_size,
        "d_model": d_model, "d_k": d_k, "d_v": d_v, "d_ff": d_ff,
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

    if dataset == 'anchor':
        sequences, labels = sample_anchor_data(num_samples=num_samples, seq_len=seq_length, synonym=2)
    elif dataset == 'markov_chain':
        sequences, labels = sample_markov_data(num_samples=num_samples, seq_len=seq_length, num_states=vocab_size, beta=0.1, pi_1=0.5)

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')        
    sequences = torch.as_tensor(sequences, dtype=torch.long, device="cpu")
    labels = torch.as_tensor(labels, dtype=torch.long, device="cpu")
    train_dataset = TensorDataset(sequences, labels)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, pin_memory=(device.type == "cuda"), num_workers=0)

    transformer = OneLayerTransformer(vocab_size=vocab_size, embedding_dim=d_model, d_k=d_k, d_v=d_v, d_fc=d_ff).to(device)
    optimizer = get_optimizer(transformer, lr=init_lr, weight_decay=0.0, betas=(0.9, 0.999))
    # optimizer = torch.optim.SGD(transformer.parameters(), lr=init_lr)
    scheduler = get_scheduler(optimizer, len(train_loader), warmup_epochs=warmup_epochs, warmup_mult=warmup_mult, t_max_epochs=t_max_epochs)
    criterion = CrossEntropyLoss()
    
    print("Current device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
    print("Training Transformer model for Anchor function with setup:")
    print(f"\tnum_samples: {num_samples}, seq_length: {seq_length}, num_anchors: {num_anchors}, vocab_size: {vocab_size} (in output layer: {vocab_size*2+1})")
    print(f"\td_model: {d_model}, d_k: {d_k}, d_v: {d_v}, d_ff: {d_ff}")
    print(f"\tNumber of parameters in the model: {sum(p.numel() for p in transformer.parameters() if p.requires_grad)}")
    print(f"Running on device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    
    transformer.train()
    pbar = tqdm(range(epochs), desc=f"Training epoch", unit="epoch")

    module_names = ['attention.W_q.weight', 'attention.W_k.weight', 'attention.W_v.weight', 'fc1.weight', 'fc2.weight']
    results_dict = defaultdict(list)
    for module_name in module_names:
        results_dict[f"{module_name}_norm"] = []
        results_dict[f"{module_name}_update_norm"] = []
        results_dict[f"{module_name}_effective_rank"] = []
        
    results_dict["condense_condition_1"] = []
    results_dict["condense_condition_2"] = []
    results_dict["loss"] = []
    
    results_dict["full_sharpness"] = []
    results_dict["attention_sharpness"] = []
    results_dict["ffn_sharpness"] = []
    results_dict["38/lr"] = []
    global_step = 0
    
    for epoch in pbar:
        running_loss = 0.0
        # num_valid_labels = 0

        epoch_pbar = tqdm(enumerate(train_loader), desc=f"Epoch {epoch+1}/{epochs}", unit="batch", total=len(train_loader)) if epoch == 0 else enumerate(train_loader) # Use tqdm only for the first epoch to avoid cluttering the output

        for batch_idx, (inputs, targets) in epoch_pbar:
            optimizer.zero_grad()
            outputs = transformer(inputs.to(device))
            loss = criterion(outputs, targets.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(transformer.parameters(), max_norm=1.0)  # Gradient clipping
            old_state = {name: value.detach().clone() for name, value in transformer.state_dict().items()}
            
            optimizer.step()
            scheduler.step()
            global_step += 1

            # Only compute every 25 epochs step
            if global_step % 50 == 0:
                print(f"\n{'=' * 75}")
                print(f" Step: {global_step:05d} | Train Loss: {loss.item():.6f}")
                print(f"{'-' * 75}")
                print(f"{'Metric':<20} {'Q':>10} {'K':>10} {'V':>10} {'fc1':>10} {'fc2':>10}")
                print(f"{'-' * 75}")
                
                observation_dict = wandb_observation(transformer, old_state, module_names)
                observation_dict['38/lr'] = 38 / optimizer.param_groups[0]["lr"]     # Record the learning rate
                sharpness_dict = wandb_observation_sharpness(transformer, criterion, optimizer, inputs.to(device), targets.to(device), batch_size)
                observation_dict.update(sharpness_dict)
                results_dict['loss'].append(loss)

                for key, value in observation_dict.items():
                    results_dict[key].append(value)
                    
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
                print(f"{'Sharpness':<20} {observation_dict['full_sharpness']:>10.4f} {observation_dict['attention_sharpness']:>15.4f} {observation_dict['ffn_sharpness']:>20.4f}")
                print(f"{'38/lr':<20} {observation_dict['38/lr']:>10.4f}")
                
                wandb.log(observation_dict)
                wandb.log({"epoch_loss": running_loss, "lr": optimizer.param_groups[0]["lr"]})

        pbar.set_postfix({"loss": running_loss / num_samples})
        
    wandb.finish()
    return results_dict

@app.local_entrypoint()
def main(dataset: str=DATASET, num_samples: int = 400000, batch_size: int = 1000, seq_length: int = 10, vocab_size: int = 20, 
         d_model: int = 128, d_k: int = 128, d_v: int = 128, d_ff: int = 640, init_lr: float = 1.5e-3, num_anchors: int=5):
    wandb_key = os.environ.get("WANDB_KEY", "")
    run_pytorch_pipeline.spawn(dataset, num_samples, batch_size, seq_length, vocab_size, d_model, d_k, d_v, d_ff, init_lr=init_lr, num_anchors=num_anchors, wandb_key=wandb_key)
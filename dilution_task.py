from collections import defaultdict
from pathlib import Path
import modal
import os
import copy


MODAL_GPU = os.environ.get("MODAL_GPU", "T4")  # Default to T4 if not set
DATASET = os.environ.get("DATASET", "markov_chain")  # Default to markov_chain if not set
NUM_SAMPLES = int(os.environ.get("NUM_SAMPLES", "400000"))  # Default to 400000 if not set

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

app = modal.App(f"transformer-condensation-{DATASET}-{NUM_SAMPLES}")

@app.function(
    image=pytorch_image,
    gpu=MODAL_GPU,
    cpu=1,
    memory=16 * 1024,  # 16 GB
    timeout=8 * 3600,  # 8 hours
    
    # secrets=[modal.Secret.from_name("my-env")]
)
def run_pytorch_pipeline(num_samples, batch_size, seq_length, vocab_size, d_model, warmup_epochs=10,
                         warmup_mult=15, t_max_epochs=200, init_lr=1.5e-4, weight_decay=0.0, epochs=30, pi_1=0.75, beta=0.1, wandb_key: str = ""):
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

    wandb.login(key=wandb_key)
    wandb.init(project=f"dilution&focus", name=f"{calendar.month_abbr[datetime.now().month]}_{datetime.now().day}", config={
        "num_samples": num_samples, "batch_size": batch_size,
        "seq_length": seq_length, "vocab_size": vocab_size,
        "d_model": d_model, "pi_1": pi_1, "beta": beta,
        "init_lr": init_lr, "weight_decay": weight_decay, "epochs": epochs,
    })

    sys.path.append("/root")
    sys.path.append("/root/src")
    sys.path.append("/root/utils")
    sys.path.append("/root/data")

    from torch.utils.data import TensorDataset, DataLoader
    import torch.nn.functional as F
    
    from data import sample_markov_data
    from src.one_ffn_transformer import OneFFNTransformer
    from utils.scheduler import get_optimizer, get_scheduler
    from utils.wandb_track import wandb_observation
    from utils.criterion import CrossEntropyLoss
    from utils.wandb_track import wandb_observation_sharpness
    from utils.dilution import compute_subset_losses, compute_attention_entropy, compute_embedding_norms, compute_orthogonal_norms

    # Reset default tensor creation to CPU
    torch.set_default_device("cpu")
    
    # Device configuration
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    
    if device.type == "cuda":
        torch.cuda.set_device(device)
    print("Current device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")

    sequences, labels = sample_markov_data(num_samples=num_samples, seq_len=seq_length, num_states=vocab_size, pi_1=pi_1, beta=beta)
    print(f"Shape of sequences: {sequences.shape}. Number of unique labels: {len(np.unique(labels))}")
    print("Shape of labels:", labels.shape)

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')        
    sequences = torch.as_tensor(sequences, dtype=torch.long, device="cpu")
    labels = torch.as_tensor(labels, dtype=torch.long, device="cpu")
    
    train_dataset = TensorDataset(sequences, labels)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, pin_memory=(device.type == "cuda"), num_workers=0)
    train_loaders_by_label = {}
    for label in range(vocab_size):
        label_mask = labels == label
        label_dataset = TensorDataset(sequences[label_mask], labels[label_mask])
        train_loaders_by_label[label] = DataLoader(
            label_dataset,
            batch_size=batch_size,
            shuffle=False,
            pin_memory=(device.type == "cuda"),
            num_workers=0,
        )

    transformer = OneFFNTransformer(vocab_size=vocab_size, embedding_dim=d_model).to(device)
    optimizer = get_optimizer(transformer, lr=init_lr, weight_decay=weight_decay, betas=(0.9, 0.999))
    # scheduler = get_scheduler(optimizer, len(train_loader), warmup_epochs=warmup_epochs, warmup_mult=warmup_mult, t_max_epochs=t_max_epochs)
    criterion = CrossEntropyLoss()
    
    print("Current device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
    print("Training Transformer model for Anchor function with setup:")
    print(f"\tnum_samples: {num_samples}, seq_length: {seq_length}, vocab_size: {vocab_size}, pi_1: {pi_1}, beta: {beta}")
    print(f"\td_model: {d_model}")
    print(f"\tNumber of parameters in the model: {sum(p.numel() for p in transformer.parameters() if p.requires_grad)}")
    print(f"Running on device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    
    transformer.train()
    pbar = tqdm(range(epochs), desc=f"Training epoch", unit="epoch")

    module_names = ['attention.W_q.weight', 'attention.W_k.weight', 'embedding.weight', 'projection.weight']
    results_dict = defaultdict(list)
    for module_name in module_names:
        results_dict[f"{module_name}_norm"] = []
        results_dict[f"{module_name}_update_norm"] = []
        results_dict[f"{module_name}_effective_rank"] = []
        
    results_dict["loss"] = []
    for label in range(vocab_size):
        results_dict[f"loss_label_{label}"] = []
        results_dict[f"batch_loss_label_{label}"] = []
        results_dict[f"embedding_norm_label_{label}"] = []
        results_dict[f"attention_entropy_label_{label}"] = []
    
    results_dict["full_sharpness"] = []
    results_dict["38/lr"] = []
    global_step = 0
    
    for epoch in pbar:
        running_loss = 0.0
        computed_labels = 0

        epoch_pbar = tqdm(enumerate(train_loader), desc=f"Epoch {epoch+1}/{epochs}", unit="batch", total=len(train_loader)) if epoch == 0 else enumerate(train_loader) # Use tqdm only for the first epoch to avoid cluttering the output

        for batch_idx, (inputs, targets) in epoch_pbar:
            optimizer.zero_grad()
            outputs = transformer(inputs.to(device))
            loss = criterion(outputs, targets.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(transformer.parameters(), max_norm=1.0)  # Gradient clipping
            old_state = {name: value.detach().clone() for name, value in transformer.state_dict().items()}
            
            running_loss += loss.item() * inputs.size(0)
            computed_labels += inputs.size(0)
            
            optimizer.step()
            global_step += 1

            # Only compute every 25 epochs step
            if global_step % 25 == 0:
                results_dict['loss'].append(loss)
                
                print(f"\n{'=' * 75}")
                print(f" Step: {global_step:05d} | Train Loss: {loss.item():.6f}")
                print(f"{'-' * 75}")
                print(f"{'Metric':<20} {'Q':>10} {'K':>10} {'embedding':>10} {'projection':>10}")
                print(f"{'-' * 75}")
                
                # A. Wandb observation for model parameters: effective rank and norm
                observation_dict = wandb_observation(transformer, old_state, module_names)
                observation_dict['38/lr'] = 38 / optimizer.param_groups[0]["lr"]     # Record the learning rate
                
                # B. Wandb observation for labels
                subset_losses = compute_subset_losses(transformer, inputs.to(device), targets.to(device), vocab_size)
                observation_dict.update(subset_losses)
                sharpness_dict = wandb_observation_sharpness(transformer, criterion, optimizer, inputs.to(device), targets.to(device), batch_size)
                observation_dict.update(sharpness_dict)
                
                embedding_norms = compute_embedding_norms(transformer.embedding.weight).detach().cpu()
                orthogonal_norms = compute_orthogonal_norms(transformer.embedding.weight).detach().cpu()
                attention_entropies, _ = compute_attention_entropy(
                    transformer.embedding.weight,
                    transformer.attention.W_q.weight,
                    transformer.attention.W_k.weight,
                )
                for label in range(vocab_size):
                    observation_dict[f"embedding_norm_label_{label}"] = embedding_norms[label].item()
                    observation_dict[f"attention_entropy_label_{label}"] = attention_entropies[label].item()
                    observation_dict[f"orthogonal_norm_label_{label}"] = orthogonal_norms[label].item()
                    loss_key = f"loss_label_{label}"
                    if loss_key not in subset_losses:
                        raise RuntimeError(f"No loss was computed for label {label}.")
                    observation_dict[loss_key] = subset_losses[loss_key]
                
                for key, value in observation_dict.items():
                    result_key = f"batch_{key}" if key in subset_losses else key
                    results_dict[result_key].append(value)
                    
                print(
                    f"{'Effective rank':<20} "
                    f"{observation_dict['attention.W_q.weight_effective_rank']:>10.4f} {observation_dict['attention.W_k.weight_effective_rank']:>10.4f} "
                    f"{observation_dict['embedding.weight_effective_rank']:>10.4f} {observation_dict['projection.weight_effective_rank']:>10.4f}"
                )
                print(
                    f"{'Norm':<20} "
                    f"{observation_dict['attention.W_q.weight_norm']:>10.4f} {observation_dict['attention.W_k.weight_norm']:>10.4f} "
                    f"{observation_dict['embedding.weight_norm']:>10.4f} {observation_dict['projection.weight_norm']:>10.4f}"
                )
                print(
                    f"{'Norm change':<20} "
                    f"{observation_dict['attention.W_q.weight_update_norm']:>10.4f} {observation_dict['attention.W_k.weight_update_norm']:>10.4f} "
                    f"{observation_dict['embedding.weight_update_norm']:>10.4f} {observation_dict['projection.weight_update_norm']:>10.4f}"
                )
                
                print(f"{'-' * 75}")
                print(f"{'Label':<20} " + " ".join([f"{label:>10}" for label in range(vocab_size)]))
                print(f"{'-' * 75}")
                print(f"{'Loss':<20} " + " ".join([f"{observation_dict[f'loss_label_{label}']:>10.4f}" for label in range(vocab_size)]))
                print(f"{'Embedding Norm':<20} " + " ".join([f"{observation_dict[f'embedding_norm_label_{label}']:>10.4f}" for label in range(vocab_size)]))
                print(f"{'Attention Entropy':<20} " + "".join([f"{observation_dict[f'attention_entropy_label_{label}']:>10.4f}" for label in range(vocab_size)]))
                print(f"{'Orthogonal Norm':<20} " + "".join([f"{observation_dict[f'orthogonal_norm_label_{label}']:>10.4f}" for label in range(vocab_size)]))
                print(f"{'-' * 75}")
                
                print(f"{'Sharpness':<20} {observation_dict['full_sharpness']:>10.4f}")
                print(f"{'38/lr':<20} {observation_dict['38/lr']:>10.4f}")
                
                wandb.log(observation_dict)
                wandb.log({"epoch_loss": running_loss / computed_labels, "lr": optimizer.param_groups[0]["lr"]})
            
            if global_step == 100:
                transformer.eval()
                label_losses = {}
                attention_entropies = attention_entropies.detach().cpu()

                for label, label_loader in train_loaders_by_label.items():
                    total_loss = 0.0
                    total_examples = 0

                    for label_inputs, label_targets in label_loader:
                        label_inputs = label_inputs.to(device)
                        label_targets = label_targets.to(device)
                        batch_losses = compute_subset_losses(
                            transformer, label_inputs, label_targets, vocab_size
                        )
                        loss_key = f"loss_label_{label}"
                        if loss_key not in batch_losses:
                            raise RuntimeError(
                                f"No loss was computed for label {label}."
                            )

                        batch_size = label_targets.size(0)
                        total_loss += batch_losses[loss_key] * batch_size
                        total_examples += batch_size

                    if total_examples == 0:
                        print(
                            f"Label {label}: no training examples; "
                            "subset metrics are undefined."
                        )
                        continue

                    label_losses[f"loss_label_{label}"] = total_loss / total_examples
                    label_losses[f"embedding_norm_label_{label}"] = (embedding_norms[label].item())
                    label_losses[f"attention_entropy_label_{label}"] = (attention_entropies[label].item())

                for metric, value in label_losses.items():
                    results_dict[metric].append(value)

                if label_losses:
                    wandb.log({"global_step": global_step, **label_losses})
                transformer.train()

        pbar.set_postfix({"loss": running_loss / num_samples})
        
    wandb.finish()
    return results_dict

@app.local_entrypoint()
def main(num_samples: int = 400000, batch_size: int = 1000, seq_length: int = 10, vocab_size: int = 20, t_max_epochs: int = 200, warmup_epochs: int = 10, warmup_mult: int = 15, epochs: int = 30, pi_1: float = 0.75, beta: float = 0.1,
         d_model: int = 128, init_lr: float = 1.5e-3, weight_decay: float = 0.0):
    wandb_key = os.environ.get("WANDB_KEY", "")
    run_pytorch_pipeline.spawn(
        num_samples,
        batch_size,
        seq_length,
        vocab_size,
        d_model,
        warmup_epochs=warmup_epochs,
        warmup_mult=warmup_mult,
        t_max_epochs=t_max_epochs,
        init_lr=init_lr,
        weight_decay=weight_decay,
        epochs=epochs,
        pi_1=pi_1,
        beta=beta,
        wandb_key=wandb_key,
    )
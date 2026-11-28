import torch
import torch.nn.functional as F


@torch.no_grad()
def compute_subset_losses(model, X, y, vocab_size):
    was_training = model.training
    model.eval()

    try:
        logits = model(X)
        labels = y.view(-1)

        losses = F.cross_entropy(
            logits, labels,
            reduction="none"
        )

        subset_losses = {}

        for k in range(vocab_size):
            mask = labels == k

            if mask.any():
                subset_losses[f"loss_label_{k}"] = losses[mask].mean().item()

        return subset_losses
    finally:
        model.train(was_training)

@torch.no_grad()
def compute_attention_entropy(W0, WQ, WK):
    Phi = W0 @ WQ @ WK.T @ W0.T

    A = torch.softmax(Phi, dim=-1)

    entropy = -(
        A * A.clamp_min(1e-12).log2()
    ).sum(dim=-1)

    return entropy, A

@torch.no_grad()
def compute_embedding_norms(W0):
    return W0.norm(p=2, dim=-1)

@torch.no_grad()
def compute_orthogonal_norms(W0):
    u0 = F.normalize(W0[0], dim=0)

    parallel = (W0 @ u0)[:, None] * u0
    perpendicular = W0 - parallel

    return perpendicular.norm(p=2, dim=-1)
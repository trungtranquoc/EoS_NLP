from torch import nn
import torch
from torch import Tensor

class MeanCrossEntropyLoss(nn.Module):
    def forward(self, input: Tensor, target: Tensor) -> Tensor:
        """
        Compute the mean cross-entropy loss across all sequence positions.

        Args:
            input (Tensor): The predicted logits (before softmax) of shape (batch_size, seq_len-1, num_classes).
            target (Tensor): The true labels of shape (batch_size, seq_len-1).
        Returns:
            Tensor: The mean loss over the batch and sequence positions.
        """
        log_probs = torch.log_softmax(input, dim=-1)

        target_log_probs = log_probs.gather(dim=-1, index=target.unsqueeze(-1)).squeeze(-1)
        return -target_log_probs.mean()


class CrossEntropyLoss(nn.Module):
    def forward(self, input: Tensor, target: Tensor) -> Tensor:
        """
        Compute the cross-entropy loss between input and target.

        Args:
            input (Tensor): The predicted logits (before softmax) of shape (batch_size, num_classes).
            target (Tensor): The true labels of shape (batch_size,).
        Returns:
            Tensor: The computed cross-entropy loss.
        """
        # Apply log softmax to the input logits
        log_probs = torch.log_softmax(input, dim=-1)

        # Gather the log probabilities corresponding to the target labels
        target_log_probs = log_probs[range(target.size(0)), target]

        # Compute the negative log likelihood loss
        loss = -target_log_probs.mean()

        return loss
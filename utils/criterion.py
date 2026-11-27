from torch import nn
import torch


class CrossEntropyLoss(nn.Module):
    def forward(self, input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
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
        target_log_probs = log_probs[range(target.size(0)), target]
        loss = -target_log_probs.mean()

        return loss